"""
Entry point for training and evaluating a dependency parser.

This implementation combines a deep biaffine graph-based parser with linearization and distance features.
For details please refer to paper: https://nlp.stanford.edu/pubs/qi2018universal.pdf.
"""

"""
Training and evaluation for the parser.
"""

import gc
import io
import sys
import os
import copy
import shutil
import time
import argparse
import logging
import numpy as np
import random
import zipfile

import torch
from torch import nn, optim

import stanza.models.depparse.data as data
from stanza.models.depparse.data import DataLoader, InfiniteBatch
from stanza.models.depparse.trainer import Trainer, GraphTrainer, TransitionTrainer
from stanza.models.depparse.transition.model import SubtreeCombination
from stanza.models.depparse.utils import predict_dataset
from stanza.models.depparse import scorer
from stanza.models.common import utils
from stanza.models.common import pretrain
from stanza.models.common.doc import *
from stanza.models.common.foundation_cache import FoundationCache
from stanza.models.common.peft_config import add_peft_args, resolve_peft_args
from stanza.models.common.utils import bert_model_name, log_training_args
from stanza.utils.conll import CoNLL
from stanza.models import _training_logging

logger = logging.getLogger('stanza')

def build_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/depparse', help='Root dir for saving models.')
    parser.add_argument('--wordvec_pretrain_file', type=str, default=None, help='Exact name of the pretrain file to read')
    parser.add_argument('--train_file', type=str, default=None, help='Input train file for data loader.')
    # Depending on how they are produced, a --silver_file can provide
    # a small but real improvement in quality in the final model.
    # This can also be used to train a model using two separate data
    # sources, such as a historical dataset you want to be the primary
    # dataset and a more modern dataset you want to have as a
    # secondary training set
    # When constructed using a combination of a graph parser and a
    # transition parser, following the same general approach from the
    # constituency parser, adding a silver dataset improves results on
    # multiple UD datasets
    # Unfortunately, the same general improvement occurs when using
    # two sets of graph parsers built with different seeds, which
    # makes the transition parser look substantially less useful
    # Baseline: graph w/ transformer trained with adadelta and adam
    # 2x graph: two sets of 5 graph models trained with different seeds
    # g/t: 5 graph models and 5 transition models
    #  dev             base    g+t      2g
    # de_gsd          89.83   89.62   89.64
    # en_ewt          93.89   94.04   94.15
    # it_vit          90.60   90.69   90.78
    # zh-hans_gsdsimp 85.89   86.53   86.55
    #  test            base    g+t      2g
    # de_gsd          87.09   87.12   87.15
    # en_ewt          93.72   93.78   93.98
    # it_vit          90.88   91.03   91.15
    # zh-hans_gsdsimp 86.34   86.60   86.49
    parser.add_argument('--silver_file', type=str, default=None, help='Supplemental training file with silver trees.')
    parser.add_argument('--silver_weight', type=float, default=0.5, help='Relative weight of the silver trees, if present')
    parser.add_argument('--eval_file', type=str, default=None, help='Input dev file for data loader.')
    parser.add_argument('--output_file', type=str, default=None, help='Output CoNLL-U file.')
    parser.add_argument('--no_gold_labels', dest='gold_labels', action='store_false', help="Don't score the eval file - perhaps it has no gold labels, for example.  Cannot be used at training time")
    parser.add_argument('--output_latex', default=False, action='store_true', help='Output the per-relation table in Latex form')
    parser.add_argument('--resolve_head_constraints', default=False, action='store_true', help="Repair head-constraint violations (more than one nsubj/csubj or obj on a single head) in the predicted output. Off by default for eval, so LAS/UAS reflect the model's own raw output rather than a post-hoc repair; the running pipeline defaults this to on instead.")
    parser.add_argument('--mode', default='train', choices=['train', 'predict'])
    parser.add_argument('--lang', type=str, help='Language')
    parser.add_argument('--shorthand', type=str, help="Treebank shorthand")

    parser.add_argument('--hidden_dim', type=int, default=400)
    parser.add_argument('--char_hidden_dim', type=int, default=400)
    parser.add_argument('--deep_biaff_hidden_dim', type=int, default=400)
    parser.add_argument('--deep_biaff_output_dim', type=int, default=160)
    # As an additional option, we implement arc embeddings
    #  described in https://arxiv.org/pdf/2501.09451
    #  Scaling Graph-Based Dependency Parsing with Arc Vectorization and Attention-Based Refinement
    #  Nicolas Floquet, Joseph Le Roux, Nadi Tomeh, Thierry Charnois
    # Unfortunately, the current implementation and hyperparameters do not seem to help
    # when combined with a transformer as the input embedding
    # LAS Scores on a few dev sets, UD 2.17, averaged over 5 seeds
    # This is with a version where the arc -> unlabeled is one layer, arc -> label is two layers
    # Using two layers for the arc -> unlabeled hurts scores a bit more
    #  treebank   w/     w/o
    #   en_ewt  93.46  93.47
    #   de_gsd  89.02  89.12
    #   it_vit  90.15  90.19
    # However, this is without the transformer over the arcs, which is
    # an important component of making the arcs more useful
    parser.add_argument('--use_arc_embedding', action='store_true', default=False, help='Use arc embeddings, as per Scaling Graph-Based Dependency Parsing')
    parser.add_argument('--no_use_arc_embedding', dest='use_arc_embedding', action='store_false', help="Don't use arc embeddings")
    parser.add_argument('--word_emb_dim', type=int, default=75)
    parser.add_argument('--word_cutoff', type=int, default=None, help='How common a word must be to include it in the finetuned word embedding.  If not set, small word vector files will be 0, larger will be %d' % utils.DEFAULT_WORD_CUTOFF)
    parser.add_argument('--char_emb_dim', type=int, default=100)
    parser.add_argument('--tag_emb_dim', type=int, default=50)
    parser.add_argument('--no_upos', dest='use_upos', action='store_false', default=True, help="Don't use upos tags as part of the tag embedding")
    parser.add_argument('--no_xpos', dest='use_xpos', action='store_false', default=True, help="Don't use xpos tags as part of the tag embedding")
    # In graph parser experiments, the ufeats embedding made no
    # measurable difference with a transformer (ru_syntagrus over 4
    # seeds, plus de_gsd, en_ewt, fi_tdt, it_vit, ta_ttb, zh-hans_gsdsimp)
    # and was worth about +0.05 LAS on cs_pdtc with no transformer or
    # charlm (4 seeds).  It's left on since it costs nothing.  The full
    # results are in the commit message from  git log -S ufeats_embedding_fixed
    # With the transition parser, a transformer, and data retagged with
    # the transformer tagger, --no_ufeats also made no difference
    # (dev / test LAS, 5 seeds each, with vs without the ufeats embedding):
    #   ta_ttb   73.19 / 71.58   vs   73.89 / 71.55
    #   fi_tdt   92.90 / 93.23   vs   92.89 / 93.21
    parser.add_argument('--no_ufeats', dest='use_ufeats', action='store_false', default=True, help="Don't use ufeats as part of the tag embedding")
    parser.add_argument('--transformed_dim', type=int, default=125)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--char_num_layers', type=int, default=1)
    parser.add_argument('--checkpoint_save_name', type=str, default=None, help="File name to save the most recent checkpoint")
    parser.add_argument('--no_checkpoint', dest='checkpoint', action='store_false', help="Don't save checkpoints")
    parser.add_argument('--word_dropout', type=float, default=0.33)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--rec_dropout', type=float, default=0, help="Recurrent dropout")
    parser.add_argument('--char_rec_dropout', type=float, default=0, help="Recurrent dropout")

    parser.add_argument('--no_char', dest='char', action='store_false', help="Turn off character model.")
    parser.add_argument('--charlm', action='store_true', help="Turn on contextualized char embedding using pretrained character-level language model.")
    parser.add_argument('--charlm_save_dir', type=str, default='saved_models/charlm', help="Root dir for pretrained character-level language model.")
    parser.add_argument('--charlm_shorthand', type=str, default=None, help="Shorthand for character-level language model training corpus.")
    parser.add_argument('--charlm_forward_file', type=str, default=None, help="Exact path to use for forward charlm")
    parser.add_argument('--charlm_backward_file', type=str, default=None, help="Exact path to use for backward charlm")

    parser.add_argument('--bert_model', type=bert_model_name, default=None, help="Use an external bert model (requires the transformers package)")
    parser.add_argument('--no_bert_model', dest='bert_model', action="store_const", const=None, help="Don't use bert")
    parser.add_argument('--bert_hidden_layers', type=int, default=4, help="How many layers of hidden state to use from the transformer")
    parser.add_argument('--bert_hidden_layers_original', action='store_const', const=None, dest='bert_hidden_layers', help='Use layers 2,3,4 of the Bert embedding')
    parser.add_argument('--bert_finetune', default=False, action='store_true', help='Finetune the bert (or other transformer)')
    parser.add_argument('--no_bert_finetune', dest='bert_finetune', action='store_false', help="Don't finetune the bert (or other transformer)")
    parser.add_argument('--bert_finetune_layers', default=None, type=int, help='Only finetune this many layers from the transformer')
    parser.add_argument('--bert_learning_rate', default=1.0, type=float, help='Scale the learning rate for transformer finetuning by this much')
    parser.add_argument('--second_bert_learning_rate', default=1e-3, type=float, help='Secondary stage transformer finetuning learning rate scale')
    parser.add_argument('--bert_start_finetuning', default=500, type=int, help='When to start finetuning the transformer')
    parser.add_argument('--bert_warmup_steps', default=500, type=int, help='How many steps for a linear warmup when finetuning the transformer')
    parser.add_argument('--bert_weight_decay', default=0.0, type=float, help='Weight decay bert parameters by this much')
    parser.add_argument('--enable_gradient_checkpointing', default=False, action='store_true', help='Enable gradient checkpointing when training')

    parser.add_argument('--no_pretrain', dest='pretrain', action='store_false', help="Turn off pretrained embeddings.")
    parser.add_argument('--no_linearization', dest='linearization', action='store_false', help="Turn off linearization term.")
    parser.add_argument('--no_distance', dest='distance', action='store_false', help="Turn off distance term.")

    # Originally, we used a single adam optimizer, stopping after 1000 stalled iterations,
    # with a couple other hyperparameters corresponding to:
    #   --max_steps_before_stop 1000
    #   --beta2 0.95
    #   --lr 3e-3
    #   --weight_decay 0.0
    #   --optim adam
    #   --no_second_optim
    # Later experiments found the current defaults helped the results
    # on several different datasets (using a transformer as the input embedding)
    # These experiements are averaged across 5 models,
    # with multiple early stopping values as well
    #   5 model dev avg LAS  1 stage  1 stage 2k  1 stage 4k   2 stage
    # de_gsd                  89.03    89.50       89.71        89.83
    # en_ewt                  93.47    93.69       93.74        93.89
    # fi_tdt                  92.16    92.56       92.69        93.15
    # it_vit                  90.12    90.37       90.44        90.60
    # ta_ttb                  71.26    71.39       71.45        72.19
    # zh-hans_gsdsimp         85.47    85.69       85.76        85.89
    #
    #   5 model test avg LAS 1 stage  1 stage 2k  1 stage 4k   2 stage
    # de_gsd                  86.60    86.96       87.04        87.09
    # en_ewt                  93.37    93.51       93.55        93.72
    # fi_tdt                  92.56    92.92       93.10        93.47
    # it_vit                  90.51    90.74       90.75        90.88
    # ta_ttb                  68.22    68.27       68.42        69.06
    # zh-hans_gsdsimp         85.66    85.92       86.04        86.34
    #
    # In addition to these experiments, we ran multiple alternate optimizer combinations, none of which
    # were a clear improvement over AdaDelta+Adam
    #
    # rmsprop  --weight_decay 1e-5 --lr 0.0001
    # adamw    --second_lr 0.0001
    # madgrad  --second_lr 0.00008
    #   5 model dev avg LAS   ada+adam   rms+adam    ada+adamw  ada+madgrad
    # de_gsd                 89.83      89.80       89.67      89.55
    # en_ewt                 93.89      93.97       93.92      93.90
    # fi_tdt                 93.15      92.95       93.03      93.08
    # it_vit                 90.60      90.64       90.58      90.54
    # ta_ttb                 72.19      71.86       72.18      72.24
    # zh-hans_gsdsimp        85.89      85.60       85.97      85.92
    #
    #   5 model test avg LAS    ada+adam  rms+adam   ada+adamw  ada+madgrad
    # de_gsd                   87.09     87.26      87.06      87.08
    # en_ewt                   93.72     93.73      93.75      93.73
    # fi_tdt                   93.47     93.30      93.43      93.44
    # it_vit                   90.88     90.95      90.90      90.85
    # ta_ttb                   69.06     68.45      69.05      69.26
    # zh-hans_gsdsimp          86.34     85.86      86.27      86.23

    parser.add_argument('--sample_train', type=float, default=1.0, help='Subsample training data.')
    parser.add_argument('--optim', type=str, default='adadelta', help='sgd, adagrad, adam or adamax.')
    parser.add_argument('--second_optim', type=str, default="adam", help='sgd, adagrad, adam or adamax.')
    parser.add_argument('--no_second_optim', dest='second_optim', action='store_const', const=None, help="Don't use the second optimizer")
    parser.add_argument('--lr', type=float, default=2.0, help='Learning rate')
    parser.add_argument('--second_lr', type=float, default=0.0002, help='Secondary stage learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.00001, help='Weight decay for the first optimizer')
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--second_optim_start_step', type=int, default=10000, help='If set, switch to the second optimizer when stalled or at this step regardless of performance.  Normally, the optimizer only switches when the dev scores have stalled for --max_steps_before_stop steps')
    parser.add_argument('--second_warmup_steps', type=int, default=200, help="If set, give the 2nd optimizer a linear warmup.  Idea being that the optimizer won't have a good grasp on the initial gradients and square gradients when it first starts")

    parser.add_argument('--max_steps', type=int, default=50000)
    parser.add_argument('--eval_interval', type=int, default=100)
    parser.add_argument('--checkpoint_interval', type=int, default=500)
    parser.add_argument('--max_steps_before_stop', type=int, default=2000)

    parser.add_argument('--plateau_decay', type=float, default=0.8, help='If set, decay the learning rate of the first optimizer every plateau_steps by plateau_decay')
    parser.add_argument('--plateau_steps', type=int, default=500, help='If set, decay the learning rate of the first optimizer every plateau_steps by plateau_decay')
    parser.add_argument('--no_plateau', action='store_false', dest='use_plateau', default=True, help="Don't use a plateau scheduler")

    parser.add_argument('--batch_size', type=int, default=5000)
    parser.add_argument('--second_batch_size', type=int, default=None, help='Use a different batch size for the second optimizer.  Can be relevant for models with different transformer finetuning settings between optimizers, for example, where the larger batch size is impossible for FT the transformer"')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Gradient clipping.')
    parser.add_argument('--log_step', type=int, default=20, help='Print log every k steps.')
    parser.add_argument('--log_norms', action='store_true', default=False, help='Log the norms of all the parameters (noisy!)')
    parser.add_argument('--save_dir', type=str, default='saved_models/depparse', help='Root dir for saving models.')
    parser.add_argument('--save_name', type=str, default="{shorthand}_{embedding}_parser.pt", help="File name to save the model.  {arc} describes the --transition_arc_attention options, such as arcL1OMLP")
    parser.add_argument('--continue_from', type=str, default=None, help="File name to preload the model to continue training from")
    parser.add_argument('--save_midpoint', default=False, action='store_true', help="When switching to the second optimizer, save the reloaded model to the model file name with _midpoint added, for use with --start_from_midpoint")
    parser.add_argument('--start_from_midpoint', type=str, default=None, help="Start training at the second optimizer, from a model saved with --save_midpoint.  The second optimizer settings, such as --second_optim, --second_lr, --second_batch_size, and --second_bert_learning_rate, come from this run's arguments")

    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--no_seed', action='store_const', const=None, dest='seed', help='Remove the random seed, resulting in a randomly chosen random seed')
    add_peft_args(parser)
    utils.add_device_args(parser)

    # Some of the models (for example, UD_Hebrew-HTB) have the flaw that
    # all of the training sentences end with PUNCT.  The model therefore
    # learns to finish every sentence with punctuation, even if it is
    # given a sentence with non-punct at the end.
    #
    # One simple way to fix this is to train on some fraction of training data with punct.
    parser.add_argument('--augment_nopunct', type=float, default=None, help='Fraction of punct-ending sentences to dynamically present without the final punct, applied fresh each epoch rather than by duplicating sentences in the training set.  Default of None will aim for roughly 10%%')
    parser.add_argument('--drop_initial_punct_prob', type=float, default=0.20, help='Probability to drop a leading inverted question or exclamation mark (¿/¡) from a sentence, for languages such as Spanish and Catalan where it should be optional')

    parser.add_argument('--wandb', action='store_true', help='Start a wandb session and write the results of training.  Only applies to training.  Use --wandb_name instead to specify a name')
    parser.add_argument('--wandb_name', default=None, help='Name of a wandb session to start when training.  Will default to the dataset short name')

    parser.add_argument('--train_size', type=int, default=None, help='If specified, randomly select this many sentences from the training data')

    parser.add_argument('--model_type', default='graph', choices=['graph', 'transition'], help='Which model to use')
    parser.add_argument('--transition_embedding_dim', type=int, default=20, help="Embedding size for a transition")
    parser.add_argument('--transition_hidden_dim', type=int, default=20, help="Embedding size for transition stack")
    parser.add_argument('--transition_merge_words_output_dim', type=int, default=200, help="Dimension for merging words when scoring transitions")
    # --transition_distance and --transition_stack_position were tested
    # together, each with the default --transition_position_dim of 20.
    # Dev / test LAS, averaged over 5 seeds:
    #
    #   treebank         without          with both
    #   de_gsd           89.09 / 86.87    89.04 / 86.73
    #   en_ewt           94.05 / 93.67    94.11 / 93.63
    #   fi_tdt           92.85 / 93.32    92.99 / 93.53
    #   it_vit           90.33 / 90.72    90.42 / 90.88
    #   ta_ttb           73.81 / 72.22    74.44 / 72.76
    #   zh-hans_gsdsimp  87.71 / 87.25    87.53 / 87.60
    #
    # ta_ttb improves on dev (p < 0.05) and test, although the test
    # result is not significant because of one low run.  zh-hans_gsdsimp
    # goes up on test but down on dev, and the rest are within noise.
    # The fi_tdt gain matches a second set of baseline runs without
    # these features.  As only ta_ttb might benefit, both are off by
    # default.  If they are revisited, an ablation on ta_ttb would show
    # which of the two features is responsible.
    #
    # The stack position includes whether an attachment is projective,
    # as a projective attachment is to the head at depth 1 on the stack.
    #
    # The graph parser also has a linearization term, which scores
    # whether the head is to the left or right of the dependent.  The
    # transitions already determine that: a left attachment makes the top
    # of the stack a dependent of a word to its left, and a right
    # attachment makes it the head of a word to its left.
    #
    # The graph parser's distance term is a biaffine prediction of the
    # distance from the representations of each pair of words, added to
    # the arc scores.  The distance embedding gives the same information
    # to the attachment layers, which can combine it with the candidate's
    # words and the state of the parse, so a biaffine version was not
    # tried.  The one thing the biaffine version adds is an auxiliary loss
    # on the gold distance of every word, which could be added to these
    # embeddings directly if needed.
    parser.add_argument('--transition_distance', default=False, action='store_true', help="Use an embedding of the distance between each attachment candidate and the top of the stack")
    parser.add_argument('--transition_stack_position', default=False, action='store_true', help="Use an embedding of each attachment candidate's position on the stack, such as whether it is a projective attachment")
    parser.add_argument('--transition_position_dim', type=int, default=20, help="Size of the distance and stack position embeddings")

    # The word at the current position already has information about the next
    # word from the backward direction of the BiLSTM, but the lookahead still
    # helps it_vit.  Dev / test LAS, averaged over 5 seeds:
    #
    #   treebank         without          with --transition_lookahead
    #   de_gsd           89.09 / 86.87    89.12 / 86.61
    #   en_ewt           94.05 / 93.67    94.11 / 93.64
    #   fi_tdt           92.85 / 93.32    93.06 / 93.47
    #   it_vit           90.33 / 90.72    90.62 / 91.11
    #   ta_ttb           73.81 / 72.22    74.20 / 72.09
    #   zh-hans_gsdsimp  87.71 / 87.25    87.71 / 87.37
    #
    # it_vit improves on both dev and test (p < 0.001 for each), with every
    # run better than every run without it.  ta_ttb is mixed, and the rest
    # are within noise.  The fi_tdt gain was not significant, and matches
    # a second set of baseline runs without the lookahead.  The extra
    # inputs widen the attachment layers, which slows down training, so
    # this is off by default.
    #
    # On six other treebanks, in the note before --transition_arc_attention,
    # the lookahead averaged +0.09 on dev and +0.02 on test, with no
    # significant changes.
    #
    # --transition_arc_attention lets each attachment candidate attend to the
    # arcs already built in its state, with a residual connection, before the
    # attachment and deprel scores.  LAS averaged over 5 seeds (3 for it_vit
    # with "1 out"), with the same training settings for each:
    #
    #   none     without the attention
    #   1 in     1 layer, --transition_arc_attention_store input
    #   1 out    1 layer, --transition_arc_attention_store output
    #   1 out+   1 layer, store output, --transition_arc_attention_mlp
    #   2 out    --transition_arc_attention_layers 2, store output
    #
    #   dev               none    1 in   1 out  1 out+   2 out
    #   de_gsd           89.09   89.03   89.06   89.10   88.97
    #   en_ewt           94.05   94.02   94.14   94.10   94.03
    #   fi_tdt           92.85   92.92   93.06   93.01   92.99
    #   it_vit           90.33   90.39   90.40   90.39   90.35
    #   ta_ttb           73.81   73.84   74.25   73.93   74.18
    #   zh-hans_gsdsimp  87.71   87.61   87.65   87.60   87.57
    #   mean change              -0.00   +0.12   +0.05   +0.04
    #
    #   test              none    1 in   1 out  1 out+   2 out
    #   de_gsd           86.87   86.61   86.60   86.63   86.65
    #   en_ewt           93.67   93.59   93.68   93.74   93.59
    #   fi_tdt           93.32   93.46   93.51   93.47   93.45
    #   it_vit           90.72   90.79   90.72   90.79   90.74
    #   ta_ttb           72.22   71.75   72.26   71.90   72.39
    #   zh-hans_gsdsimp  87.25   87.36   87.28   87.41   87.28
    #   mean change              -0.08   -0.00   -0.02   +0.01
    #
    # A few changes reach p < 0.05 individually, such as en_ewt dev +0.10 and
    # de_gsd test -0.27 with "1 out", but none would after correcting for the
    # 12 comparisons of each configuration.  The best on dev, "1 out", gains
    # nothing on test.  de_gsd test is 0.2 to 0.3 lower with every
    # configuration, but a second set of baseline runs for de_gsd averaged
    # 88.95 / 86.70, so the baseline above may have been a high one.
    #
    # The models do use the attention: with "1 in", the gate grew from 0.1
    # to between 0.18 and 0.33 in training.  Still, what the arcs add may
    # already be known from the transition and partial tree LSTMs.
    #
    # An earlier version, where the queries were each candidate's merged
    # words and the arcs were built from their dependent, head, and
    # relation, averaged +0.05 on dev and -0.21 on test over these treebanks.
    #
    # Floquet et al. (2025, arXiv 2501.09451) report about 0.1 LAS on UD
    # from Transformer layers over the candidate arcs of a graph parser, and
    # nothing more from a second layer.  Their arcs attend to the competing
    # candidates, rather than to the arcs already built.
    #
    # Training EWT on CPU with batches of 600 words, the peak memory was
    # 4.1 GB without the attention, 4.4 GB with "1 out", 4.7 GB with "2 out",
    # 5.1 GB with "1 out+", and 6.1 GB with 2 layers, store output, and the MLP.
    #
    # These were used to choose "1 out" to compare with no attention and with
    # --transition_lookahead on six other treebanks, again averaged over 5
    # seeds, with the graph parser on the same treebanks for comparison:
    #
    #   dev               none   lookahead   1 out   graph
    #   en_gum           94.28     94.35     94.28   94.67
    #   es_ancora        92.58     92.76     92.62   93.19
    #   fi_ftb           92.15     92.31     92.02   92.76
    #   hi_hdtb          93.68     93.74     93.67   93.68
    #   it_isdt          93.67     93.77     93.62   94.08
    #   ja_gsd           95.67     95.63     95.74   95.78
    #   mean change                +0.09     -0.01   +0.35
    #
    #   test              none   lookahead   1 out   graph
    #   en_gum           93.93     93.92     93.93   94.13
    #   es_ancora        92.47     92.63     92.51   93.09
    #   fi_ftb           92.77     92.90     92.74   93.33
    #   hi_hdtb          93.53     93.59     93.54   93.62
    #   it_isdt          94.47     94.41     94.39   94.64
    #   ja_gsd           95.14     95.00     95.10   95.11
    #   mean change                +0.02     -0.02   +0.27
    #
    # "1 out" is within 0.13 of no attention on every treebank, dev and
    # test, with no change near p < 0.05, so its +0.12 on dev for the first
    # six treebanks was most likely chance.  The lookahead is higher on dev
    # for five of the six, but by less than on the first six, and test is
    # flat.  Its largest change is es_ancora, +0.17 dev (p = 0.02) and
    # +0.16 test (p = 0.04), and none of its changes are significant after
    # correcting for 12 comparisons.  The graph parser is significantly
    # better on en_gum, es_ancora, and fi_ftb for both dev and test, and on
    # it_isdt dev, with p < 0.004 for each.
    parser.add_argument('--transition_arc_attention', default=False, action='store_true', help="Each attachment candidate's output attends to the arcs already built, with a residual connection")
    parser.add_argument('--transition_arc_attention_dim', type=int, default=64, help="Size of the keys, values, and queries of the attention over the arcs")
    parser.add_argument('--transition_arc_attention_heads', type=int, default=4, help="Number of heads in the attention over the arcs")
    parser.add_argument('--transition_arc_attention_layers', type=int, default=1, help="Number of layers of attention over the arcs.  Each layer's queries are the previous layer's output")
    parser.add_argument('--transition_arc_attention_mlp', default=False, action='store_true', help="Follow each layer of attention over the arcs with a feed forward layer, whose hidden layer is the size of the arcs unless --transition_arc_attention_mlp_dim is set")
    parser.add_argument('--transition_arc_attention_mlp_dim', type=int, default=None, help="Size of the hidden layer of the feed forward layers from --transition_arc_attention_mlp.  Defaults to the size of the arcs")
    parser.add_argument('--transition_arc_attention_store', choices=['input', 'output'], default='input',
                        help="Which arcs are stored as the keys and values for the attention.  input: each layer's own input, as in a transformer decoder.  output: the output of the last layer, for every layer")
    parser.add_argument('--transition_lookahead', default=False, action='store_true', help="Use the embedding of the next word in the buffer when scoring transitions, with a learned vector once the buffer is empty")
    # Soft skip connections let each step of an LSTM start from an
    # attention-weighted average of its last few states, rather than only
    # the previous state.  For the stack LSTM, the earlier states are after
    # reading shorter prefixes of the stack, so the top of the stack can be
    # read as if some of the heads below it had been skipped.  This is a
    # soft version of the hard skips in Gui et al. (2019), arXiv 1811.03873,
    # with no REINFORCE needed to train it.
    parser.add_argument('--transition_lstm_skip', type=int, default=0, help="Number of earlier states the transition LSTM can attend to when starting each step.  0 or 1 turns this off")
    parser.add_argument('--transition_stack_skip', type=int, default=0, help="Number of earlier states the stack (partial tree) LSTM can attend to when starting each step.  0 or 1 turns this off")
    parser.add_argument('--transition_skip_dim', type=int, default=32, help="Size of the queries and keys of the soft skip attention")
    parser.add_argument('--transition_subtree_combination', type=lambda x: SubtreeCombination[x.upper()], default=SubtreeCombination.NONE,
                        help="Which subtree combination method to use.  {}".format(", ".join(x.name for x in SubtreeCombination)))
    parser.add_argument('--transition_subtree_nonlinearity', type=str, default='none',
                        help="Which non-linearity to use when combining subtrees")
    parser.add_argument('--transition_relation_learning_factor', type=float, default=1.0,
                        help="How much to scale the learning rate of the relations, relative to the transitions")
    parser.add_argument('--reversed', default=False, action='store_true', help='Reverse the sentence before parsing')
    return parser

def parse_args(args=None):
    parser = build_argparse()
    args = parser.parse_args(args=args)
    resolve_peft_args(args, logger)

    if args.wandb_name:
        args.wandb = True

    args = vars(args)
    return args

def main(args=None):
    args = parse_args(args=args)

    utils.set_random_seed(args['seed'])

    logger.info("Running parser in {} mode".format(args['mode']))

    if args['mode'] == 'train':
        return train(args)
    else:
        return evaluate(args)

def arc_attention_name(args):
    """
    Describes the --transition_arc_attention options, for {arc} in --save_name

    Empty without the arc attention.  Otherwise, "arc", then L and the
    number of layers, then I or O for storing the input or output of
    the layers, then MLP for the feed forward layers, or M and their
    size if --transition_arc_attention_mlp_dim is set.  For example,
    arcL1I, arcL2O, arcL1OMLP, or arcL1OM256
    """
    if not args.get('transition_arc_attention', False):
        return ""
    name = "arcL%d" % args.get('transition_arc_attention_layers', 1)
    name += "O" if args.get('transition_arc_attention_store', 'input') == 'output' else "I"
    if args.get('transition_arc_attention_mlp', False):
        mlp_dim = args.get('transition_arc_attention_mlp_dim', None)
        name += "M%d" % mlp_dim if mlp_dim else "MLP"
    return name

def model_file_name(args):
    return utils.standard_model_file_name(args, "parser", arc=arc_attention_name(args))

def midpoint_file_name(model_file):
    """
    The file name for --save_midpoint: the model file with _midpoint added before .pt
    """
    if model_file.endswith(".pt"):
        return model_file[:-3] + "_midpoint.pt"
    return model_file + "_midpoint"

# TODO: refactor with everywhere
def load_pretrain(args):
    pt = None
    if args['pretrain']:
        pretrain_file = pretrain.find_pretrain_file(args['wordvec_pretrain_file'], args['save_dir'], args['shorthand'], args['lang'])
        pt = pretrain.Pretrain(pretrain_file)
    return pt

def train(args):
    model_file = model_file_name(args)
    utils.ensure_dir(os.path.split(model_file)[0])

    # load pretrained vectors if needed
    pretrain = load_pretrain(args)
    args['word_cutoff'] = utils.update_word_cutoff(pretrain, args['word_cutoff'])

    # TODO: refactor.  the exact same thing is done in the tagger
    if args['charlm']:
        if args['charlm_shorthand'] is None:
            raise ValueError("CharLM Shorthand is required for loading pretrained CharLM model...")
        logger.info('Using pretrained contextualized char embedding')
        if not args['charlm_forward_file']:
            args['charlm_forward_file'] = '{}/{}_forward_charlm.pt'.format(args['charlm_save_dir'], args['charlm_shorthand'])
        if not args['charlm_backward_file']:
            args['charlm_backward_file'] = '{}/{}_backward_charlm.pt'.format(args['charlm_save_dir'], args['charlm_shorthand'])

    utils.log_training_args(args, logger)

    # load data
    logger.info("Loading data with batch size {}...".format(args['batch_size']))
    train_file = args['train_file']
    if zipfile.is_zipfile(train_file):
        logger.info("Decompressing %s" % train_file)
        train_data = []
        with zipfile.ZipFile(train_file) as zin:
            for zipped_train_file in zin.namelist():
                with zin.open(zipped_train_file) as fin:
                    logger.info("Reading %s from %s" % (zipped_train_file, train_file))
                    train_str = fin.read()
                    train_str = train_str.decode("utf-8")
                    train_file_data, _, _ = CoNLL.conll2dict(input_str=train_str)
                    logger.info("Train File {} from {}, Data Size: {}".format(zipped_train_file, train_file, len(train_file_data)))
                    train_data.extend(train_file_data)
    else:
        train_data, _, _ = CoNLL.conll2dict(input_file=args['train_file'])
        logger.info("Train File {}, Data Size: {}".format(train_file, len(train_data)))
    # possibly augment the training data with some amount of fake data
    # based on the options chosen
    logger.info("Original data size: {}".format(len(train_data)))
    if args['train_size']:
        if len(train_data) < args['train_size']:
            random.shuffle(train_data)
            train_data = train_data[:args['train_size']]
            logger.info("Limiting training data to %d entries", len(train_data))
        else:
            logger.info("Train data less than %d already, not limiting train data", args['train_size'])
    train_doc = Document(train_data)
    train_batch = DataLoader(train_doc, args['batch_size'], args, pretrain, evaluation=False)
    vocab = train_batch.vocab
    dev_doc = CoNLL.conll2doc(input_file=args['eval_file'])
    dev_batch = DataLoader(dev_doc, args['batch_size'], args, pretrain, vocab=vocab, evaluation=True, sort_during_eval=True)

    # skip training if the language does not have training or dev data
    if len(train_batch) == 0 or len(dev_batch) == 0:
        logger.info("Skip training because no data available...")
        sys.exit(0)

    if args['silver_file'] is None:
        infinite_batch = InfiniteBatch(train_batch)
    else:
        silver_doc = CoNLL.conll2doc(input_file=args['silver_file'])
        silver_batch = DataLoader(silver_doc, args['batch_size'], args, pretrain, vocab=vocab, evaluation=False)
        infinite_batch = InfiniteBatch(train_batch, silver_batch, weights=[1.0, args['silver_weight']])

    if args['wandb']:
        import wandb
        wandb_name = args['wandb_name'] if args['wandb_name'] else "%s_depparse" % args['shorthand']
        wandb.init(name=wandb_name, config=args)
        wandb.run.define_metric('train_loss', summary='min')
        wandb.run.define_metric('dev_score', summary='max')

    logger.info("Training parser...")
    checkpoint_file = None
    if args.get("checkpoint"):
        # calculate checkpoint file name from the save filename
        checkpoint_file = utils.checkpoint_name(args.get("save_dir"), model_file, args.get("checkpoint_save_name"))
        args["checkpoint_save_name"] = checkpoint_file

    # a checkpoint or midpoint saved after the switch to the second optimizer
    # continues in the second stage without switching again
    is_second_stage = False
    if args.get("checkpoint") and os.path.exists(args["checkpoint_save_name"]):
        trainer = Trainer.load(filename=args["checkpoint_save_name"], pretrain=pretrain, args=args, device=args['device'])
        if len(trainer.dev_score_history) > 0:
            logger.info("Continuing from checkpoint %s  Model was previously trained for %d steps, with a best dev score of %.4f", args["checkpoint_save_name"], trainer.global_step, max(trainer.dev_score_history))
        is_second_stage = trainer.args.get("second_stage", False)
    elif args["start_from_midpoint"]:
        if not os.path.exists(args["start_from_midpoint"]):
            raise FileNotFoundError("--start_from_midpoint specified, but the file %s does not exist" % args["start_from_midpoint"])
        if args.get('second_optim', None) is None:
            raise ValueError("--start_from_midpoint needs a second optimizer, but --no_second_optim was set")
        args["second_stage"] = True
        trainer = Trainer.load(filename=args["start_from_midpoint"], pretrain=pretrain, args=args, device=args['device'])
        logger.info("Starting the second stage from %s at step %d", args["start_from_midpoint"], trainer.global_step)
        # the midpoint is the best model so far, as it would be at the switch,
        # so it is the result if the second stage never does better
        trainer.save(model_file)
        is_second_stage = True
    elif args["continue_from"]:
        if not os.path.exists(args["continue_from"]):
            raise FileNotFoundError("--continue_from specified, but the file %s does not exist" % args["continue_from"])
        trainer = Trainer.load(filename=args["continue_from"], pretrain=pretrain, args=args, device=args['device'], reset_history=True)
    else:
        if args['model_type'] == 'graph':
            model_type = GraphTrainer
        elif args['model_type'] == 'transition':
            model_type = TransitionTrainer
        else:
            raise ValueError("Unknown model type %s" % args['model_type'])
        trainer = model_type(args=args, vocab=vocab, pretrain=pretrain, device=args['device'])

    max_steps = args['max_steps']
    current_lr = args['lr']
    global_start_time = time.time()
    format_str = 'Finished STEP {}/{}, loss = {:.6f} ({:.3f} sec/batch), lr: {:.6f}'

    if is_second_stage:
        args["second_stage"] = True
        if args['second_batch_size'] is not None:
            infinite_batch.set_batch_size(args['second_batch_size'])
            infinite_batch.reshuffle()

    # start training
    train_loss = 0
    if args['log_norms']:
        trainer.model.log_norms()
    do_break = False

    epoch_stats = trainer.model.empty_stats()
    total_stats = trainer.model.empty_stats()
    while not do_break:
        batch = infinite_batch.next_batch()

        start_time = time.time()
        trainer.global_step += 1
        loss, batch_stats = trainer.update(batch, eval=False) # update step
        if batch_stats is not None:
            epoch_stats = epoch_stats + batch_stats
            total_stats = total_stats + batch_stats
        train_loss += loss

        # will checkpoint if we switch optimizers or score a new best score
        force_checkpoint = False
        if trainer.global_step % args['log_step'] == 0:
            duration = time.time() - start_time
            logger.info(format_str.format(trainer.global_step, max_steps, loss, duration, current_lr))

        if trainer.global_step % args['eval_interval'] == 0:
            # eval on dev
            logger.info("Evaluating on dev set...")
            dev_preds = predict_dataset(trainer, dev_batch)

            dev_batch.doc.set([HEAD, DEPREL], [y for x in dev_preds for y in x])

            system_pred_file = "{:C}\n\n".format(dev_batch.doc)
            system_pred_file = io.StringIO(system_pred_file)
            _, _, dev_score = scorer.score(system_pred_file, args['eval_file'])

            train_loss = train_loss / args['eval_interval'] # avg loss per batch
            logger.info("step {}: train_loss = {:.6f}, dev_score = {:.4f}".format(trainer.global_step, train_loss, dev_score))
            if epoch_stats is not None:
                logger.info("Additional stats:\n%s", epoch_stats)
                epoch_stats = trainer.model.empty_stats()

            if len(infinite_batch.batches) > 1:
                logger.debug("  training batch usage: %s", infinite_batch.counts)

            if args['wandb']:
                wandb.log({'train_loss': train_loss, 'dev_score': dev_score})

            train_loss = 0

            # save best model
            trainer.dev_score_history += [dev_score]
            if dev_score >= max(trainer.dev_score_history):
                trainer.last_best_step = trainer.global_step
                trainer.save(model_file)
                logger.info("new best model saved.")
                force_checkpoint = True

            for scheduler_name, scheduler in trainer.scheduler.items():
                scheduler.step(num_steps=args['eval_interval'], metrics=dev_score)
                logger.info('scheduler %s: %s', scheduler_name, scheduler.status())
            if args['log_norms']:
                trainer.model.log_norms()

        if not is_second_stage and args.get('second_optim', None) is not None:
            if trainer.global_step - trainer.last_best_step >= args['max_steps_before_stop'] or (args['second_optim_start_step'] is not None and trainer.global_step >= args['second_optim_start_step']):
                logger.info("Switching to second optimizer: {}".format(args.get('second_optim', None)))
                global_step = trainer.global_step
                args["second_stage"] = True
                # release the first stage model and optimizers before loading the second stage
                # the scheduler loop variable also counts: it keeps a reference to an optimizer,
                # which in turn keeps the model parameters and optimizer state alive
                trainer = None
                scheduler = None
                gc.collect()
                utils.empty_device_cache()
                # if the loader gets a model file, it uses secondary optimizer
                # (because of the second_stage = True argument)
                trainer = Trainer.load(filename=model_file, args=args, pretrain=pretrain, device=args['device'])
                logger.info('Reloading best model to continue from current local optimum')

                dev_preds = predict_dataset(trainer, dev_batch)
                dev_batch.doc.set([HEAD, DEPREL], [y for x in dev_preds for y in x])
                system_pred_file = "{:C}\n\n".format(dev_batch.doc)
                system_pred_file = io.StringIO(system_pred_file)
                _, _, dev_score = scorer.score(system_pred_file, args['eval_file'])
                logger.info("Reloaded model with dev score %.4f", dev_score)

                is_second_stage = True
                trainer.global_step = global_step
                trainer.last_best_step = global_step
                if args['second_batch_size'] is not None:
                    infinite_batch.set_batch_size(args['second_batch_size'])
                    infinite_batch.reshuffle()
                if args['save_midpoint']:
                    midpoint_file = midpoint_file_name(model_file)
                    trainer.save(midpoint_file)
                    logger.info("Saved the model for the start of the second stage to %s", midpoint_file)
                force_checkpoint = True
        else:
            if trainer.global_step - trainer.last_best_step >= args['max_steps_before_stop']:
                do_break = True
                break

        if trainer.global_step % args['eval_interval'] == 0 or force_checkpoint:
            # if we need to save checkpoint, do so
            # (save after switching the optimizer, if applicable, so that
            # the new optimizer is the optimizer used if a restart happens)
            if checkpoint_file is not None:
                trainer.save(checkpoint_file, save_optimizer=True)
                logger.info("new model checkpoint saved.")

        if trainer.global_step >= args['max_steps']:
            do_break = True
            break

    logger.info("Training ended with {} steps.".format(trainer.global_step))

    if args['wandb']:
        wandb.finish()

    if len(trainer.dev_score_history) > 0:
        # TODO: technically the iteration position will be wrong if
        # the eval_interval changed when running from a checkpoint
        # could fix this by saving step & score instead of just score
        best_f, best_eval = max(trainer.dev_score_history)*100, np.argmax(trainer.dev_score_history)+1
        logger.info("Best dev F1 = {:.2f}, at iteration = {}".format(best_f, best_eval * args['eval_interval']))
    else:
        logger.info("Dev set never evaluated.  Saving final model.")
        trainer.save(model_file)

    return trainer, _

def evaluate(args):
    model_file = model_file_name(args)
    # load pretrained vectors if needed
    pretrain = load_pretrain(args)

    load_args = {'charlm_forward_file': args.get('charlm_forward_file', None),
                 'charlm_backward_file': args.get('charlm_backward_file', None)}

    # load model
    logger.info("Loading model from: {}".format(model_file))
    # we make and use a blank FoundationCache in case the model is an ensemble,
    # in which case we don't need N different copies of the same charlm/bert
    trainer = Trainer.load(pretrain=pretrain, filename=model_file, device=args['device'], args=load_args, foundation_cache=FoundationCache())
    if args['log_norms']:
        trainer.model.log_norms()
    return trainer, evaluate_trainer(args, trainer, pretrain)

def evaluate_trainer(args, trainer, pretrain):
    system_pred_file = args['output_file']
    loaded_args, vocab = trainer.args, trainer.vocab

    # load config
    for k in args:
        if k.endswith('_dir') or k.endswith('_file') or k in ['shorthand'] or k == 'mode':
            loaded_args[k] = args[k]

    # load data
    logger.info("Loading data with batch size {}...".format(args['batch_size']))
    doc = CoNLL.conll2doc(input_file=args['eval_file'])
    batch = DataLoader(doc, args['batch_size'], loaded_args, pretrain, vocab=vocab, evaluation=True, sort_during_eval=True)

    preds = predict_dataset(trainer, batch, resolve_head_constraints=args.get('resolve_head_constraints', False))

    # write to file and score
    batch.doc.set([HEAD, DEPREL], [y for x in preds for y in x])
    if system_pred_file:
        CoNLL.write_doc2conll(batch.doc, system_pred_file)

    # check the predicted parses for heads with more than one nsubj/csubj
    # or more than one obj, since these are not enforced by the parsing
    # algorithm itself (unlike the single root constraint)
    scorer.check_head_constraint_violations(batch.doc)

    if args['gold_labels']:
        gold_doc = CoNLL.conll2doc(input_file=args['eval_file'])

        # Check for None ... otherwise an inscrutable error occurs later in the scorer
        for sent_idx, sentence in enumerate(gold_doc.sentences):
            for word_idx, word in enumerate(sentence.words):
                if word.deprel is None:
                    raise ValueError("Gold document {} has a None at sentence {} word {}\n{:C}".format(args['eval_file'], sent_idx, word_idx, sentence))

        scorer.score_named_dependencies(batch.doc, gold_doc, args['output_latex'])
        system_pred_file = "{:C}\n\n".format(batch.doc)
        system_pred_file = io.StringIO(system_pred_file)            
        _, _, score = scorer.score(system_pred_file, args['eval_file'])

        logger.info("Parser score on %s file %s: %.2f", args['shorthand'], args['eval_file'], score*100)

    return batch.doc

if __name__ == '__main__':
    main()
