"""
Entry point for training and evaluating a POS/morphological features tagger.

This tagger uses highway BiLSTM layers with character and word-level representations, and biaffine classifiers
to produce consistent POS and UFeats predictions.
For details please refer to paper: https://nlp.stanford.edu/pubs/qi2018universal.pdf.
"""

import argparse
from collections import defaultdict
import logging
import io
import re
import os
import time
import zipfile

import numpy as np
import torch
from torch import nn, optim

from stanza.models.common.bert_embedding import add_word_spacing_args
from stanza.models.pos.data import Dataset, ShuffledDataset
from stanza.models.pos.tag_columns import TAG_LINK_EMB, TAG_LINKS, build_tag_columns, set_misc_value, tag_columns_from_args
from stanza.models.pos.trainer import Trainer
from stanza.models.pos import scorer
from stanza.models.common import utils
from stanza.models.common import pretrain
from stanza.models.common.doc import *
from stanza.models.common.foundation_cache import FoundationCache
from stanza.models.common.peft_config import add_peft_args, resolve_peft_args
from stanza.models import _training_logging
from stanza.utils.conll import CoNLL
from stanza.models.common.utils import bert_model_name

logger = logging.getLogger('stanza')

def build_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/pos', help='Root dir for saving models.')
    parser.add_argument('--wordvec_pretrain_file', type=str, default=None, help='Exact name of the pretrain file to read')
    parser.add_argument('--train_file', type=str, default=None, help='Input file for training.')
    parser.add_argument('--eval_file', type=str, default=None, help='Input file for scoring.')
    parser.add_argument('--output_file', type=str, default=None, help='Output CoNLL-U file.')
    parser.add_argument('--no_gold_labels', dest='gold_labels', action='store_false', help="Don't score the eval file - perhaps it has no gold labels, for example.  Cannot be used at training time")
    parser.add_argument('--train_ratios', type=str, default=None, help='How much of each training file to use per epoch, semicolon separated.  1.0 is a full pass.  Plain numbers are one per entry in --train_file, and a zip gives its ratio to each file inside it.  Alternatively, "name=ratio" entries match a file by name, including a file inside a zip, with any bare number in the same spec as the ratio for everything else.  Example: "1.0;bho_iit.conllu=0.3".')
    parser.add_argument('--extra_tag_columns', type=str, default=None, help='Additional tag columns to predict, beyond upos/xpos/feats.  Semicolon separated, each "name" or "name=MISC_KEY", read from the MISC field of the training files.  Example: "bis=BIS" to train a fourth head on a corpus tagged with a different POS scheme.  See extra_tag_columns.md for some English results')
    parser.add_argument('--write_extra_tag_columns', action='store_true', default=False, help='Write the extra tag columns into the MISC field of the output file.  There is no conllu column for them, so they are dropped otherwise.')
    parser.add_argument('--tag_column_parents', type=str, default=None, help='Which columns each output layer is conditioned on.  Semicolon separated "child=parent" or "child=parent,parent".  Everything hangs off upos by default.  Example: "bis=upos;xpos=bis" to feed upos into the bis layer and bis into the xpos layer.')
    parser.add_argument('--tag_column_link', type=str, default=TAG_LINK_EMB, choices=TAG_LINKS, help='What a parent column hands to its children.  "tag_emb" embeds the parent tag, gold while training when the batch has it and predicted otherwise.  "hidden" hands over the parent hidden layer, which is wider and needs no tag at all.')
    parser.add_argument('--detach_parent_tags', action='store_true', default=False, help='Stop the gradient at the parent, so a child column does not train the layers it is conditioned on.  Only meaningful with --tag_column_link hidden.')
    parser.add_argument('--upos_word_regex', type=str, default=None, help='Regex to use to build a confusion matrix specifically for those words.  Example use case, to test whether adding "como" as a VERB to the Spanish dataset caused errors on ADV or SCONJ usages.  Uses "search", so an example regex for that test would be "^(?i:como)$"')
    parser.add_argument('--feature_confusion', type=lambda x: [y for y in x.split(',') if y], default=None, help='Comma separated features which get a confusion matrix when scoring, such as "Mood,VerbForm".  Every feature gets one by default')
    parser.add_argument('--no_feature_confusion', dest='feature_confusion', action='store_const', const=[], help='Do not print any feature confusion matrices when scoring')
    parser.add_argument('--no_tag_breakdown', dest='tag_breakdown', action='store_false', default=True, help='When scoring, only print the overall UPOS/XPOS/UFeats/AllTags scores, not the F1 of each tag and feature value or the feature confusion matrices')

    parser.add_argument('--mode', default='train', choices=['train', 'predict'])
    parser.add_argument('--lang', type=str, help='Language')
    parser.add_argument('--shorthand', type=str, help="Treebank shorthand")

    parser.add_argument('--hidden_dim', type=int, default=200)
    parser.add_argument('--char_hidden_dim', type=int, default=400)
    parser.add_argument('--deep_biaff_hidden_dim', type=int, default=400)
    parser.add_argument('--composite_deep_biaff_hidden_dim', type=int, default=100)
    parser.add_argument('--word_emb_dim', type=int, default=75, help='Dimension of the finetuned word embedding.  Set to 0 to turn off')
    parser.add_argument('--word_cutoff', type=int, default=None, help='How common a word must be to include it in the finetuned word embedding.  If not set, small word vector files will be 0, larger will be %d' % utils.DEFAULT_WORD_CUTOFF)
    parser.add_argument('--char_emb_dim', type=int, default=100)
    parser.add_argument('--tag_emb_dim', type=int, default=50)
    parser.add_argument('--charlm_transform_dim', type=int, default=None, help='Transform the pretrained charlm to this dimension.  If not set, no transform is used')
    parser.add_argument('--transformed_dim', type=int, default=125)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--char_num_layers', type=int, default=1)
    parser.add_argument('--word_dropout', type=float, default=0.33)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--rec_dropout', type=float, default=0, help="Recurrent dropout")
    parser.add_argument('--char_rec_dropout', type=float, default=0, help="Recurrent dropout")

    # TODO: refactor charlm arguments for models which use it?
    parser.add_argument('--no_char', dest='char', action='store_false', help="Turn off character model.")
    parser.add_argument('--char_bidirectional', dest='char_bidirectional', action='store_true', help="Use a bidirectional version of the non-pretrained charlm.  Doesn't help much, makes the models larger")
    parser.add_argument('--char_lowercase', dest='char_lowercase', action='store_true', help="Use lowercased characters in character model.")
    parser.add_argument('--charlm', action='store_true', help="Turn on contextualized char embedding using pretrained character-level language model.")
    parser.add_argument('--charlm_save_dir', type=str, default='saved_models/charlm', help="Root dir for pretrained character-level language model.")
    parser.add_argument('--charlm_shorthand', type=str, default=None, help="Shorthand for character-level language model training corpus.")
    parser.add_argument('--charlm_forward_file', type=str, default=None, help="Exact path to use for forward charlm")
    parser.add_argument('--charlm_backward_file', type=str, default=None, help="Exact path to use for backward charlm")

    parser.add_argument('--bert_model', type=bert_model_name, default=None, help="Use an external bert model (requires the transformers package)")
    parser.add_argument('--no_bert_model', dest='bert_model', action="store_const", const=None, help="Don't use bert")
    # On uk IU, the learned mix of the last 4 layers was at or slightly
    # above the unweighted average of layers -4, -3, -2 on dev for each
    # of four transformers (+0.01 to +0.30 AllTags), and within noise on
    # test (-0.17 to +0.17).  The mix can also weight the last layer,
    # which for pre-LN transformers such as ModernBERT is normalized,
    # unlike the much larger layers before it
    parser.add_argument('--bert_hidden_layers', type=int, default=4, help="How many layers of hidden state to use from the transformer, with a learned weight for each")
    parser.add_argument('--bert_hidden_layers_original', action='store_const', const=None, dest='bert_hidden_layers', help='Use the unweighted average of layers -4, -3, -2 of the transformer.  Models saved without bert_hidden_layers use this')
    add_word_spacing_args(parser)
    parser.add_argument('--bert_finetune', default=False, action='store_true', help='Finetune the bert (or other transformer)')
    parser.add_argument('--no_bert_finetune', dest='bert_finetune', action='store_false', help="Don't finetune the bert (or other transformer)")
    parser.add_argument('--bert_learning_rate', default=1.0, type=float, help='Scale the learning rate for transformer finetuning by this much')

    parser.add_argument('--no_pretrain', dest='pretrain', action='store_false', help="Turn off pretrained embeddings.")
    parser.add_argument('--share_hid', action='store_true', help="Share hidden representations for UPOS, XPOS and UFeats.")
    parser.set_defaults(share_hid=False)

    parser.add_argument('--sample_train', type=float, default=1.0, help='Subsample training data.')
    parser.add_argument('--optim', type=str, default='adam', help='sgd, adagrad, adam, adamw, adamax, or adadelta.  madgrad as an optional dependency')
    parser.add_argument('--second_optim', type=str, default='amsgrad', help='Optimizer for the second half of training.  Default is Adam with AMSGrad')
    parser.add_argument('--second_optim_reload', default=False, action='store_true', help='Reload the best model instead of continuing from current model if the first optimizer stalls out.  This does not seem to help, but might be useful for further experiments')
    parser.add_argument('--no_second_optim', action='store_const', const=None, dest='second_optim', help="Don't use a second optimizer - only use the first optimizer")
    parser.add_argument('--lr', type=float, default=3e-3, help='Learning rate')
    parser.add_argument('--second_lr', type=float, default=None, help='Alternate learning rate for the second optimizer')
    parser.add_argument('--initial_weight_decay', type=float, default=None, help='Optimizer weight decay for the first optimizer')
    parser.add_argument('--second_weight_decay', type=float, default=None, help='Optimizer weight decay for the second optimizer')
    parser.add_argument('--beta2', type=float, default=0.95)

    parser.add_argument('--max_steps', type=int, default=50000)
    parser.add_argument('--eval_interval', type=int, default=100)
    parser.add_argument('--fix_eval_interval', dest='adapt_eval_interval', action='store_false', \
            help="Use fixed evaluation interval for all treebanks, otherwise by default the interval will be increased for larger treebanks.")
    parser.add_argument('--max_steps_before_stop', type=int, default=3000, help='Changes learning method or early terminates after this many steps if the dev scores are not improving')
    parser.add_argument('--batch_size', type=int, default=250)
    parser.add_argument('--batch_maximum_tokens', type=int, default=5000, help='When run in a Pipeline, limit a batch to this many tokens to help avoid OOM for long sentences')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Gradient clipping.')
    parser.add_argument('--log_step', type=int, default=20, help='Print log every k steps.')
    parser.add_argument('--log_norms', action='store_true', default=False, help='Log the norms of all the parameters (noisy!)')
    parser.add_argument('--save_dir', type=str, default='saved_models/pos', help='Root dir for saving models.')
    parser.add_argument('--save_name', type=str, default="{shorthand}_{embedding}_tagger.pt", help="File name to save the model")
    parser.add_argument('--save_each', default=False, action='store_true', help="Save each checkpoint to its own model.  Will take up a bunch of space")

    parser.add_argument('--seed', type=int, default=1234)
    add_peft_args(parser)
    utils.add_device_args(parser)

    parser.add_argument('--augment_nopunct', type=float, default=None, help='Augment the training data by copying this fraction of punct-ending sentences as non-punct.  Default of None will aim for roughly 50%%')
    parser.add_argument('--drop_initial_punct_prob', type=float, default=0.20, help='Probability to drop a leading inverted question or exclamation mark (¿/¡) from a sentence, for languages such as Spanish and Catalan where it should be optional')

    parser.add_argument('--wandb', action='store_true', help='Start a wandb session and write the results of training.  Only applies to training.  Use --wandb_name instead to specify a name')
    parser.add_argument('--wandb_name', default=None, help='Name of a wandb session to start when training.  Will default to the dataset short name')
    return parser

def parse_args(args=None):
    parser = build_argparse()
    args = parser.parse_args(args=args)
    resolve_peft_args(args, logger)

    if args.augment_nopunct is None:
        args.augment_nopunct = 0.25

    if args.wandb_name:
        args.wandb = True

    if not args.share_hid and args.tag_emb_dim == 0:
        raise ValueError("Cannot have tag_emb_dim==0 with share_hid==False, as the tags will be embedded for the next layer")

    args = vars(args)
    args['tag_columns'] = build_tag_columns(args['extra_tag_columns'], args['tag_column_parents'])
    return args

def main(args=None):
    args = parse_args(args=args)

    utils.set_random_seed(args['seed'])

    logger.info("Running tagger in {} mode".format(args['mode']))

    if args['mode'] == 'train':
        return train(args)
    else:
        return evaluate(args)

def model_file_name(args):
    return utils.standard_model_file_name(args, "tagger")

def save_each_file_name(args):
    model_file = model_file_name(args)
    pieces = os.path.splitext(model_file)
    return pieces[0] + "_%05d" + pieces[1]

def load_pretrain(args):
    pt = None
    if args['pretrain']:
        pretrain_file = pretrain.find_pretrain_file(args['wordvec_pretrain_file'], args['save_dir'], args['shorthand'], args['lang'])
        pt = pretrain.Pretrain(pretrain_file)
    return pt

def set_predictions(doc, trainer, preds, extra_preds=None):
    """
    Put the predictions back on the document

    The three native columns go to their own conllu fields.  An extra
    tagset has no field of its own, so it goes into MISC under the key
    it was read from, leaving whatever else is in MISC alone.
    """
    doc.set(output_fields(trainer), [y for x in preds for y in x])
    if not extra_preds:
        return

    extra_columns = [x for x in trainer.model.tag_columns if not x.output]
    if not extra_columns:
        return

    values = [y for x in extra_preds for y in x]
    misc = doc.get(MISC)
    if len(misc) != len(values):
        raise ValueError("Predicted %d words but the document has %d" % (len(values), len(misc)))
    updated = []
    for old_misc, tags in zip(misc, values):
        for column, tag in zip(extra_columns, tags):
            old_misc = set_misc_value(old_misc, column.misc_key, tag)
        updated.append(old_misc)
    doc.set([MISC], updated)

def output_fields(trainer):
    """
    Which Document fields the trainer's predictions line up with, in order

    Trainer.predict only returns the columns which have somewhere in
    the document to go, so this is the matching list of fields.
    """
    return [column.field for column in trainer.model.tag_columns if column.output]

# the columns the UD scorer knows how to score on their own
SCORER_NAMES = {"upos": "UPOS", "xpos": "XPOS", "feats": "UFeats"}

def get_eval_type(dev_batch):
    """
    If there is only one column to score in the dev set, use that instead of AllTags

    Only the three native columns are considered.  An extra tagset is
    not written to the output conllu, so it can't be scored here, and
    letting it into the dev score would mean choosing the model which
    is best at the auxiliary task.
    """
    scoreable = [name for name in SCORER_NAMES if dev_batch.has_tags.get(name)]
    if len(scoreable) == 1:
        return SCORER_NAMES[scoreable[0]]
    return "AllTags"

def parse_train_ratios(spec):
    """
    Read --train_ratios into a list of positional ratios and a table of named ones

    A spec of plain numbers is positional, one per entry in --train_file.
    A spec with any "name=ratio" entry is by name instead, matching the
    name of a file or of a file inside a zip, with a bare number in the
    same spec as the ratio for anything not named.
    """
    if not spec:
        return [], {}, 1.0

    positional = []
    named = {}
    default = None
    for piece in spec.split(";"):
        piece = piece.strip()
        if not piece:
            continue
        name, sep, value = piece.rpartition("=")
        try:
            ratio = float(value)
        except ValueError:
            # raise from None, as the float error underneath says less
            # than the message here and only buries it
            if not sep:
                raise ValueError("Could not read '%s' in --train_ratios as a number.  To give a ratio to one file by name, write it as %s=<ratio>" % (piece, piece)) from None
            raise ValueError("Could not read the ratio for '%s' in --train_ratios: '%s' is not a number" % (name, value)) from None
        if ratio < 0:
            raise ValueError("--train_ratios cannot be negative: %s" % spec)
        if sep:
            if name in named:
                raise ValueError("'%s' listed twice in --train_ratios" % name)
            named[name] = ratio
        elif named or default is not None:
            if default is not None:
                raise ValueError("--train_ratios has more than one unnamed ratio to use as the default: %s" % spec)
            default = ratio
        else:
            positional.append(ratio)

    if named:
        # a spec which names anything is entirely by name, and any
        # numbers in it are the default rather than positions
        if len(positional) > 1:
            raise ValueError("--train_ratios mixes named ratios with more than one positional ratio: %s" % spec)
        if positional:
            if default is not None:
                raise ValueError("--train_ratios has more than one unnamed ratio to use as the default: %s" % spec)
            default = positional.pop()
    return positional, named, 1.0 if default is None else default

def train_file_ratio(positional, named, default, index, names):
    """
    The ratio for one training file, which may be inside a zip

    names are the ways this file can be referred to, most specific
    first: for a file in a zip, the name inside the zip and then the zip
    itself.
    """
    if named:
        for name in names:
            if name in named:
                return named[name]
            if os.path.basename(name) in named:
                return named[os.path.basename(name)]
        return default
    if not positional:
        return default
    return positional[index]

def load_training_data(args, pretrain):
    train_docs = []
    raw_train_files = args['train_file'].split(";")
    positional, named, default_ratio = parse_train_ratios(args.get('train_ratios'))
    if positional and len(positional) != len(raw_train_files):
        raise ValueError("Got %d --train_ratios for %d files in --train_file" % (len(positional), len(raw_train_files)))
    doc_ratios = []
    train_files = []
    for file_index, train_file in enumerate(raw_train_files):
        file_ratio = train_file_ratio(positional, named, default_ratio, file_index, [train_file])
        if zipfile.is_zipfile(train_file):
            logger.info("Decompressing %s" % train_file)
            with zipfile.ZipFile(train_file) as zin:
                for zipped_train_file in zin.namelist():
                    with zin.open(zipped_train_file) as fin:
                        logger.info("Reading %s from %s" % (zipped_train_file, train_file))
                        train_str = fin.read()
                        train_str = train_str.decode("utf-8")
                        train_file_data, _, _ = CoNLL.conll2dict(input_str=train_str)
                        logger.info("Train File {} from {}, Data Size: {}".format(zipped_train_file, train_file, len(train_file_data)))
                        train_docs.append(Document(train_file_data))
                        doc_ratios.append(train_file_ratio(positional, named, file_ratio,
                                                           file_index, [zipped_train_file, train_file]))
                        train_files.append("%s %s" % (train_file, zipped_train_file))
        else:
            logger.info("Reading %s" % train_file)
            # train_data is now a list of sentences, where each sentence is a
            # list of words, in which each word is a dict of conll attributes
            train_file_data, _, _ = CoNLL.conll2dict(input_file=train_file)
            logger.info("Train File {}, Data Size: {}".format(train_file, len(train_file_data)))
            train_docs.append(Document(train_file_data))
            doc_ratios.append(file_ratio)
            train_files.append(train_file)
    if named:
        matched = set()
        for train_file in train_files:
            for piece in train_file.split(" "):
                matched.add(piece)
                matched.add(os.path.basename(piece))
        unmatched = sorted(set(named) - matched)
        if unmatched:
            raise ValueError("--train_ratios names files which are not in the training data: %s" % ", ".join(unmatched))
    if sum(len(x.sentences) for x in train_docs) == 0:
        raise RuntimeError("Training data for the tagger is empty: %s" % args['train_file'])
    # we want to ensure that the model is able te output _ for empty columns,
    # but create batches whereby if a doc has upos/xpos tags we include them all.
    # therefore, we create separate datasets and loaders for each input training file,
    # which will ensure the system be able to see batches with both upos available
    # and upos unavailable depending on what the availability in the file is.
    tag_columns = tag_columns_from_args(args)
    vocab = Dataset.init_vocab(train_docs, args, tag_columns)
    train_data = [Dataset(i, args, pretrain, vocab=vocab, evaluation=False, tag_columns=tag_columns)
                  for i in train_docs]
    for train_file, td in zip(train_files, train_data):
        for name in td.tag_names:
            if not td.has_tags[name]:
                logger.info("No %s in %s" % (name, train_file))

    # reject partially tagged upos or xpos documents
    # otherwise, the model will learn to output blanks for some words,
    # which is probably a confusing result
    # (and definitely throws off the depparse)
    # another option would be to treat those as masked out
    for td_idx, td in enumerate(train_data):
        if td.has_upos:
            upos_data = td.doc.get(UPOS, as_sentences=True)
            for sentence_idx, sentence in enumerate(upos_data):
                for word_idx, upos in enumerate(sentence):
                    if upos == '_' or upos is None:
                        conll = "{:C}".format(td.doc.sentences[sentence_idx])
                        raise RuntimeError("Found a blank tag in the UPOS at sentence %d word %d of %s.\n%s" % ((sentence_idx+1), (word_idx+1), train_files[td_idx], conll))

    # here we make sure the model will learn to output _ for empty columns
    # if *any* dataset has data for a column,
    # we consider that data enough to train the model on that column
    # otherwise, we want to train the model to always output blanks
    for column in tag_columns:
        if not any(td.has_tags[column.name] for td in train_data):
            logger.info("No %s in any training file: training the model to always output blanks for it" % column.name)
            for td in train_data:
                td.has_tags[column.name] = True
    # calculate the batches
    train_batches = ShuffledDataset(train_data, args["batch_size"], ratios=doc_ratios)
    return vocab, train_data, train_batches

def train(args):
    model_file = model_file_name(args)
    utils.ensure_dir(os.path.split(model_file)[0])

    if args['save_each']:
        # so models.pt -> models_0001.pt, etc
        model_save_each_file = save_each_file_name(args)
        logger.info("Saving each checkpoint to %s" % model_save_each_file)

    # load pretrained vectors if needed
    pretrain = load_pretrain(args)
    args['word_cutoff'] = utils.update_word_cutoff(pretrain, args['word_cutoff'])

    if args['charlm']:
        if args['charlm_shorthand'] is None:
            raise ValueError("CharLM Shorthand is required for loading pretrained CharLM model...")
        logger.info('Using pretrained contextualized char embedding')
        if not args['charlm_forward_file']:
            args['charlm_forward_file'] = '{}/{}_forward_charlm.pt'.format(args['charlm_save_dir'], args['charlm_shorthand'])
        if not args['charlm_backward_file']:
            args['charlm_backward_file'] = '{}/{}_backward_charlm.pt'.format(args['charlm_save_dir'], args['charlm_shorthand'])

    # load data
    logger.info("Loading data with batch size {}...".format(args['batch_size']))
    vocab, train_data, train_batches = load_training_data(args, pretrain)

    dev_doc = CoNLL.conll2doc(input_file=args['eval_file'])
    dev_data = Dataset(dev_doc, args, pretrain, vocab=vocab, evaluation=True, sort_during_eval=True)
    dev_batch = dev_data.to_loader(batch_size=args["batch_size"])

    eval_type = get_eval_type(dev_data)

    # skip training if the language does not have training or dev data
    # sum(...) to check if all of the training files are empty
    if sum(len(td) for td in train_data) == 0 or len(dev_data) == 0:
        logger.info("Skip training because no data available...")
        return None, None

    if args['wandb']:
        import wandb
        wandb_name = args['wandb_name'] if args['wandb_name'] else "%s_tagger" % args['shorthand']
        wandb.init(name=wandb_name, config=args)
        wandb.run.define_metric('train_loss', summary='min')
        wandb.run.define_metric('dev_score', summary='max')

    logger.info("Training tagger...")
    foundation_cache = FoundationCache()
    trainer = Trainer(args=args, vocab=vocab, pretrain=pretrain, device=args['device'], foundation_cache=foundation_cache)

    global_step = 0
    max_steps = args['max_steps']
    dev_score_history = []
    best_dev_preds = []
    current_lr = args['lr']
    global_start_time = time.time()
    format_str = 'Finished STEP {}/{}, loss = {:.6f} ({:.3f} sec/batch), lr: {:.6f}'

    logger.debug("Training model on device %s", next(trainer.model.parameters()).device)

    if args['adapt_eval_interval']:
        args['eval_interval'] = utils.get_adaptive_eval_interval(dev_data.num_examples, 2000, args['eval_interval'])
        logger.info("Evaluating the model every {} steps...".format(args['eval_interval']))

    if args['save_each']:
        logger.info("Saving initial checkpoint to %s" % (model_save_each_file % global_step))
        trainer.save(model_save_each_file % global_step)

    using_amsgrad = False
    last_best_step = 0
    # start training
    train_loss = 0
    if args['log_norms']:
        trainer.model.log_norms()
    while True:
        do_break = False
        for i, batch in enumerate(train_batches):
            start_time = time.time()
            global_step += 1
            loss = trainer.update(batch, eval=False) # update step
            train_loss += loss
            if global_step % args['log_step'] == 0:
                duration = time.time() - start_time
                logger.info(format_str.format(global_step, max_steps, loss, duration, current_lr))
                if args['log_norms']:
                    trainer.model.log_norms()

            if global_step % args['eval_interval'] == 0:
                # eval on dev
                logger.info("Evaluating on dev set...")
                dev_preds = []
                dev_extra = []
                indices = []
                for batch in dev_batch:
                    preds, extra = trainer.predict(batch, extra_columns=True)
                    dev_preds += preds
                    dev_extra += extra
                    indices.extend(batch.idx)
                dev_preds = utils.unsort(dev_preds, indices)
                dev_extra = utils.unsort(dev_extra, indices)
                set_predictions(dev_data.doc, trainer, dev_preds,
                                dev_extra if args.get('write_extra_tag_columns') else None)

                system_pred_file = "{:C}\n\n".format(dev_data.doc)
                system_pred_file = io.StringIO(system_pred_file)

                _, _, dev_score = scorer.score(system_pred_file, args['eval_file'], eval_type=eval_type)

                train_loss = train_loss / args['eval_interval'] # avg loss per batch
                logger.info("step {}: train_loss = {:.6f}, dev_score = {:.4f}".format(global_step, train_loss, dev_score))

                if args['wandb']:
                    wandb.log({'train_loss': train_loss, 'dev_score': dev_score})

                train_loss = 0

                if args['save_each']:
                    logger.info("Saving checkpoint to %s" % (model_save_each_file % global_step))
                    trainer.save(model_save_each_file % global_step)

                # save best model
                if len(dev_score_history) == 0 or dev_score > max(dev_score_history):
                    last_best_step = global_step
                    trainer.save(model_file)
                    logger.info("new best model saved.")
                    best_dev_preds = dev_preds

                dev_score_history += [dev_score]

            if global_step - last_best_step >= args['max_steps_before_stop']:
                if not using_amsgrad and args['second_optim'] is not None:
                    logger.info("Switching to second optimizer: {}".format(args['second_optim']))
                    if args['second_optim_reload']:
                        logger.info('Reloading best model to continue from current local optimum')
                        trainer = Trainer(args=args, vocab=trainer.vocab, pretrain=pretrain, model_file=model_file, device=args['device'], foundation_cache=foundation_cache)
                    last_best_step = global_step
                    using_amsgrad = True
                    lr = args['second_lr']
                    if lr is None:
                        lr = args['lr']
                    trainer.optimizer = utils.get_optimizer(args['second_optim'], trainer.model, lr=lr, betas=(.9, args['beta2']), eps=1e-6, weight_decay=args['second_weight_decay'])
                else:
                    logger.info("Early termination: have not improved in {} steps".format(args['max_steps_before_stop']))
                    do_break = True
                    break

            if global_step >= args['max_steps']:
                do_break = True
                break

        if do_break: break

    logger.info("Training ended with {} steps.".format(global_step))

    if args['wandb']:
        wandb.finish()

    if len(dev_score_history) > 0:
        best_f, best_eval = max(dev_score_history)*100, np.argmax(dev_score_history)+1
        logger.info("Best dev F1 = {:.2f}, at iteration = {}".format(best_f, best_eval * args['eval_interval']))
    else:
        logger.info("Dev set never evaluated.  Saving final model.")
        trainer.save(model_file)

    return trainer, _

def load_evaluation_trainer(args):
    """
    Loads the model and pretrain described by args, for use with evaluate_trainer

    Returns trainer, pretrain
    """
    # file paths
    model_file = model_file_name(args)

    pretrain = load_pretrain(args)

    load_args = {'charlm_forward_file': args.get('charlm_forward_file', None),
                 'charlm_backward_file': args.get('charlm_backward_file', None)}

    # load model
    logger.info("Loading model from: {}".format(model_file))
    trainer = Trainer(pretrain=pretrain, model_file=model_file, device=args['device'], args=load_args)
    return trainer, pretrain

def evaluate(args):
    trainer, pretrain = load_evaluation_trainer(args)
    result_doc = evaluate_trainer(args, trainer, pretrain)
    return trainer, result_doc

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
    dev_data = Dataset(doc, loaded_args, pretrain, vocab=vocab, evaluation=True, sort_during_eval=True)
    dev_batch = dev_data.to_loader(batch_size=args['batch_size'])

    eval_type = get_eval_type(dev_data)

    if len(dev_batch) > 0:
        logger.info("Start evaluation...")
        preds = []
        extra_preds = []
        indices = []
        with torch.no_grad():
            for b in dev_batch:
                batch_preds, batch_extra = trainer.predict(b, extra_columns=True)
                preds += batch_preds
                extra_preds += batch_extra
                indices.extend(b.idx)
    else:
        # skip eval if dev data does not exist
        preds = []
        extra_preds = []

    preds = utils.unsort(preds, indices)
    extra_preds = utils.unsort(extra_preds, indices) if extra_preds else []

    # write to file and score
    # If a upos_word_regex was supplied, collect gold UPOS tags before the .set()
    # call overwrites them, so we can build a confusion matrix afterwards.
    if args.get('upos_word_regex'):
        compiled_regex = re.compile(args['upos_word_regex'])
        gold_upos = doc.get([UPOS], as_sentences=True)
        word_texts = doc.get([TEXT], as_sentences=True)

    set_predictions(dev_data.doc, trainer, preds,
                    extra_preds if args.get('write_extra_tag_columns') else None)

    if args.get('upos_word_regex'):
        pred_upos = dev_data.doc.get([UPOS], as_sentences=True)
        confusion = defaultdict(lambda: defaultdict(int))
        for sent_gold, sent_pred, sent_text in zip(gold_upos, pred_upos, word_texts):
            for gold_tag, pred_tag, text in zip(sent_gold, sent_pred, sent_text):
                if compiled_regex.search(text):
                    confusion[gold_tag][pred_tag] += 1
        if any(confusion.values()):
            from stanza.utils.confusion import format_confusion
            logger.info("Confusion matrix for words matching /%s/:\n%s",
                        args['upos_word_regex'], format_confusion(confusion, hide_zeroes=True))
        else:
            logger.info("No words matched the regex /%s/", args['upos_word_regex'])

    if system_pred_file:
        CoNLL.write_doc2conll(dev_data.doc, system_pred_file)

    if args['gold_labels']:
        gold_doc = CoNLL.conll2doc(input_file=args['eval_file'])
        if args.get('tag_breakdown', True):
            scorer.score_named_tags(dev_data.doc, gold_doc, args.get('feature_confusion'))

        system_pred_file = "{:C}\n\n".format(dev_data.doc)
        system_pred_file = io.StringIO(system_pred_file)
        _, _, score = scorer.score(system_pred_file, args['eval_file'], eval_type=eval_type)
        logger.info("POS Tagger score on %s file %s: %.2f", args['shorthand'], args['eval_file'], score*100)

    return dev_data.doc

if __name__ == '__main__':
    main()
