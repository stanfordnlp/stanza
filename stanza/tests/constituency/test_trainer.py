from collections import defaultdict, Counter
import logging
import random
import re
import pathlib
import tempfile

import pytest
import torch
from torch import nn
from torch import optim

from stanza import Pipeline

from stanza.models import constituency_parser
from stanza.models.common import pretrain
from stanza.models.common.bert_embedding import load_bert, load_tokenizer
from stanza.models.common.foundation_cache import FoundationCache
from stanza.models.common.utils import set_random_seed
from stanza.models.constituency import lstm_model
from stanza.models.constituency.parse_transitions import Transition
from stanza.models.constituency import parser_training
from stanza.models.constituency.parser_training import describe_lr_changes, update_bert_learning_rate
from stanza.models.constituency import trainer
from stanza.models.constituency import transition_sequence
from stanza.models.constituency import tree_reader
from stanza.models.constituency.parse_tree import Tree
from stanza.tests import *

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

@pytest.fixture(autouse=True)
def quiet_trainer(caplog):
    """
    The trainer logs a lot at INFO.  caplog puts the level back after each test
    """
    caplog.set_level(logging.WARNING, logger='stanza.constituency.trainer')

TREEBANK = """
( (S
    (VP (VBG Enjoying)
      (NP (PRP$  my) (JJ favorite) (NN Friday) (NN tradition)))
    (. .)))

( (NP
    (VP (VBG Sitting)
      (PP (IN in)
        (NP (DT a) (RB stifling) (JJ hot) (NNP South) (NNP Station)))
      (VP (VBG waiting)
        (PP (IN for)
          (NP (PRP$  my) (JJ delayed) (NNP @MBTA) (NN train)))))
    (. .)))

( (S
    (NP (PRP I))
    (VP
      (ADVP (RB really))
      (VBP hate)
      (NP (DT the) (NNP @MBTA)))))

( (S
    (S (VP (VB Seek)))
    (CC and)
    (S (NP (PRP ye))
      (VP (MD shall)
        (VP (VB find))))
    (. .)))
"""

def build_trainer(wordvec_pretrain_file, *args, treebank=TREEBANK):
    # TODO: build a fake embedding some other way?
    train_trees = tree_reader.read_trees(treebank)
    dev_trees = train_trees[-1:]
    silver_trees = []

    args = ['--wordvec_pretrain_file', wordvec_pretrain_file] + list(args)
    args = constituency_parser.parse_args(args)

    foundation_cache = FoundationCache()
    # might be None, unless we're testing loading an existing model
    model_load_name = args['load_name']

    model, _, _, _ = parser_training.build_trainer(args, train_trees, dev_trees, silver_trees, foundation_cache, model_load_name)
    assert isinstance(model.model, lstm_model.LSTMModel)
    return model

class TestTrainer:
    @pytest.fixture(scope="class")
    def wordvec_pretrain_file(self):
        return f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

    @pytest.fixture(scope="class")
    def tiny_random_xlnet(self, tmp_path_factory):
        """
        Download the tiny-random-xlnet model and make a concrete copy of it

        The issue here is that the "random" nature of the original
        makes it difficult or impossible to test that the values in
        the transformer don't change during certain operations.
        Saving a concrete instantiation of those random numbers makes
        it so we can test there is no difference when training only a
        subset of the layers, for example
        """
        xlnet_name = 'hf-internal-testing/tiny-random-xlnet'
        xlnet_model, xlnet_tokenizer = load_bert(xlnet_name)
        path = str(tmp_path_factory.mktemp('tiny-random-xlnet'))
        xlnet_model.save_pretrained(path)
        xlnet_tokenizer.save_pretrained(path)
        return path

    @pytest.fixture(scope="class")
    def tiny_random_bart(self, tmp_path_factory):
        """
        Download the tiny-random-bart model and make a concrete copy of it

        Issue is the same as with tiny_random_xlnet
        """
        bart_name = 'hf-internal-testing/tiny-random-bart'
        bart_model, bart_tokenizer = load_bert(bart_name)
        path = str(tmp_path_factory.mktemp('tiny-random-bart'))
        bart_model.save_pretrained(path)
        bart_tokenizer.save_pretrained(path)
        return path

    def test_initial_model(self, wordvec_pretrain_file):
        """
        does nothing, just tests that the construction went okay
        """
        args = ['wordvec_pretrain_file', wordvec_pretrain_file]
        build_trainer(wordvec_pretrain_file)


    def test_save_load_model(self, wordvec_pretrain_file):
        """
        Just tests that saving and loading works without crashs.

        Currently no test of the values themselves
        (checks some fields to make sure they are regenerated correctly)
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            tr = build_trainer(wordvec_pretrain_file)
            transitions = tr.model.transitions

            # attempt saving
            filename = os.path.join(tmpdirname, "parser.pt")
            tr.save(filename)

            assert os.path.exists(filename)

            # load it back in
            tr2 = tr.load(filename)
            trans2 = tr2.model.transitions
            assert(transitions == trans2)
            assert all(isinstance(x, Transition) for x in trans2)

    def test_save_crash_keeps_old_file(self, wordvec_pretrain_file, monkeypatch):
        """
        A crash partway through a save leaves the previously saved file intact, and no .tmp file behind
        """
        from stanza.models.constituency import base_trainer
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            tr = build_trainer(wordvec_pretrain_file)
            filename = os.path.join(tmpdirname, "parser.pt")
            tr.save(filename)
            assert not os.path.exists(filename + ".tmp")
            with open(filename, "rb") as fin:
                saved = fin.read()

            def crashing_save(obj, f, **kwargs):
                f.write(b"half a model")
                raise RuntimeError("crash while saving")
            monkeypatch.setattr(base_trainer.torch, "save", crashing_save)
            with pytest.raises(RuntimeError, match="crash while saving"):
                tr.save(filename)
            monkeypatch.undo()

            with open(filename, "rb") as fin:
                assert fin.read() == saved
            assert not os.path.exists(filename + ".tmp")
            tr2 = tr.load(filename)
            assert tr2.model.transitions == tr.model.transitions

    def test_save_path(self, wordvec_pretrain_file):
        """
        The model can be saved to a pathlib.Path as well as a str
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            tr = build_trainer(wordvec_pretrain_file)
            filename = pathlib.Path(tmpdirname) / "parser.pt"
            tr.save(filename)
            assert filename.exists()
            assert not os.path.exists(os.fspath(filename) + ".tmp")
            tr2 = tr.load(filename)
            assert tr2.model.transitions == tr.model.transitions

    def test_save_decayed_lr(self, wordvec_pretrain_file):
        """
        A checkpoint with a decayed LR reloads with the same LR, and its scheduler keeps the original base LRs

        The optimizer is reloaded before the scheduler is built, so
        the scheduler has to get the base LRs from the checkpoint
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            tr = build_trainer(wordvec_pretrain_file)
            base_lrs = [group['lr'] for group in tr.optimizer.param_groups]
            tr.scheduler.step(1, 0.5)
            for _ in range(tr.scheduler.patience + 1):
                tr.scheduler.step(1, 0.1)
            decayed_lrs = [group['lr'] for group in tr.optimizer.param_groups]
            assert decayed_lrs[0] < base_lrs[0]

            filename = os.path.join(tmpdirname, "parser.pt")
            tr.save(filename, save_optimizer=True)
            tr2 = trainer.Trainer.load(filename, load_optimizer=True)
            assert [group['lr'] for group in tr2.optimizer.param_groups] == pytest.approx(decayed_lrs)
            assert tr2.scheduler.state_dict()['_base_lrs'] == pytest.approx(base_lrs)

    @pytest.mark.parametrize("multistage", [False, True])
    def test_scheduler_matches_bert_learning_rate(self, wordvec_pretrain_file, multistage, caplog):
        """
        The scheduler keeps the transformer LR at the base LR times the bert scale, as update_bert_learning_rate sets it

        This holds through each decay and at the min LR, so
        update_bert_learning_rate never has to change it
        """
        args = ['--bert_model', 'hf-internal-testing/tiny-bert', '--bert_finetune', '--stage1_bert_finetune', '--optim', 'adamw']
        if not multistage:
            args.append('--no_multistage')
        tr = build_trainer(wordvec_pretrain_file, *args)
        model_args = tr.model.args
        groups = {group['param_group_name']: group for group in tr.optimizer.param_groups}
        assert 'bert' in groups
        scale = model_args['stage1_bert_learning_rate'] if multistage else model_args['bert_learning_rate']

        tr.scheduler.step(1, 0.5)
        caplog.set_level(logging.INFO, logger='stanza.constituency.trainer')
        caplog.clear()
        # enough bad epochs to decay all the way to the min LR
        for _ in range((tr.scheduler.patience + 1) * 30):
            bert_lr = groups['bert']['lr']
            assert bert_lr == pytest.approx(groups['base']['lr'] * scale)
            update_bert_learning_rate(model_args, tr.optimizer, tr.epochs_trained)
            assert groups['bert']['lr'] == pytest.approx(bert_lr)
            tr.scheduler.step(1, 0.1)
        assert "finetuning rate" not in caplog.text
        min_lr = model_args['stage1_learning_rate_min_lr'] if multistage else model_args['learning_rate_min_lr']
        assert groups['base']['lr'] == pytest.approx(min_lr)
        assert groups['bert']['lr'] == pytest.approx(min_lr * scale)

    def test_lr_update_logged(self, wordvec_pretrain_file, caplog):
        """
        A decay is logged with its epoch and the change for each group
        """
        caplog.set_level(logging.INFO, logger='stanza.constituency.trainer')
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            # with no patience, a dev score which doesn't improve decays the LR
            self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=6,
                                extra_args=['--no_multistage', '--learning_rate_patience', '0', '--learning_rate_cooldown', '0'])
        assert re.search(r"Updating learning rate at epoch [0-9]+: base/lstm_bias [0-9.]+ -> [0-9.]+", caplog.text)

    def test_train_word_position_dropout(self, wordvec_pretrain_file):
        """
        Training runs with --word_position_dropout
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=2, extra_args=['--word_position_dropout', '0.2'])

    def test_train_contrastive(self, wordvec_pretrain_file, caplog):
        """
        Training runs with the contrastive loss, and the loss is logged
        """
        caplog.set_level(logging.INFO, logger='stanza.constituency.trainer')
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=2,
                                extra_args=['--contrastive_weight', '1.0', '--contrastive_min_count', '1', '--contrastive_margin', '-1.0'])
        assert re.search(r"Using [1-9][0-9]* of [0-9]+ binary node patterns for the contrastive loss", caplog.text)
        losses = [float(x) for x in re.findall(r"Contrastive loss for epoch: ([0-9.]+)", caplog.text)]
        assert len(losses) == 2
        # with a margin of -1, every flip has a loss
        assert all(x > 0 for x in losses)

    def test_relearn_structure(self, wordvec_pretrain_file):
        """
        Test that starting a trainer with --relearn_structure copies the old model
        """

        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            set_random_seed(1000)
            args = ['--pattn_num_layers', '0', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10']
            tr = build_trainer(wordvec_pretrain_file, *args)

            # attempt saving
            filename = os.path.join(tmpdirname, "parser.pt")
            tr.save(filename)

            set_random_seed(1001)
            args = ['--pattn_num_layers', '1', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10', '--relearn_structure', '--load_name', filename]
            tr2 = build_trainer(wordvec_pretrain_file, *args)

            assert torch.allclose(tr.model.delta_embedding.weight, tr2.model.delta_embedding.weight)
            assert torch.allclose(tr.model.output_layers[0].weight, tr2.model.output_layers[0].weight)
            # the norms will be the same, as the non-zero values are all the same
            assert torch.allclose(torch.linalg.norm(tr.model.word_lstm.weight_ih_l0), torch.linalg.norm(tr2.model.word_lstm.weight_ih_l0))

    def write_treebanks(self, tmpdirname):
        train_treebank_file = os.path.join(tmpdirname, "train.mrg")
        with open(train_treebank_file, 'w', encoding='utf-8') as fout:
            fout.write(TREEBANK)
            fout.write(TREEBANK)

        eval_treebank_file = os.path.join(tmpdirname, "eval.mrg")
        with open(eval_treebank_file, 'w', encoding='utf-8') as fout:
            fout.write(TREEBANK)

        return train_treebank_file, eval_treebank_file

    def training_args(self, wordvec_pretrain_file, tmpdirname, train_treebank_file, eval_treebank_file, *additional_args):
        # let's not make the model huge...
        args = ['--pattn_num_layers', '0', '--pattn_d_model', '128', '--lattn_d_proj', '0', '--use_lattn', '--hidden_size', '20', '--delta_embedding_dim', '10',
                '--wordvec_pretrain_file', wordvec_pretrain_file, '--data_dir', tmpdirname,
                '--save_dir', tmpdirname, '--save_name', 'test.pt', '--save_each_start', '0', '--save_each_name', os.path.join(tmpdirname, 'each_%02d.pt'),
                '--train_file', train_treebank_file, '--eval_file', eval_treebank_file,
                '--epoch_size', '6', '--train_batch_size', '3',
                '--shorthand', 'en_test']
        args = args + list(additional_args)
        args = constituency_parser.parse_args(args)
        # just in case we change the defaults in the future
        args['wandb'] = None
        return args

    def run_train_test(self, wordvec_pretrain_file, tmpdirname, num_epochs=5, extra_args=None, use_silver=False, exists_ok=False, foundation_cache=None):
        """
        Runs a test of the trainer for a few iterations.

        Checks some basic properties of the saved model, but doesn't
        check for the accuracy of the results
        """
        if extra_args is None:
            extra_args = []
        extra_args += ['--epochs', '%d' % num_epochs]

        train_treebank_file, eval_treebank_file = self.write_treebanks(tmpdirname)
        if use_silver:
            extra_args += ['--silver_file', str(eval_treebank_file)]
        args = self.training_args(wordvec_pretrain_file, tmpdirname, train_treebank_file, eval_treebank_file, *extra_args)

        each_name = args['save_each_name']
        if not exists_ok:
            assert not os.path.exists(args['save_name'])
        retag_pipeline = Pipeline(lang="en", processors="tokenize, pos", tokenize_pretokenized=True, dir=TEST_MODELS_DIR, foundation_cache=foundation_cache, download_method=None)
        trained_model = parser_training.train(args, None, [retag_pipeline])
        # check that hooks are in the model if expected
        for p in trained_model.model.parameters():
            if p.requires_grad:
                if args['grad_clipping'] is not None:
                    assert len(p._backward_hooks) == 1
                else:
                    assert p._backward_hooks is None

        # check that the model can be loaded back
        assert os.path.exists(args['save_name'])
        peft_name = trained_model.model.peft_name
        tr = trainer.Trainer.load(args['save_name'], load_optimizer=True, foundation_cache=retag_pipeline.foundation_cache, peft_name=trained_model.model.peft_name)
        assert tr.optimizer is not None
        assert tr.scheduler is not None
        assert tr.epochs_trained >= 1
        for p in tr.model.parameters():
            if p.requires_grad:
                assert p._backward_hooks is None

        tr = trainer.Trainer.load(args['checkpoint_save_name'], load_optimizer=True, foundation_cache=retag_pipeline.foundation_cache, peft_name=trained_model.model.peft_name)
        assert tr.optimizer is not None
        assert tr.scheduler is not None
        assert tr.epochs_trained == num_epochs

        for i in range(1, num_epochs+1):
            model_name = each_name % i
            assert os.path.exists(model_name)
            tr = trainer.Trainer.load(model_name, load_optimizer=True, foundation_cache=retag_pipeline.foundation_cache, peft_name=trained_model.model.peft_name)
            assert tr.epochs_trained == i
            assert tr.batches_trained == (4 * i if use_silver else 2 * i)

        return args, trained_model

    def test_train(self, wordvec_pretrain_file):
        """
        Test the whole thing for a few iterations on the fake data
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            self.run_train_test(wordvec_pretrain_file, tmpdirname)

    def test_maxout_output(self, wordvec_pretrain_file):
        """
        Test the whole thing for a few iterations on the fake data
        ... but this time, use a maxout_2 output layer
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--maxout_k', '2', '--save_name', '{shorthand}_{output}_constituency.pt']
            self.run_train_test(wordvec_pretrain_file, tmpdirname, extra_args=args)

    def test_large_margin_loss(self, wordvec_pretrain_file):
        """
        Test the whole thing for a few iterations on the fake data
        ... but this time, use the large margin loss
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--loss', 'large_margin', '--save_name', '{shorthand}_{loss}_constituency.pt']
            self.run_train_test(wordvec_pretrain_file, tmpdirname, extra_args=args)

    def test_lstm_bias(self, wordvec_pretrain_file):
        """
        Test the whole thing for a few iterations on the fake data
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--lstm_forget_init', '1.0',
                    '--lstm_bias_weight_decay', '0.0',
                    '--save_name', '{shorthand}_{forget}_constituency.pt']
            _, model = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=6, extra_args=args)

    def test_early_dropout(self, wordvec_pretrain_file):
        """
        Test the whole thing for a few iterations on the fake data
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--early_dropout', '3']
            _, model = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=6, extra_args=args)
            model = model.model
            dropouts = [(name, module) for name, module in model.named_children() if isinstance(module, nn.Dropout)]
            assert len(dropouts) > 0, "Didn't find any dropouts in the model!"
            for name, module in dropouts:
                assert module.p == 0.0, "Dropout module %s was not set to 0 with early_dropout"

        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            # test that when turned off, early_dropout doesn't happen
            args = ['--early_dropout', '-1']
            _, model = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=6, extra_args=args)
            model = model.model
            dropouts = [(name, module) for name, module in model.named_children() if isinstance(module, nn.Dropout)]
            assert len(dropouts) > 0, "Didn't find any dropouts in the model!"
            if all(module.p == 0.0 for _, module in dropouts):
                raise AssertionError("All dropouts were 0 after training even though early_dropout was set to -1")

    def test_train_silver(self, wordvec_pretrain_file):
        """
        Test the whole thing for a few iterations on the fake data

        This tests that it works if you give it a silver file
        The check for the use of the silver data is that the
        number of batches trained should go up
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            self.run_train_test(wordvec_pretrain_file, tmpdirname, use_silver=True)

    def test_train_checkpoint(self, wordvec_pretrain_file):
        """
        Test the whole thing for a few iterations, then restart

        This tests that the 5th iteration save file is not rewritten
        and that the iterations continue to 10

        TODO: could make it more robust by verifying that only 5 more
        epochs are trained.  Perhaps a "most recent epochs" could be
        saved in the trainer
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args, _ = self.run_train_test(wordvec_pretrain_file, tmpdirname, use_silver=False)
            save_5 = args['save_each_name'] % 5
            save_10 = args['save_each_name'] % 10
            assert os.path.exists(save_5)
            assert not os.path.exists(save_10)

            save_5_stat = pathlib.Path(save_5).stat()

            self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=10, use_silver=False, exists_ok=True)
            assert os.path.exists(save_5)
            assert os.path.exists(save_10)

            assert pathlib.Path(save_5).stat().st_mtime == save_5_stat.st_mtime

    def run_multistage_tests(self, wordvec_pretrain_file, tmpdirname, use_lattn, extra_args=None):
            train_treebank_file, eval_treebank_file = self.write_treebanks(tmpdirname)
            args = ['--multistage', '--pattn_num_layers', '1']
            if use_lattn:
                args += ['--lattn_d_proj', '16']
            if extra_args:
                args += extra_args
            args, _ = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=8, extra_args=args)
            each_name = os.path.join(args['save_dir'], 'each_%02d.pt')

            word_input_sizes = defaultdict(list)
            for i in range(1, 9):
                model_name = each_name % i
                assert os.path.exists(model_name)
                tr = trainer.Trainer.load(model_name, load_optimizer=True)
                assert tr.epochs_trained == i
                word_input_sizes[tr.model.word_input_size].append(i)
            if use_lattn:
                # there should be three stages: no attn, pattn, pattn+lattn
                assert len(word_input_sizes) == 3
                word_input_keys = sorted(word_input_sizes.keys())
                assert word_input_sizes[word_input_keys[0]] == [1, 2, 3]
                assert word_input_sizes[word_input_keys[1]] == [4, 5]
                assert word_input_sizes[word_input_keys[2]] == [6, 7, 8]
            else:
                # with no lattn, there are two stages: no attn, pattn
                assert len(word_input_sizes) == 2
                word_input_keys = sorted(word_input_sizes.keys())
                assert word_input_sizes[word_input_keys[0]] == [1, 2, 3]
                assert word_input_sizes[word_input_keys[1]] == [4, 5, 6, 7, 8]

    def test_multistage_lattn(self, wordvec_pretrain_file):
        """
        Test a multistage training for a few iterations on the fake data

        This should start with no pattn or lattn, have pattn in the middle, then lattn at the end
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            self.run_multistage_tests(wordvec_pretrain_file, tmpdirname, use_lattn=True)

    @pytest.mark.parametrize("extra_args", [[], ['--lattn_d_positional', '16']])
    def test_multistage_lattn_no_pattn(self, wordvec_pretrain_file, extra_args):
        """
        Without pattn, the lattn reads the base word inputs and joins for the second half of training
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--multistage', '--pattn_num_layers', '0', '--lattn_d_proj', '16'] + extra_args
            args, _ = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=8, extra_args=args)
            each_name = os.path.join(args['save_dir'], 'each_%02d.pt')

            word_input_sizes = defaultdict(list)
            for i in range(1, 9):
                tr = trainer.Trainer.load(each_name % i, load_optimizer=True)
                assert tr.model.partitioned_transformer_module is None
                assert (tr.model.label_attention_module is not None) == (i > 3)
                word_input_sizes[tr.model.word_input_size].append(i)
            word_input_keys = sorted(word_input_sizes.keys())
            assert len(word_input_keys) == 2
            assert word_input_sizes[word_input_keys[0]] == [1, 2, 3]
            assert word_input_sizes[word_input_keys[1]] == [4, 5, 6, 7, 8]

    def test_multistage_no_lattn(self, wordvec_pretrain_file):
        """
        Test a multistage training for a few iterations on the fake data

        This should start with no pattn or lattn, have pattn in the middle, then lattn at the end
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            self.run_multistage_tests(wordvec_pretrain_file, tmpdirname, use_lattn=False)

    def test_multistage_optimizer(self, wordvec_pretrain_file):
        """
        Test that the correct optimizers are built for a multistage training process
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            extra_args = ['--optim', 'adamw']
            self.run_multistage_tests(wordvec_pretrain_file, tmpdirname, use_lattn=False, extra_args=extra_args)

            # check that the optimizers which get rebuilt when loading
            # the models are adadelta for the first half of the
            # multistage, then adamw
            each_name = os.path.join(tmpdirname, 'each_%02d.pt')
            for i in range(1, 3):
                model_name = each_name % i
                tr = trainer.Trainer.load(model_name, load_optimizer=True)
                assert tr.epochs_trained == i
                assert isinstance(tr.optimizer, optim.Adadelta)
                # double check that this is actually a valid test
                assert not isinstance(tr.optimizer, optim.AdamW)

            for i in range(4, 8):
                model_name = each_name % i
                tr = trainer.Trainer.load(model_name, load_optimizer=True)
                assert tr.epochs_trained == i
                assert isinstance(tr.optimizer, optim.AdamW)


    def test_grad_clip_hooks(self, wordvec_pretrain_file):
        """
        Verify that grad clipping is not saved with the model, but is attached at training time
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--grad_clipping', '25']
            self.run_train_test(wordvec_pretrain_file, tmpdirname, extra_args=args)

    def test_analyze_trees(self, wordvec_pretrain_file):
        test_str = "(ROOT (S (NP (PRP I)) (VP (VBP wan) (S (VP (TO na) (VP (VB lick) (NP (NP (NNP Sh'reyan) (POS 's)) (NNS antennae))))))))  (ROOT (S (NP (DT This) (NN interface)) (VP (VBZ sucks))))"

        test_tree = tree_reader.read_trees(test_str)
        assert len(test_tree) == 2

        args = ['--pattn_num_layers', '0', '--lattn_d_proj', '0', '--hidden_size', '20', '--delta_embedding_dim', '10']
        tr = build_trainer(wordvec_pretrain_file, *args)

        results = tr.model.analyze_trees(test_tree)
        assert len(results) == 2
        assert len(results[0].predictions) == 1
        assert results[0].predictions[0].tree == test_tree[0]
        assert results[0].state is not None
        assert isinstance(results[0].state.score, torch.Tensor)
        assert results[0].state.score.shape == torch.Size([])
        assert len(results[0].constituents) == 9
        assert results[0].constituents[-1].value == test_tree[0]
        # the way the results are built, the next-to-last entry
        # should be the thing just below the root
        assert results[0].constituents[-2].value == test_tree[0].children[0]

        assert len(results[1].predictions) == 1
        assert results[1].predictions[0].tree == test_tree[1]
        assert results[1].state is not None
        assert isinstance(results[1].state.score, torch.Tensor)
        assert results[1].state.score.shape == torch.Size([])
        assert len(results[1].constituents) == 4
        assert results[1].constituents[-1].value == test_tree[1]
        assert results[1].constituents[-2].value == test_tree[1].children[0]

    def bert_weights_allclose(self, bert_model, parser_model):
        """
        Return True if all bert weights are close, False otherwise
        """
        for name, parameter in bert_model.named_parameters():
            other_name = "bert_model." + name
            other_parameter = parser_model.model.get_parameter(other_name)
            if not torch.allclose(parameter.cpu(), other_parameter.cpu()):
                return False
        return True

    def frozen_transformer_test(self, wordvec_pretrain_file, transformer_name):
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            foundation_cache = FoundationCache()
            args = ['--bert_model', transformer_name]
            args, trained_model = self.run_train_test(wordvec_pretrain_file, tmpdirname, extra_args=args, foundation_cache=foundation_cache)
            bert_model, bert_tokenizer = foundation_cache.load_bert(transformer_name)
            assert self.bert_weights_allclose(bert_model, trained_model)

            checkpoint = torch.load(args['save_name'], lambda storage, loc: storage, weights_only=True)
            params = checkpoint['params']
            # check that the bert model wasn't saved in the model
            assert all(not x.startswith("bert_model.") for x in params['model'].keys())
            # make sure we're looking at the right thing
            assert any(x.startswith("output_layers.") for x in params['model'].keys())

            # check that the cached model is used as expected when loading a bert model
            trained_model = trainer.Trainer.load(args['save_name'], foundation_cache=foundation_cache)
            assert trained_model.model.bert_model is bert_model

    def test_bert_frozen(self, wordvec_pretrain_file):
        """
        Check that the parameters of the bert model don't change when training a basic model
        """
        self.frozen_transformer_test(wordvec_pretrain_file, 'hf-internal-testing/tiny-bert')

    def test_xlnet_frozen(self, wordvec_pretrain_file, tiny_random_xlnet):
        """
        Check that the parameters of an xlnet model don't change when training a basic model
        """
        self.frozen_transformer_test(wordvec_pretrain_file, tiny_random_xlnet)

    def test_bart_frozen(self, wordvec_pretrain_file, tiny_random_bart):
        """
        Check that the parameters of an xlnet model don't change when training a basic model
        """
        self.frozen_transformer_test(wordvec_pretrain_file, tiny_random_bart)

    def test_bert_finetune_one_epoch(self, wordvec_pretrain_file):
        """
        Check that the parameters the bert model DO change over a single training step
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            transformer_name = 'hf-internal-testing/tiny-bert'
            args = ['--bert_model', transformer_name, '--bert_finetune', '--optim', 'adadelta']
            args, trained_model = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=1, extra_args=args)

            # check that the weights are different
            foundation_cache = FoundationCache()
            bert_model, bert_tokenizer = foundation_cache.load_bert(transformer_name)
            assert not self.bert_weights_allclose(bert_model, trained_model)

            # double check that a new bert is created instead of using the FoundationCache when the bert has been trained
            model_name = args['save_name']
            assert os.path.exists(model_name)
            no_finetune_args = self.training_args(wordvec_pretrain_file, tmpdirname, None, None, "--no_bert_finetune", "--no_stage1_bert_finetune", '--bert_model', transformer_name)
            tr = trainer.Trainer.load(model_name, args=no_finetune_args, foundation_cache=foundation_cache)
            assert tr.model.bert_model is not bert_model
            assert not self.bert_weights_allclose(bert_model, tr)
            assert self.bert_weights_allclose(trained_model.model.bert_model, tr)

            new_save_name = os.path.join(tmpdirname, "test_resave_bert.pt")
            assert not os.path.exists(new_save_name)
            tr.save(new_save_name, save_optimizer=False)
            tr2 = trainer.Trainer.load(new_save_name, args=no_finetune_args, foundation_cache=foundation_cache)
            # check that the resaved model included its finetuned bert weights
            assert tr2.model.bert_model is not bert_model
            # the finetuned bert weights should also be scheduled for saving the next time as well
            assert not tr2.model.is_unsaved_module("bert_model")

    def finetune_transformer_test(self, wordvec_pretrain_file, transformer_name):
        """
        Check that the parameters of the transformer DO change when using bert_finetune
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--bert_model', transformer_name, '--bert_finetune', '--optim', 'adamw']
            args, trained_model = self.run_train_test(wordvec_pretrain_file, tmpdirname, extra_args=args)

            # check that the weights are different
            foundation_cache = FoundationCache()
            bert_model, bert_tokenizer = foundation_cache.load_bert(transformer_name)
            assert not self.bert_weights_allclose(bert_model, trained_model)

            # double check that a new bert is created instead of using the FoundationCache when the bert has been trained
            no_finetune_args = self.training_args(wordvec_pretrain_file, tmpdirname, None, None, "--no_bert_finetune", "--no_stage1_bert_finetune", '--bert_model', transformer_name)
            trained_model = trainer.Trainer.load(args['save_name'], args=no_finetune_args, foundation_cache=foundation_cache)
            assert not trained_model.model.args['bert_finetune']
            assert not trained_model.model.args['stage1_bert_finetune']
            assert trained_model.model.bert_model is not bert_model

    def test_bert_finetune(self, wordvec_pretrain_file):
        """
        Check that the parameters of a bert model DO change when using bert_finetune
        """
        self.finetune_transformer_test(wordvec_pretrain_file, 'hf-internal-testing/tiny-bert')

    def test_xlnet_finetune(self, wordvec_pretrain_file, tiny_random_xlnet):
        """
        Check that the parameters of an xlnet model DO change when using bert_finetune
        """
        self.finetune_transformer_test(wordvec_pretrain_file, tiny_random_xlnet)

    def test_stage1_bert_finetune(self, wordvec_pretrain_file):
        """
        Check that the parameters the bert model DO change when using stage1_bert_finetune, but only for the first couple steps
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            bert_model_name = 'hf-internal-testing/tiny-bert'
            args = ['--bert_model', bert_model_name, '--stage1_bert_finetune', '--optim', 'adamw']
            # need to use num_epochs==6 so that epochs 1 and 2 are saved to be different
            # a test of 5 or less means that sometimes it will reload the params
            # at step 2 to get ready for the following iterations with adamw
            args, trained_model = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=6, extra_args=args)

            # check that the weights are different
            foundation_cache = FoundationCache()
            bert_model, bert_tokenizer = foundation_cache.load_bert(bert_model_name)
            assert not self.bert_weights_allclose(bert_model, trained_model)

            # double check that a new bert is created instead of using the FoundationCache when the bert has been trained
            no_finetune_args = self.training_args(wordvec_pretrain_file, tmpdirname, None, None, "--no_bert_finetune", "--no_stage1_bert_finetune", '--bert_model', bert_model_name, '--optim', 'adamw')
            num_epochs = trained_model.model.args['epochs']
            each_name = os.path.join(tmpdirname, 'each_%02d.pt')
            for i in range(1, num_epochs+1):
                model_name = each_name % i
                assert os.path.exists(model_name)
                tr = trainer.Trainer.load(model_name, args=no_finetune_args, foundation_cache=foundation_cache)
                assert tr.model.bert_model is not bert_model
                assert not self.bert_weights_allclose(bert_model, tr)
                if i >= num_epochs // 2:
                    assert self.bert_weights_allclose(trained_model.model.bert_model, tr)

            # verify that models 1 and 2 are saved to be different
            model_name_1 = each_name % 1
            model_name_2 = each_name % 2
            tr_1 = trainer.Trainer.load(model_name_1, args=no_finetune_args, foundation_cache=foundation_cache)
            tr_2 = trainer.Trainer.load(model_name_2, args=no_finetune_args, foundation_cache=foundation_cache)
            assert not self.bert_weights_allclose(tr_1.model.bert_model, tr_2)


    def one_layer_finetune_transformer_test(self, wordvec_pretrain_file, transformer_name):
        """
        Check that the parameters the bert model DO change when using bert_finetune
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--bert_model', transformer_name, '--bert_finetune', '--bert_finetune_layers', '1', '--optim', 'adamw', '--bert_finetune_layers', '1']
            args, trained_model = self.run_train_test(wordvec_pretrain_file, tmpdirname, extra_args=args)

            # check that the weights of the last layer are different,
            # but the weights of the earlier layers and
            # non-transformer-layers are the same
            foundation_cache = FoundationCache()
            bert_model, bert_tokenizer = foundation_cache.load_bert(transformer_name)
            assert bert_model.config.num_hidden_layers > 1
            layer_name = "layer.%d." % (bert_model.config.num_hidden_layers - 1)
            for name, parameter in bert_model.named_parameters():
                other_name = "bert_model." + name
                other_parameter = trained_model.model.get_parameter(other_name)
                if layer_name in name:
                    if 'rel_attn.seg_embed' in name or 'rel_attn.r_s_bias' in name:
                        # not sure why this happens for xlnet, just roll with it
                        continue
                    assert not torch.allclose(parameter.cpu(), other_parameter.cpu())
                else:
                    assert torch.allclose(parameter.cpu(), other_parameter.cpu())

    def test_bert_finetune_one_layer(self, wordvec_pretrain_file):
        self.one_layer_finetune_transformer_test(wordvec_pretrain_file, 'hf-internal-testing/tiny-bert')

    def test_xlnet_finetune_one_layer(self, wordvec_pretrain_file, tiny_random_xlnet):
        self.one_layer_finetune_transformer_test(wordvec_pretrain_file, tiny_random_xlnet)

    def test_peft_finetune(self, tmp_path, wordvec_pretrain_file):
        transformer_name = 'hf-internal-testing/tiny-bert'
        args = ['--bert_model', transformer_name, '--bert_finetune', '--optim', 'adamw', '--use_peft']
        args, trained_model = self.run_train_test(wordvec_pretrain_file, str(tmp_path), extra_args=args)

    def test_watch_regex(self, wordvec_pretrain_file):
        """
        Test that --watch_regex runs during training
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            args = ['--watch_regex', 'output_layers']
            self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=2, extra_args=args)

    def test_run_dev_set_empty(self, wordvec_pretrain_file):
        """
        An empty dev set should still return three values
        """
        tr = build_trainer(wordvec_pretrain_file)
        args = {'eval_file': 'empty', 'eval_batch_size': 10, 'num_generate': 0, 'mode': 'train'}
        f1, kbest_f1, tree_f1 = parser_training.run_dev_set(tr.model, [], [], args)
        assert f1 == 0.0

    def test_peft_no_multistage(self, wordvec_pretrain_file):
        """
        Building a peft model without --multistage should finetune the transformer from the start
        """
        tr = build_trainer(wordvec_pretrain_file, '--bert_model', 'hf-internal-testing/tiny-bert', '--use_peft', '--no_multistage')
        assert tr.model.args['bert_finetune']
        assert any(group['param_group_name'] == 'bert' for group in tr.optimizer.param_groups)

    def test_peft_stage2_detached(self, wordvec_pretrain_file):
        """
        After --stage1_bert_finetune, the second stage should not backprop through the transformer

        The bert_layer_mix should still get a gradient in the second stage, though
        """
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            num_epochs = 4
            args = ['--bert_model', 'hf-internal-testing/tiny-bert', '--stage1_bert_finetune', '--optim', 'adamw', '--use_peft']
            args, trained_model = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=num_epochs, extra_args=args)
            model = trained_model.model
            assert not model.bert_finetuning
            lora_params = [p for n, p in model.bert_model.named_parameters() if 'lora' in n]
            assert len(lora_params) > 0
            assert all(p.grad is None for p in lora_params)

            # check the gradients directly with one more forward & backward pass,
            # rather than checking whether training moved the weights.
            # whether the layer mix moves in a given epoch of training such a
            # tiny model depends on the random state left by earlier tests
            assert model.bert_layer_mix is not None
            model.train()
            model.zero_grad(set_to_none=True)
            states = model.initial_state_from_gold_trees(tree_reader.read_trees(TREEBANK))
            model.forward(states).sum().backward()
            assert model.bert_layer_mix.weight.grad is not None
            assert all(p.grad is None for p in lora_params)

    def test_peft_twostage_finetune(self, wordvec_pretrain_file):
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as tmpdirname:
            num_epochs = 6
            transformer_name = 'hf-internal-testing/tiny-bert'
            args = ['--bert_model', transformer_name, '--stage1_bert_finetune', '--optim', 'adamw', '--use_peft']
            args, trained_model = self.run_train_test(wordvec_pretrain_file, tmpdirname, num_epochs=num_epochs, extra_args=args)
            for epoch in range(num_epochs):
                filename_prev = args['save_each_name'] % epoch
                filename_next = args['save_each_name'] % (epoch+1)
                trainer_prev = trainer.Trainer.load(filename_prev, args=args, load_optimizer=False)
                trainer_next = trainer.Trainer.load(filename_next, args=args, load_optimizer=False)

                lora_names = [name for name, _ in trainer_prev.model.bert_model.named_parameters() if name.find("lora") >= 0]
                if epoch < 2:
                    assert not any(torch.allclose(trainer_prev.model.bert_model.get_parameter(name).cpu(),
                                                  trainer_next.model.bert_model.get_parameter(name).cpu())
                                   for name in lora_names)
                elif epoch > 2:
                    assert all(torch.allclose(trainer_prev.model.bert_model.get_parameter(name).cpu(),
                                              trainer_next.model.bert_model.get_parameter(name).cpu())
                               for name in lora_names)

def test_update_bert_learning_rate():
    """
    The last epoch before the multistage switch still uses the stage 1 transformer learning rate
    """
    base = nn.Parameter(torch.zeros(2))
    bert = nn.Parameter(torch.zeros(2))
    optimizer = optim.Adadelta([{'param_group_name': 'base', 'params': [base]},
                                {'param_group_name': 'bert', 'params': [bert], 'lr': 0.5}], lr=1.0)
    args = {'bert_finetune_begin_epoch': None, 'bert_finetune_end_epoch': None, 'multistage': True, 'epochs': 4,
            'stage1_bert_learning_rate': 0.5, 'bert_learning_rate': 0.01}
    for epoch in (1, 2):
        assert parser_training.update_bert_learning_rate(args, optimizer, epoch)
        assert optimizer.param_groups[1]['lr'] == 0.5
    assert parser_training.update_bert_learning_rate(args, optimizer, 3)
    assert optimizer.param_groups[1]['lr'] == 0.01

    # when the transformer isn't being trained, the return value says so
    args['bert_finetune_end_epoch'] = 4
    assert not parser_training.update_bert_learning_rate(args, optimizer, 4)
    assert optimizer.param_groups[1]['lr'] == 0.0

def test_describe_lr_changes():
    groups = [{'param_group_name': 'base', 'lr': 0.6},
              {'param_group_name': 'lstm_bias', 'lr': 1.0},
              {'param_group_name': 'bert', 'lr': 0.0054}]
    assert describe_lr_changes([1.0, 1.0, 0.009], groups) == ["base 1.000000 -> 0.600000", "bert 0.009000 -> 0.005400"]
    # groups with the same change are described together
    groups[1]['lr'] = 0.6
    assert describe_lr_changes([1.0, 1.0, 0.009], groups) == ["base/lstm_bias 1.000000 -> 0.600000", "bert 0.009000 -> 0.005400"]
    groups[1]['lr'] = 1.0
    # a change of only rounding is not described
    assert describe_lr_changes([0.6 + 1e-17, 1.0, 0.0054], groups) == []
    # a group which was turned off is not described
    assert describe_lr_changes([0.6, 1.0, 0.0], groups) == []

@pytest.fixture(scope="module")
def wordvec_pretrain_file():
    return f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

def test_words_before_path():
    tree = tree_reader.read_trees("(ROOT (S (NP (PRP I)) (VP (ADVP (RB really)) (VBP hate) (NP (DT the) (NNP @MBTA)))))")[0]
    assert parser_training.words_before_path(tree, ()) == 0
    assert parser_training.words_before_path(tree, (0,)) == 0
    assert parser_training.words_before_path(tree, (0, 1)) == 1
    assert parser_training.words_before_path(tree, (0, 1, 2)) == 3
    assert parser_training.words_before_path(tree, (0, 1, 2, 1)) == 4

def test_build_contrastive_edits(wordvec_pretrain_file):
    tr = build_trainer(wordvec_pretrain_file, '--contrastive_weight', '1.0', '--contrastive_min_count', '2')
    trees = tree_reader.read_trees(TREEBANK)
    counts = Counter()
    for tree in trees:
        tree.count_binary_nodes(counts)

    args = {'contrastive_weight': 1.0, 'contrastive_min_count': 2}
    edits = parser_training.build_contrastive_edits(tr.model, trees, args)
    assert edits.removals == {edit for edit, count in counts.items() if count >= 2 and edit[0] != 'ROOT'}
    assert 0 < len(edits.removals) < len(counts)

    # the root is never flipped
    args['contrastive_min_count'] = 1
    edits = parser_training.build_contrastive_edits(tr.model, trees, args)
    assert counts[('ROOT', 'S', 'NP', 'VP')] == 1
    assert ('ROOT', 'S', 'NP', 'VP') not in edits.removals
    assert edits.removals == {edit for edit in counts if edit[0] != 'ROOT'}

    args['contrastive_weight'] = 0.0
    assert parser_training.build_contrastive_edits(tr.model, trees, args) is None

    args['contrastive_weight'] = 1.0
    args['contrastive_min_count'] = 100
    assert parser_training.build_contrastive_edits(tr.model, trees, args) is None

def test_contrastive_loss(wordvec_pretrain_file):
    """
    The contrastive loss is a hinge on the cosine of gold and corrupted constituents
    """
    tr = build_trainer(wordvec_pretrain_file, '--contrastive_weight', '2.0', '--contrastive_min_count', '1')
    model = tr.model
    trees = tree_reader.read_trees(TREEBANK)
    sequences = [transition_sequence.build_sequence(tree, model.transition_scheme) for tree in trees]
    training_batch = parser_training.compose_train_data(trees, sequences)
    args = {'contrastive_weight': 2.0, 'contrastive_min_count': 1, 'contrastive_margin': -1.0}
    edits = parser_training.build_contrastive_edits(model, trees, args)

    model.eval()
    states = model.initial_state_from_preterminals([x.preterminals for x in training_batch], [x.tree for x in training_batch], [x.gold_sequence for x in training_batch])
    word_queues = [state.word_queue for state in states]
    flippable = sum(1 for tree in trees if len(tree.missing_node_flips(edits)) > 0)
    assert flippable > 0

    random.seed(1234)
    loss = parser_training.contrastive_loss(model, training_batch, word_queues, edits, args)
    assert loss.requires_grad
    # recompute the cosines for the same flips with the same random seed
    random.seed(1234)
    similarities = []
    for tree, word_queue in zip(trees, word_queues):
        flips = tree.missing_node_flips(edits)
        if len(flips) == 0:
            continue
        flip = random.choice(flips)
        corrupted = tree.apply_missing_node_flip(flip)
        offset = parser_training.words_before_path(tree, flip.path)
        gold, bad = model.compose_subtrees([word_queue, word_queue], [tree.follow_path(flip.path), corrupted.follow_path(flip.path)], [offset, offset])
        assert gold.value == tree.follow_path(flip.path)
        assert bad.value == corrupted.follow_path(flip.path)
        similarities.append(torch.nn.functional.cosine_similarity(gold.tree_hx.reshape(-1), bad.tree_hx.reshape(-1), dim=0))
    assert len(similarities) == flippable
    expected = 2.0 * sum(x + 1.0 for x in similarities)
    assert torch.allclose(loss, expected, atol=1e-5)

    # a margin above any possible cosine has no loss
    args['contrastive_margin'] = 1.1
    loss = parser_training.contrastive_loss(model, training_batch, word_queues, edits, args)
    assert loss.item() == 0.0

    # no flips at all
    assert parser_training.contrastive_loss(model, training_batch, word_queues, Tree.prepare_flip_edits([]), args) is None

def test_train_one_batch_contrastive(wordvec_pretrain_file):
    """
    The contrastive loss is added to the transition loss of a batch and reported separately
    """
    tr = build_trainer(wordvec_pretrain_file, '--contrastive_weight', '1.0', '--contrastive_min_count', '1', '--contrastive_margin', '-1.0')
    model = tr.model
    args = model.args
    trees = tree_reader.read_trees(TREEBANK)
    sequences = [transition_sequence.build_sequence(tree, model.transition_scheme) for tree in trees]
    training_batch = parser_training.compose_train_data(trees, sequences)
    transition_tensors = {x: torch.tensor(y, device=tr.device).unsqueeze(0) for (y, x) in enumerate(tr.transitions)}
    loss_function = nn.CrossEntropyLoss(reduction='sum')
    edits = parser_training.build_contrastive_edits(model, trees, args)

    model.train()
    set_random_seed(1000)
    without_stats = parser_training.train_model_one_batch(1, 0, model, training_batch, transition_tensors, lambda x: x, loss_function, None, args)
    assert without_stats.contrastive_loss == 0.0
    tr.optimizer.zero_grad()

    set_random_seed(1000)
    stats = parser_training.train_model_one_batch(1, 0, model, training_batch, transition_tensors, lambda x: x, loss_function, None, args, edits)
    assert stats.contrastive_loss > 0.0
    # same seed, so the transition loss is the same and the difference is the contrastive loss
    assert stats.epoch_loss == pytest.approx(without_stats.epoch_loss + stats.contrastive_loss, rel=1e-4)

def test_build_contrastive_relabels(wordvec_pretrain_file):
    trees = tree_reader.read_trees(TREEBANK)
    tr = build_trainer(wordvec_pretrain_file, '--max_label_composition', 'film')
    args = {'contrastive_relabel_weight': 1.0, 'contrastive_min_count': 1}
    relabels = parser_training.build_contrastive_relabels(tr.model, trees, args)

    counts = Counter()
    for tree in trees:
        tree.count_first_child_labels(counts)
    labels_after = defaultdict(set)
    for (label, first_child) in counts:
        labels_after[first_child].add(label)
    for (label, first_child), others in relabels.items():
        assert label not in others
        assert set(others) == labels_after[first_child] - {label}
    assert len(relabels) > 0
    # the root label is never relabeled or used as a new label
    assert all(label != 'ROOT' and 'ROOT' not in others for (label, _), others in relabels.items())

    # turned off
    assert parser_training.build_contrastive_relabels(tr.model, trees, {'contrastive_relabel_weight': 0.0, 'contrastive_min_count': 1}) is None

def test_build_contrastive_relabels_needs_label(wordvec_pretrain_file):
    """
    Plain MAX composes relabeled constituents to the same vector, so the relabel loss would do nothing
    """
    trees = tree_reader.read_trees(TREEBANK)
    args = {'contrastive_relabel_weight': 1.0, 'contrastive_min_count': 1}
    tr = build_trainer(wordvec_pretrain_file, '--constituency_composition', 'MAX')
    with pytest.raises(ValueError):
        parser_training.build_contrastive_relabels(tr.model, trees, args)

    # compositions which use the label are fine
    tr = build_trainer(wordvec_pretrain_file, '--constituency_composition', 'BILSTM')
    assert parser_training.build_contrastive_relabels(tr.model, trees, args) is not None

    # the compound schemes build unary chains in one step, so they are not supported
    tr = build_trainer(wordvec_pretrain_file, '--max_label_composition', 'film', '--transition_scheme', 'IN_ORDER_COMPOUND')
    with pytest.raises(ValueError):
        parser_training.build_contrastive_relabels(tr.model, trees, args)

def test_relabel_contrastive_loss(wordvec_pretrain_file):
    """
    The relabel loss is the same hinge, on the gold and relabeled versions of one node
    """
    tr = build_trainer(wordvec_pretrain_file, '--max_label_composition', 'film')
    model = tr.model
    # the label vectors start at 0, so the two versions would be the same
    with torch.no_grad():
        nn.init.normal_(model.max_label_shift.weight)
        nn.init.normal_(model.max_label_scale.weight)
    trees = tree_reader.read_trees(TREEBANK)
    sequences = [transition_sequence.build_sequence(tree, model.transition_scheme) for tree in trees]
    training_batch = parser_training.compose_train_data(trees, sequences)
    args = {'contrastive_relabel_weight': 2.0, 'contrastive_min_count': 1, 'contrastive_margin': -1.0}
    relabels = parser_training.build_contrastive_relabels(model, trees, args)

    model.eval()
    states = model.initial_state_from_preterminals([x.preterminals for x in training_batch], [x.tree for x in training_batch], [x.gold_sequence for x in training_batch])
    word_queues = [state.word_queue for state in states]

    random.seed(1234)
    loss = parser_training.relabel_contrastive_loss(model, training_batch, word_queues, relabels, args)
    assert loss.requires_grad

    random.seed(1234)
    similarities = []
    for tree, word_queue in zip(trees, word_queues):
        flips = tree.relabel_flips(relabels)
        if len(flips) == 0:
            continue
        flip = random.choice(flips)
        relabeled = tree.apply_relabel_flip(flip)
        offset = parser_training.words_before_path(tree, flip.path)
        gold, bad = model.compose_subtrees([word_queue, word_queue], [tree.follow_path(flip.path), relabeled.follow_path(flip.path)], [offset, offset])
        assert bad.value.label == flip.label
        assert gold.value.label != flip.label
        similarities.append(torch.nn.functional.cosine_similarity(gold.tree_hx.reshape(-1), bad.tree_hx.reshape(-1), dim=0))
    assert len(similarities) > 0
    assert torch.allclose(loss, 2.0 * sum(x + 1.0 for x in similarities), atol=1e-5)
    # the two versions are different now that the label vectors are not 0
    assert all(x < 0.9999 for x in similarities)

def test_train_one_batch_relabel(wordvec_pretrain_file):
    """
    The relabel loss is added to the transition loss of a batch and reported separately
    """
    tr = build_trainer(wordvec_pretrain_file, '--max_label_composition', 'film', '--contrastive_relabel_weight', '1.0',
                       '--contrastive_min_count', '1', '--contrastive_margin', '-1.0')
    model = tr.model
    args = model.args
    trees = tree_reader.read_trees(TREEBANK)
    sequences = [transition_sequence.build_sequence(tree, model.transition_scheme) for tree in trees]
    training_batch = parser_training.compose_train_data(trees, sequences)
    transition_tensors = {x: torch.tensor(y, device=tr.device).unsqueeze(0) for (y, x) in enumerate(tr.transitions)}
    loss_function = nn.CrossEntropyLoss(reduction='sum')
    relabels = parser_training.build_contrastive_relabels(model, trees, args)

    model.train()
    set_random_seed(1000)
    without_stats = parser_training.train_model_one_batch(1, 0, model, training_batch, transition_tensors, lambda x: x, loss_function, None, args)
    assert without_stats.relabel_loss == 0.0
    tr.optimizer.zero_grad()

    set_random_seed(1000)
    stats = parser_training.train_model_one_batch(1, 0, model, training_batch, transition_tensors, lambda x: x, loss_function, None, args, None, relabels)
    # with the label vectors at 0, both versions compose the same, so each pair has a loss of 1 - (-1)
    assert stats.relabel_loss > 0.0
    assert stats.contrastive_loss == 0.0
    assert stats.epoch_loss == pytest.approx(without_stats.epoch_loss + stats.relabel_loss, rel=1e-4)
