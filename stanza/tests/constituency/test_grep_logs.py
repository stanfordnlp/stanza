"""
Test reading the conparser training logs

The most likely way for grep_logs to break is a change to the log
messages it reads, so these tests train a tiny model for a few epochs,
evaluate it on dev & test, and read the logs that produced
"""

from contextlib import contextmanager
import logging
import os

import pytest

import stanza
from stanza import Pipeline
from stanza.models.constituency import parser_training
from stanza.models.constituency import trainer
from stanza.tests import *
from stanza.tests.constituency import test_trainer
from stanza.utils.constituency import grep_logs

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

EPOCHS = 4

@contextmanager
def capture_log(filename, trainer_level):
    """
    Write the stanza logs to filename, in the same format the stanza log handler uses

    constituency_parser.main sets the trainer logger to DEBUG when
    training, and otherwise it is left at the default of INFO.  The
    level is restored afterwards, as test_trainer quiets that logger
    """
    handler = logging.FileHandler(filename, encoding="utf-8")
    handler.setFormatter(stanza.log_formatter)
    logger = logging.getLogger('stanza')
    logger.addHandler(handler)
    tlogger = logging.getLogger('stanza.constituency.trainer')
    old_level = tlogger.level
    tlogger.setLevel(trainer_level)
    try:
        yield
    finally:
        tlogger.setLevel(old_level)
        logger.removeHandler(handler)
        handler.close()

def concatenate(output_filename, *filenames):
    with open(output_filename, "w", encoding="utf-8") as fout:
        for filename in filenames:
            with open(filename, encoding="utf-8") as fin:
                fout.write(fin.read())
    return output_filename

@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    """
    Train for EPOCHS epochs, evaluate on dev & test, then restart the training for one more epoch

    Returns the log filenames, along with the trainers as of epoch 3,
    EPOCHS, and EPOCHS+1, which say what the logs should report
    """
    tmpdirname = str(tmp_path_factory.mktemp("grep_logs"))
    wordvec_pretrain_file = f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

    train_file = os.path.join(tmpdirname, "en_test_train.mrg")
    dev_file = os.path.join(tmpdirname, "en_test_dev.mrg")
    test_file = os.path.join(tmpdirname, "en_test_test.mrg")
    with open(train_file, 'w', encoding='utf-8') as fout:
        fout.write(test_trainer.TREEBANK)
        fout.write(test_trainer.TREEBANK)
    for filename in (dev_file, test_file):
        with open(filename, 'w', encoding='utf-8') as fout:
            fout.write(test_trainer.TREEBANK)

    retag_pipeline = Pipeline(lang="en", processors="tokenize, pos", tokenize_pretokenized=True, dir=TEST_MODELS_DIR, download_method=None)

    def args_for(epochs, eval_file):
        return test_trainer.TestTrainer().training_args(wordvec_pretrain_file, tmpdirname, train_file, eval_file, '--epochs', str(epochs))

    files = {}
    files['train'] = os.path.join(tmpdirname, "train.out")
    with capture_log(files['train'], logging.DEBUG):
        args = args_for(EPOCHS, dev_file)
        trained = parser_training.train(args, None, [retag_pipeline])

    files['eval'] = os.path.join(tmpdirname, "eval.out")
    with capture_log(files['eval'], logging.INFO):
        for eval_file in (dev_file, test_file):
            eval_args = args_for(EPOCHS, eval_file)
            parser_training.evaluate(eval_args, eval_args['save_name'], [retag_pipeline])
    files['finished'] = concatenate(os.path.join(tmpdirname, "finished.out"), files['train'], files['eval'])

    # the trainer saved after epoch 3 knows the best dev score as of epoch 3
    epoch_3 = trainer.Trainer.load(args['save_each_name'] % 3, foundation_cache=retag_pipeline.foundation_cache)

    # train one more epoch, which restarts from the checkpoint
    files['restart'] = os.path.join(tmpdirname, "restart.out")
    with capture_log(files['restart'], logging.DEBUG):
        restarted = parser_training.train(args_for(EPOCHS + 1, dev_file), None, [retag_pipeline])

    return {
        'files': files,
        'epoch_3': epoch_3,
        'trained': trained,
        'restarted': restarted,
    }

def test_read_finished(logs):
    trained = logs['trained']
    result = grep_logs.read_log(logs['files']['finished'])
    assert set(result['final']) == {("en_test", "dev"), ("en_test", "test")}
    # the final dev evaluation is of the best model on the same dev set
    assert result['final'][("en_test", "dev")] == pytest.approx(trained.best_f1, abs=1e-6)
    # the dev & test sets have the same trees
    assert result['final'][("en_test", "test")] == pytest.approx(trained.best_f1, abs=1e-6)
    assert result['best_dev'][0] == pytest.approx(trained.best_f1, abs=1e-6)
    assert result['best_dev'][1] == trained.best_epoch
    assert result['last_epoch'] == EPOCHS
    assert result['finish_time'] is not None

def test_read_unfinished(logs):
    """
    The training log by itself has no final evaluation
    """
    trained = logs['trained']
    epoch_3 = logs['epoch_3']
    result = grep_logs.read_log(logs['files']['train'], epochs=3)
    assert result['final'] == {}
    assert result['best_dev'][0] == pytest.approx(trained.best_f1, abs=1e-6)
    assert result['best_dev'][1] == trained.best_epoch
    assert result['at_epochs'][0] == pytest.approx(epoch_3.best_f1, abs=1e-6)
    assert result['at_epochs'][1] == epoch_3.best_epoch
    assert result['last_epoch'] == EPOCHS

    result = grep_logs.read_log(logs['files']['train'], epochs=EPOCHS + 1)
    assert result['at_epochs'] is None

def test_read_restart(logs):
    """
    The log of a restarted run should continue from the epoch count and best score of the checkpoint
    """
    restarted = logs['restarted']
    result = grep_logs.read_log(logs['files']['restart'])
    assert result['final'] == {}
    assert result['best_dev'][0] == pytest.approx(restarted.best_f1, abs=1e-6)
    assert result['best_dev'][1] == restarted.best_epoch
    assert result['last_epoch'] == EPOCHS + 1

def test_eval_split():
    assert grep_logs.eval_split("data/constituency/en_ptb3-revised_dev.mrg") == ("en_ptb3-revised", "dev")
    assert grep_logs.eval_split("data/constituency/zh-hans_ctb-51_test.mrg") == ("zh-hans_ctb-51", "test")
    assert grep_logs.eval_split("data/foo.mrg") == ("foo", "foo.mrg")

def test_main(logs, tmp_path, capsys):
    files = logs['files']
    best_f1 = logs['trained'].best_f1
    grep_logs.main([files['finished'], files['train']])
    output = capsys.readouterr().out
    assert "finished.out: dev %.5f  test %.5f  (best epoch %d)" % (best_f1, best_f1, logs['trained'].best_epoch) in output
    assert "train.out: no result." in output
    assert "Avg dev: %.5f" % best_f1 in output

    # with --epochs, the unfinished run is counted in the dev average
    grep_logs.main(['--epochs', '3', files['finished'], files['train']])
    output = capsys.readouterr().out
    assert "train.out: dev %.5f*" % logs['epoch_3'].best_f1 in output

    # the same run on a second treebank is averaged separately
    with open(files['finished'], encoding="utf-8") as fin:
        text = fin.read()
    zh_log = os.path.join(tmp_path, "zh.out")
    with open(zh_log, "w", encoding="utf-8") as fout:
        fout.write(text.replace("en_test_", "zh_test_"))
    grep_logs.main([files['finished'], zh_log])
    output = capsys.readouterr().out
    assert "Avg en_test dev: %.5f" % best_f1 in output
    assert "Avg zh_test test: %.5f" % best_f1 in output
