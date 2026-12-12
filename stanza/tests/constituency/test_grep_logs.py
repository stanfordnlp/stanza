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
def capture_log(filename):
    """
    Write the stanza logs to filename instead of stderr, in the format the stanza log handler uses
    """
    handler = logging.FileHandler(filename, encoding="utf-8")
    handler.setFormatter(stanza.log_formatter)
    logger = logging.getLogger('stanza')
    has_stderr_handler = stanza.log_handler in logger.handlers
    if has_stderr_handler:
        logger.removeHandler(stanza.log_handler)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        if has_stderr_handler:
            logger.addHandler(stanza.log_handler)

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
    with capture_log(files['train']):
        args = args_for(EPOCHS, dev_file)
        trained = parser_training.train(args, None, [retag_pipeline])

    files['eval'] = os.path.join(tmpdirname, "eval.out")
    with capture_log(files['eval']):
        for eval_file in (dev_file, test_file):
            eval_args = args_for(EPOCHS, eval_file)
            parser_training.evaluate(eval_args, eval_args['save_name'], [retag_pipeline])
    files['finished'] = concatenate(os.path.join(tmpdirname, "finished.out"), files['train'], files['eval'])

    # the trainer saved after epoch 3 knows the best dev score as of epoch 3
    epoch_3 = trainer.Trainer.load(args['save_each_name'] % 3, foundation_cache=retag_pipeline.foundation_cache)

    # train one more epoch, which restarts from the checkpoint
    files['restart'] = os.path.join(tmpdirname, "restart.out")
    with capture_log(files['restart']):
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

def copy_log(filename, tmp_path, name, replace=None):
    """
    Copy a log under a new name, optionally replacing some text in it
    """
    with open(filename, encoding="utf-8") as fin:
        text = fin.read()
    if replace is not None:
        text = text.replace(*replace)
    new_filename = os.path.join(tmp_path, name)
    with open(new_filename, "w", encoding="utf-8") as fout:
        fout.write(text)
    return new_filename

def test_main(logs, tmp_path, capsys):
    files = logs['files']
    best_f1 = logs['trained'].best_f1
    grep_logs.main([files['finished']])
    output = capsys.readouterr().out
    assert "finished.out: dev %.5f  test %.5f  (best epoch %d)" % (best_f1, best_f1, logs['trained'].best_epoch) in output
    assert "Avg dev: %.5f" % best_f1 in output

    grep_logs.main([files['train']])
    output = capsys.readouterr().out
    assert "train.out: no result." in output

    # with --epochs, the unfinished run is counted in the dev average
    grep_logs.main(['--epochs', '3', files['train']])
    output = capsys.readouterr().out
    assert "train.out: dev %.5f*" % logs['epoch_3'].best_f1 in output

def test_main_groups(logs, tmp_path, capsys):
    """
    Files whose names differ only in their last number are averaged together, and each group separately
    """
    files = logs['files']
    best_f1 = logs['trained'].best_f1
    a1 = copy_log(files['finished'], tmp_path, "id.a.1001.out")
    a2 = copy_log(files['finished'], tmp_path, "id.a.1002.out")
    b1 = copy_log(files['finished'], tmp_path, "id.b.1001.out")

    # one group: the averages have no label
    grep_logs.main([a1, a2])
    output = capsys.readouterr().out
    assert "Avg dev: %.5f  (std 0.00000, 2 runs)" % best_f1 in output

    grep_logs.main([a1, b1, a2])
    output = capsys.readouterr().out.strip().split("\n")
    # each group's files come before its averages, in the order the groups first appeared
    assert output[0].startswith(a1)
    assert output[1].startswith(a2)
    assert output[2] == "Avg id.a.*.out dev: %.5f  (std 0.00000, 2 runs)" % best_f1
    assert output[3] == "Avg id.a.*.out test: %.5f  (std 0.00000, 2 runs)" % best_f1
    assert output[4] == ""
    assert output[5].startswith(b1)
    assert output[6] == "Avg id.b.*.out dev: %.5f  (1 run)" % best_f1

    grep_logs.main(['--no_group', a1, b1, a2])
    output = capsys.readouterr().out
    assert "Avg dev: %.5f  (std 0.00000, 3 runs)" % best_f1 in output

def test_main_treebanks(logs, tmp_path, capsys):
    """
    Within a group, the same run on a second treebank is averaged separately
    """
    files = logs['files']
    best_f1 = logs['trained'].best_f1
    en_log = copy_log(files['finished'], tmp_path, "mix.1001.out")
    zh_log = copy_log(files['finished'], tmp_path, "mix.1002.out", replace=("en_test_", "zh_test_"))
    grep_logs.main([en_log, zh_log])
    output = capsys.readouterr().out
    assert "Avg en_test dev: %.5f" % best_f1 in output
    assert "Avg zh_test test: %.5f" % best_f1 in output

def test_run_group():
    assert grep_logs.run_group("id.lattn.1004.out") == "id.lattn.*.out"
    assert grep_logs.run_group("logs/id.lattn_proj.1001.out") == "id.lattn_proj.*.out"
    assert grep_logs.run_group("en_ptb3_peft.1002.out") == "en_ptb3_peft.*.out"
    assert grep_logs.run_group("finished.out") == "finished.out"
