"""
Test reading the depparse training logs

As with the conparser's grep_logs tests, these train a tiny parser,
evaluate it on dev & test, then continue the training from its
checkpoint, and read the logs that produced, so that a change to the
log messages breaks the tests.  The scores read from the logs are
checked against the scores of the predictions written by the parser
"""

import pytest

from stanza.models import parser
from stanza.models.depparse import scorer
from stanza.tests import TEST_WORKING_DIR
from stanza.tests.capture_logs import capture_log, concatenate
from stanza.tests.depparse.test_parser import TRAIN_DATA, DEV_DATA
from stanza.utils.depparse import grep_logs

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

MAX_STEPS = 18
RESTART_STEPS = 24
EVAL_INTERVAL = 6

@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    """
    Train for MAX_STEPS steps, evaluate on dev & test, then continue the training to RESTART_STEPS

    Returns the log filenames, the LAS of the dev & test predictions
    after the first training, which the logs should report, and the LAS
    on dev of the model saved after the restart
    """
    tmp_path = tmp_path_factory.mktemp("grep_logs")
    data = {}
    # test is the training data, so that dev & test have different scores
    for split, text in (("train", TRAIN_DATA), ("dev", DEV_DATA), ("test", TRAIN_DATA)):
        data[split] = str(tmp_path / ("en_test.%s.in.conllu" % split))
        with open(data[split], "w", encoding="utf-8") as fout:
            fout.write(text)

    common_args = ["--wordvec_pretrain_file", f'{TEST_WORKING_DIR}/in/tiny_emb.pt',
                   "--shorthand", "en_test",
                   "--save_dir", str(tmp_path),
                   "--save_name", "test_parser.pt",
                   "--lang", "en"]

    def train_args(max_steps):
        return common_args + ["--train_file", data['train'],
                              "--eval_file", data['dev'],
                              "--mode", "train",
                              "--log_step", "3",
                              "--eval_interval", str(EVAL_INTERVAL),
                              "--max_steps", str(max_steps),
                              "--augment_nopunct", "0.0"]

    def evaluate(split):
        """
        Predict split with the saved model, returning the LAS of its predictions
        """
        pred_file = str(tmp_path / ("en_test.%s.pred.conllu" % split))
        parser.main(common_args + ["--eval_file", data[split],
                                   "--output_file", pred_file,
                                   "--mode", "predict"])
        _, _, las = scorer.score(pred_file, data[split], verbose=False)
        return las * 100

    files = {}
    files['train'] = str(tmp_path / "train.out")
    with capture_log(files['train']):
        parser.main(train_args(MAX_STEPS))

    files['eval'] = str(tmp_path / "eval.out")
    with capture_log(files['eval']):
        scores = {split: evaluate(split) for split in ("dev", "test")}
    files['finished'] = concatenate(str(tmp_path / "finished.out"), files['train'], files['eval'])

    files['restart'] = str(tmp_path / "restart.out")
    with capture_log(files['restart']):
        parser.main(train_args(RESTART_STEPS))
    restart_dev = evaluate("dev")

    return {
        'files': files,
        'scores': scores,
        'restart_dev': restart_dev,
    }

def test_read_finished(logs):
    scores = logs['scores']
    final_scores, _, _, _ = grep_logs.read_log(logs['files']['finished'])
    assert final_scores == {("en_test", "dev"): pytest.approx(scores["dev"], abs=0.005),
                            ("en_test", "test"): pytest.approx(scores["test"], abs=0.005)}

def test_read_unfinished(logs):
    """
    The training log alone has the best dev score, which is the score of the model saved
    """
    final_scores, best_dev, last_step, last_time = grep_logs.read_log(logs['files']['train'])
    assert final_scores == {}
    assert best_dev[0] == pytest.approx(logs['scores']['dev'], abs=0.005)
    assert best_dev[1] % EVAL_INTERVAL == 0
    assert last_step == MAX_STEPS
    assert last_time[0] is not None
    assert not last_time[1]

def test_read_restart(logs):
    """
    A run which continued from a checkpoint knows the checkpoint's best dev score

    The best dev score is from the checkpoint unless the restarted
    training found a better model, and either way it is the score of
    the model saved at the end
    """
    _, first_best, _, _ = grep_logs.read_log(logs['files']['train'])
    final_scores, best_dev, last_step, last_time = grep_logs.read_log(logs['files']['restart'])
    assert final_scores == {}
    assert best_dev[0] == pytest.approx(logs['restart_dev'], abs=0.005)
    if best_dev[1] is None:
        assert best_dev[0] == pytest.approx(first_best[0])
    else:
        assert best_dev[0] >= first_best[0]
        assert MAX_STEPS < best_dev[1] <= RESTART_STEPS
    assert last_step == RESTART_STEPS
    assert last_time[0] is not None
    assert not last_time[1]

def test_read_checkpoint_only(logs, tmp_path):
    """
    A restarted run which hasn't reached its first dev score yet reports the checkpoint
    """
    with open(logs['files']['restart'], encoding="utf-8") as fin:
        lines = fin.readlines()
    first_step = min(idx for idx, line in enumerate(lines) if "dev_score" in line)
    assert any("Continuing from checkpoint" in line for line in lines[:first_step])
    truncated = tmp_path / "truncated.out"
    truncated.write_text("".join(lines[:first_step]), encoding="utf-8")

    _, first_best, _, _ = grep_logs.read_log(logs['files']['train'])
    _, best_dev, last_step, last_time = grep_logs.read_log(str(truncated))
    assert best_dev == (pytest.approx(first_best[0]), None)
    assert last_step == MAX_STEPS
    assert last_time[1]

def test_main(logs, capsys):
    files = logs['files']
    scores = logs['scores']
    grep_logs.main([files['finished']])
    output = capsys.readouterr().out.strip().split("\n")
    assert output[0] == "%s: dev %.2f  test %.2f" % (files['finished'], scores['dev'], scores['test'])
    assert output[1] == "Avg dev: %.2f  (1 run)" % scores['dev']
    assert output[2] == "Avg test: %.2f  (1 run)" % scores['test']

    grep_logs.main([files['train']])
    output = capsys.readouterr().out.strip().split("\n")
    assert len(output) == 1
    assert output[0].startswith("%s: no result.  best dev so far %.2f at step " % (files['train'], scores['dev']))
    assert ", last step %d finished at " % MAX_STEPS in output[0]
