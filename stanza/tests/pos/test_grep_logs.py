"""
Test reading the POS training logs

As with the conparser's grep_logs tests, these train a tiny tagger,
evaluate it on dev & test the way run_pos does, and read the logs that
produced, so that a change to the log messages breaks the tests.  The
scores read from the logs are checked against the scores of the
predictions written by the tagger
"""

import pytest

from stanza.models import tagger
from stanza.models.common.utils import ud_scores
from stanza.tests import TEST_WORKING_DIR
from stanza.tests.capture_logs import capture_log, concatenate
from stanza.tests.pos.test_tagger import TRAIN_DATA, DEV_DATA
from stanza.utils.pos import grep_logs

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

MAX_STEPS = 100
EVAL_INTERVAL = 20

@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    """
    Train for MAX_STEPS steps, then evaluate on dev & test

    Returns the log filenames, and the scores of the dev & test
    predictions for each column, which the logs should report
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
                   "--save_name", "test_tagger.pt",
                   "--lang", "en"]

    files = {}
    files['train'] = str(tmp_path / "train.out")
    with capture_log(files['train']):
        tagger.main(common_args + ["--train_file", data['train'],
                                   "--eval_file", data['dev'],
                                   "--mode", "train",
                                   "--log_step", "10",
                                   "--eval_interval", str(EVAL_INTERVAL),
                                   "--max_steps", str(MAX_STEPS),
                                   "--augment_nopunct", "0.0"])

    scores = {}
    files['eval'] = str(tmp_path / "eval.out")
    with capture_log(files['eval']):
        for split in ("dev", "test"):
            pred_file = str(tmp_path / ("en_test.%s.pred.conllu" % split))
            tagger.main(common_args + ["--eval_file", data[split],
                                       "--output_file", pred_file,
                                       "--mode", "predict"])
            evaluation = ud_scores(data[split], pred_file)
            scores[split] = {column: evaluation[column].f1 * 100 for column in grep_logs.SCORE_COLUMNS}
    files['finished'] = concatenate(str(tmp_path / "finished.out"), files['train'], files['eval'])

    return {
        'files': files,
        'scores': scores,
    }

def test_read_finished(logs):
    """
    Each column of the table is read for both dev & test
    """
    scores = logs['scores']
    for column in grep_logs.SCORE_COLUMNS:
        final_scores, _, _, _ = grep_logs.read_log(logs['files']['finished'], column)
        assert final_scores == {("en_test", "dev"): pytest.approx(scores["dev"][column], abs=0.005),
                                ("en_test", "test"): pytest.approx(scores["test"][column], abs=0.005)}

def test_read_unfinished(logs):
    """
    The training log alone has the best dev score, which is the score of the model saved
    """
    final_scores, best_dev, last_step, last_time = grep_logs.read_log(logs['files']['train'])
    assert final_scores == {}
    assert best_dev[0] == pytest.approx(logs['scores']['dev']['AllTags'], abs=0.005)
    assert best_dev[1] % EVAL_INTERVAL == 0
    assert last_step == MAX_STEPS
    assert last_time[0] is not None
    assert not last_time[1]

def test_read_truncated(logs, tmp_path):
    """
    A log which ends before the last score line has only the dev score
    """
    with open(logs['files']['finished'], encoding="utf-8") as fin:
        lines = fin.readlines()
    last_score = max(idx for idx, line in enumerate(lines) if "POS Tagger score on" in line)
    truncated = tmp_path / "truncated.out"
    truncated.write_text("".join(lines[:last_score]), encoding="utf-8")
    final_scores, _, _, _ = grep_logs.read_log(str(truncated))
    assert list(final_scores) == [("en_test", "dev")]

def test_main(logs, capsys):
    files = logs['files']
    scores = logs['scores']
    grep_logs.main([files['finished']])
    output = capsys.readouterr().out.strip().split("\n")
    assert output[0] == "%s: dev %.2f  test %.2f" % (files['finished'], scores['dev']['AllTags'], scores['test']['AllTags'])
    assert output[1] == "Avg dev: %.2f  (1 run)" % scores['dev']['AllTags']
    assert output[2] == "Avg test: %.2f  (1 run)" % scores['test']['AllTags']

    grep_logs.main(['--score', 'UPOS', files['finished']])
    output = capsys.readouterr().out.strip().split("\n")
    assert output[0] == "%s: dev %.2f  test %.2f" % (files['finished'], scores['dev']['UPOS'], scores['test']['UPOS'])

    grep_logs.main([files['train']])
    output = capsys.readouterr().out.strip().split("\n")
    assert len(output) == 1
    assert output[0].startswith("%s: no result.  best dev so far %.2f at step " % (files['train'], scores['dev']['AllTags']))
    assert ", last step %d finished at " % MAX_STEPS in output[0]
