"""
Test reading depparse training logs with grep_logs
"""

import pytest

from stanza.utils.depparse.grep_logs import read_log

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

TIE_LOG = """
2026-12-04 00:10:00 INFO: step 11100: train_loss = 420.100000, dev_score = 0.9053
2026-12-04 00:10:01 INFO: new best model saved.
2026-12-04 00:30:00 INFO: step 12000: train_loss = 418.100000, dev_score = 0.9049
2026-12-04 01:07:10 INFO: step 12900: train_loss = 415.080164, dev_score = 0.9053
2026-12-04 01:07:11 INFO: new best model saved.
2026-12-04 01:51:15 INFO: step 14900: train_loss = 410.100000, dev_score = 0.9053
"""

NO_SAVE_LOG = """
2026-12-04 00:10:00 INFO: step 100: train_loss = 420.100000, dev_score = 0.9053
2026-12-04 00:30:00 INFO: step 200: train_loss = 418.100000, dev_score = 0.9053
2026-12-04 00:50:00 INFO: step 300: train_loss = 417.100000, dev_score = 0.9049
"""

CHECKPOINT_LOG = """
2026-12-04 04:00:00 INFO: Continuing from checkpoint saved_models/foo.pt, previously trained for 5000 steps, with a best dev score of 0.8400
2026-12-04 05:00:00 INFO: step 5100: train_loss = 0.834567, dev_score = 0.8350
"""

FINISHED_LOG = """
2026-12-04 05:00:00 INFO: step 5100: train_loss = 0.834567, dev_score = 0.9399
2026-12-04 05:00:01 INFO: new best model saved.
2026-12-04 06:00:00 INFO: Parser score on en_ewt file data/depparse/en_ewt.dev.in.conllu: 93.99
2026-12-04 06:01:00 INFO: Parser score on en_ewt file data/depparse/en_ewt.test.in.conllu: 93.65
"""

def write_log(tmp_path, text):
    filename = tmp_path / "train.out"
    filename.write_text(text.lstrip(), encoding="utf-8")
    return str(filename)

def test_saved_tie(tmp_path):
    """
    A tie at the logged precision goes to the step where the model was saved
    """
    final_scores, best_dev, last_step, last_time = read_log(write_log(tmp_path, TIE_LOG))
    assert final_scores == {}
    assert best_dev == pytest.approx((90.53, 12900))
    assert last_step == 14900
    assert last_time == ("2026-12-04 01:51:15", False)

def test_no_saves(tmp_path):
    """
    Without the saved model lines, a tie goes to the later step, as in training
    """
    _, best_dev, last_step, _ = read_log(write_log(tmp_path, NO_SAVE_LOG))
    assert best_dev == pytest.approx((90.53, 200))
    assert last_step == 300

def test_checkpoint(tmp_path):
    """
    The best score can come from the checkpoint a run continued from
    """
    _, best_dev, last_step, last_time = read_log(write_log(tmp_path, CHECKPOINT_LOG))
    assert best_dev[0] == pytest.approx(84.00)
    assert best_dev[1] is None
    assert last_step == 5100
    assert last_time == ("2026-12-04 05:00:00", False)

def test_finished(tmp_path):
    final_scores, best_dev, _, _ = read_log(write_log(tmp_path, FINISHED_LOG))
    assert final_scores == {("en_ewt", "dev"): 93.99, ("en_ewt", "test"): 93.65}
    assert best_dev == pytest.approx((93.99, 5100))
