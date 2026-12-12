"""
Test reading depparse training logs with grep_logs
"""

import pytest

from stanza.utils.depparse import grep_logs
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

def write_log(tmp_path, text, name="train.out"):
    filename = tmp_path / name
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

def test_run_group():
    assert grep_logs.run_group("it_vit.lattn.1004.out") == "it_vit.lattn.*.out"
    assert grep_logs.run_group("logs/it_vit.lattn_proj.1001.out") == "it_vit.lattn_proj.*.out"
    assert grep_logs.run_group("en_ewt_peft3.1002.out") == "en_ewt_peft3.*.out"
    assert grep_logs.run_group("train.out") == "train.out"

def test_main_groups(tmp_path, capsys):
    """
    Files whose names differ only in their last number are averaged together, and each group separately
    """
    a1 = write_log(tmp_path, FINISHED_LOG, "en.a.1001.out")
    a2 = write_log(tmp_path, FINISHED_LOG.replace("93.99", "93.79"), "en.a.1002.out")
    b1 = write_log(tmp_path, FINISHED_LOG, "en.b.1001.out")
    b2 = write_log(tmp_path, TIE_LOG, "en.b.1002.out")

    # one group: the averages have no label
    grep_logs.main([a1, a2])
    output = capsys.readouterr().out
    assert "Avg dev: 93.89  (std 0.14, 2 runs)" in output
    assert "Avg test: 93.65  (std 0.00, 2 runs)" in output

    grep_logs.main([a1, b1, a2, b2])
    output = capsys.readouterr().out.strip().split("\n")
    # each group's files come before its averages, in the order the groups first appeared
    assert output[0] == a1 + ": dev 93.99  test 93.65"
    assert output[1] == a2 + ": dev 93.79  test 93.65"
    assert output[2] == "Avg en.a.*.out dev: 93.89  (std 0.14, 2 runs)"
    assert output[3] == "Avg en.a.*.out test: 93.65  (std 0.00, 2 runs)"
    assert output[4] == ""
    assert output[5] == b1 + ": dev 93.99  test 93.65"
    # an unfinished run is listed with its group, but not averaged
    assert output[6].startswith(b2 + ": no result.  best dev so far 90.53 at step 12900")
    assert output[7] == "Avg en.b.*.out dev: 93.99  (1 run)"
    assert output[8] == "Avg en.b.*.out test: 93.65  (1 run)"
    assert len(output) == 9

    grep_logs.main(['--no_group', a1, b1, a2, b2])
    output = capsys.readouterr().out
    assert "Avg dev: 93.92  (std 0.12, 3 runs)" in output

def test_main_treebanks(tmp_path, capsys):
    """
    Within a group, the same run on a second treebank is averaged separately
    """
    en_log = write_log(tmp_path, FINISHED_LOG, "mix.1001.out")
    it_log = write_log(tmp_path, FINISHED_LOG.replace("en_ewt", "it_vit").replace("93.99", "90.13"), "mix.1002.out")
    grep_logs.main([en_log, it_log])
    output = capsys.readouterr().out
    assert "Avg en_ewt dev: 93.99  (1 run)" in output
    assert "Avg it_vit dev: 90.13  (1 run)" in output
