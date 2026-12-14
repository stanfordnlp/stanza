"""
Test reading POS training logs with grep_logs
"""

import pytest

from stanza.utils.pos import grep_logs
from stanza.utils.pos.grep_logs import read_log

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

TIE_LOG = """
2026-12-13 20:10:00 INFO: step 400: train_loss = 0.420100, dev_score = 0.9453
2026-12-13 20:10:01 INFO: new best model saved.
2026-12-13 20:30:00 INFO: step 600: train_loss = 0.418100, dev_score = 0.9449
2026-12-13 21:07:10 INFO: step 800: train_loss = 0.415080, dev_score = 0.9453
2026-12-13 21:51:15 INFO: step 1000: train_loss = 0.410100, dev_score = 0.9451
"""

NO_SAVE_LOG = """
2026-12-13 20:10:00 INFO: step 100: train_loss = 0.420100, dev_score = 0.9453
2026-12-13 20:30:00 INFO: step 200: train_loss = 0.418100, dev_score = 0.9453
2026-12-13 20:50:00 INFO: step 300: train_loss = 0.417100, dev_score = 0.9449
"""

FINISHED_LOG = """
2026-12-13 21:00:00 INFO: step 5100: train_loss = 0.834567, dev_score = 0.9512
2026-12-13 21:00:01 INFO: new best model saved.
2026-12-13 21:00:02 INFO: Training ended with 5100 steps.
2026-12-13 22:20:02 INFO: Finished running dev set on
zh-hans_gsdsimp
   UPOS    XPOS  UFeats AllTags
  95.55   95.71   99.30   95.12
2026-12-13 22:23:02 INFO: Finished running test set on
zh-hans_gsdsimp
   UPOS    XPOS  UFeats AllTags
  95.80   96.02   99.28   95.33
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
    assert best_dev == pytest.approx((94.53, 400))
    assert last_step == 1000
    assert last_time == "2026-12-13 21:51:15"

def test_no_saves(tmp_path):
    """
    Without the saved model lines, a tie goes to the earlier step, as in training
    """
    _, best_dev, last_step, _ = read_log(write_log(tmp_path, NO_SAVE_LOG))
    assert best_dev == pytest.approx((94.53, 100))
    assert last_step == 300

def test_finished(tmp_path):
    filename = write_log(tmp_path, FINISHED_LOG)
    final_scores, best_dev, _, _ = read_log(filename)
    assert final_scores == {("zh-hans_gsdsimp", "dev"): 95.12, ("zh-hans_gsdsimp", "test"): 95.33}
    assert best_dev == pytest.approx((95.12, 5100))

    final_scores, _, _, _ = read_log(filename, "UPOS")
    assert final_scores == {("zh-hans_gsdsimp", "dev"): 95.55, ("zh-hans_gsdsimp", "test"): 95.80}

def test_truncated(tmp_path):
    """
    A log which ends partway through a score table has no result for that split
    """
    text = FINISHED_LOG.strip().split("\n")
    final_scores, _, _, _ = read_log(write_log(tmp_path, "\n".join(text[:-1]) + "\n"))
    assert final_scores == {("zh-hans_gsdsimp", "dev"): 95.12}

def test_run_group():
    assert grep_logs.run_group("zh-hans_gsdsimp.peft.1004.out") == "zh-hans_gsdsimp.peft.*.out"
    assert grep_logs.run_group("logs/en_ewt.max.1001.out") == "en_ewt.max.*.out"
    assert grep_logs.run_group("en_ewt_peft3.1002.out") == "en_ewt_peft3.*.out"
    assert grep_logs.run_group("train.out") == "train.out"

def test_main_groups(tmp_path, capsys):
    """
    Files whose names differ only in their last number are averaged together, and each group separately
    """
    a1 = write_log(tmp_path, FINISHED_LOG, "zh.a.1001.out")
    a2 = write_log(tmp_path, FINISHED_LOG.replace("95.12", "94.92"), "zh.a.1002.out")
    b1 = write_log(tmp_path, FINISHED_LOG, "zh.b.1001.out")
    b2 = write_log(tmp_path, TIE_LOG, "zh.b.1002.out")

    # one group: the averages have no label
    grep_logs.main([a1, a2])
    output = capsys.readouterr().out
    assert "Avg dev: 95.02  (std 0.14, 2 runs)" in output
    assert "Avg test: 95.33  (std 0.00, 2 runs)" in output

    grep_logs.main([a1, b1, a2, b2])
    output = capsys.readouterr().out.strip().split("\n")
    # each group's files come before its averages, in the order the groups first appeared
    assert output[0] == a1 + ": dev 95.12  test 95.33"
    assert output[1] == a2 + ": dev 94.92  test 95.33"
    assert output[2] == "Avg zh.a.*.out dev: 95.02  (std 0.14, 2 runs)"
    assert output[3] == "Avg zh.a.*.out test: 95.33  (std 0.00, 2 runs)"
    assert output[4] == ""
    assert output[5] == b1 + ": dev 95.12  test 95.33"
    # an unfinished run is listed with its group, but not averaged
    assert output[6] == b2 + ": no result.  best dev so far 94.53 at step 400, last step 1000 finished at 2026-12-13 21:51:15"
    assert output[7] == "Avg zh.b.*.out dev: 95.12  (1 run)"
    assert output[8] == "Avg zh.b.*.out test: 95.33  (1 run)"
    assert len(output) == 9

    grep_logs.main(['--no_group', a1, b1, a2, b2])
    output = capsys.readouterr().out
    assert "Avg dev: 95.05  (std 0.12, 3 runs)" in output

    grep_logs.main(['--score', 'UPOS', a1, a2])
    output = capsys.readouterr().out
    assert "Avg dev: 95.55  (std 0.00, 2 runs)" in output
    assert "Avg test: 95.80  (std 0.00, 2 runs)" in output

def test_main_treebanks(tmp_path, capsys):
    """
    Within a group, the same run on a second treebank is averaged separately
    """
    zh_log = write_log(tmp_path, FINISHED_LOG, "mix.1001.out")
    en_log = write_log(tmp_path, FINISHED_LOG.replace("zh-hans_gsdsimp", "en_ewt").replace("95.12", "96.13"), "mix.1002.out")
    grep_logs.main([zh_log, en_log])
    output = capsys.readouterr().out
    assert "Avg en_ewt dev: 96.13  (1 run)" in output
    assert "Avg zh-hans_gsdsimp dev: 95.12  (1 run)" in output
