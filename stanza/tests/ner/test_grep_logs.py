"""
Test reading NER training logs with grep_logs
"""

import pytest

from stanza.utils.ner import grep_logs
from stanza.utils.ner.grep_logs import read_log

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

TIE_LOG = """
2026-12-14 00:16:16 INFO: Score by entity:
Prec.	Rec.	F1
31.25	34.88	32.97
2026-12-14 00:16:16 INFO: step 40: train_loss = 9.383080, dev_score = 0.7957
2026-12-14 00:16:16 INFO: Model saved to models/en_toy.pt
2026-12-14 00:16:16 INFO: New best model saved.
2026-12-14 00:16:16 INFO:
2026-12-14 00:16:17 INFO: 2026-12-14 00:16:17: step 60/200, loss = 3.732381 (0.034 sec/batch), lr: 0.100000
2026-12-14 00:16:17 INFO: step 80: train_loss = 4.280149, dev_score = 0.7216
2026-12-14 00:16:19 INFO: step 120: train_loss = 2.131691, dev_score = 0.7957
2026-12-14 00:16:21 INFO: step 160: train_loss = 1.301251, dev_score = 0.7744
"""

NO_SAVE_LOG = """
2026-12-14 00:10:00 INFO: step 100: train_loss = 0.420100, dev_score = 0.9053
2026-12-14 00:30:00 INFO: step 200: train_loss = 0.418100, dev_score = 0.9053
2026-12-14 00:50:00 INFO: step 300: train_loss = 0.417100, dev_score = 0.9049
"""

FINISHED_LOG = """
2026-12-14 00:16:21 INFO: Score by entity:
Prec.	Rec.	F1
74.00	86.05	79.57
2026-12-14 00:16:21 INFO: step 160: train_loss = 1.301251, dev_score = 0.7957
2026-12-14 00:16:21 INFO: Model saved to models/en_toy.pt
2026-12-14 00:16:21 INFO: New best model saved.
2026-12-14 00:16:21 INFO:
2026-12-14 00:16:22 INFO: Training ended with 200 steps.
2026-12-14 00:16:22 INFO: Start evaluation...
2026-12-14 00:16:22 INFO: Score by entity:
Prec.	Rec.	F1
79.17	86.36	82.61
2026-12-14 00:16:22 INFO: Score by token:
Prec.	Rec.	F1
79.63	79.63	79.63
2026-12-14 00:16:22 INFO: Weighted f1 for non-O tokens: 0.734950
2026-12-14 00:16:22 INFO: NER tagger score: en_toy models/en_toy.pt data/ner/en_toy.dev.json 82.61
2026-12-14 00:16:22 INFO: NER Entity F1 scores:
  LOC: 69.57
2026-12-14 00:16:22 INFO: Start evaluation...
2026-12-14 00:16:22 INFO: Score by entity:
Prec.	Rec.	F1
91.30	95.45	93.33
2026-12-14 00:16:22 INFO: Score by token:
Prec.	Rec.	F1
91.67	91.67	91.67
2026-12-14 00:16:22 INFO: Weighted f1 for non-O tokens: 0.878906
2026-12-14 00:16:22 INFO: NER tagger score: en_toy models/en_toy.pt data/ner/en_toy.test.json 93.33
2026-12-14 00:16:22 INFO: NER Entity F1 scores:
  LOC: 82.35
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
    assert best_dev == pytest.approx((79.57, 40))
    assert last_step == 160
    assert last_time == "2026-12-14 00:16:21"

def test_no_saves(tmp_path):
    """
    Without the saved model lines, a tie goes to the earlier step, as in training
    """
    _, best_dev, last_step, _ = read_log(write_log(tmp_path, NO_SAVE_LOG))
    assert best_dev == pytest.approx((90.53, 100))
    assert last_step == 300

def test_finished(tmp_path):
    filename = write_log(tmp_path, FINISHED_LOG)
    final_scores, best_dev, _, _ = read_log(filename)
    assert final_scores == {("en_toy", "dev"): 82.61, ("en_toy", "test"): 93.33}
    assert best_dev == pytest.approx((79.57, 160))

    final_scores, _, _, _ = read_log(filename, "token")
    assert final_scores == {("en_toy", "dev"): 79.63, ("en_toy", "test"): 91.67}

    final_scores, _, _, _ = read_log(filename, "weighted")
    assert final_scores == pytest.approx({("en_toy", "dev"): 73.4950, ("en_toy", "test"): 87.8906})

def test_eval_split():
    assert grep_logs.eval_split("data/ner/en_toy.dev.json") == "dev"
    assert grep_logs.eval_split("data/ner/en_toy.test.json") == "test"
    # the piece between periods counts, not "test" in the dataset name
    assert grep_logs.eval_split("data/ner/en_contest.dev.json") == "dev"
    assert grep_logs.eval_split("data/ner/en_toy_dev.json") == "dev"
    assert grep_logs.eval_split("data/ner/en_toy.json") == "en_toy.json"

def test_run_group():
    assert grep_logs.run_group("en_worldwide-8class.peft.1004.out") == "en_worldwide-8class.peft.*.out"
    assert grep_logs.run_group("logs/hi_ijc.max.1001.out") == "hi_ijc.max.*.out"
    assert grep_logs.run_group("train.out") == "train.out"

def test_main_groups(tmp_path, capsys):
    """
    Files whose names differ only in their last number are averaged together, and each group separately
    """
    a1 = write_log(tmp_path, FINISHED_LOG, "en.a.1001.out")
    a2 = write_log(tmp_path, FINISHED_LOG.replace("82.61", "82.41"), "en.a.1002.out")
    b1 = write_log(tmp_path, FINISHED_LOG, "en.b.1001.out")
    b2 = write_log(tmp_path, TIE_LOG, "en.b.1002.out")

    # one group: the averages have no label
    grep_logs.main([a1, a2])
    output = capsys.readouterr().out
    assert "Avg dev: 82.51  (std 0.14, 2 runs)" in output
    assert "Avg test: 93.33  (std 0.00, 2 runs)" in output

    grep_logs.main([a1, b1, a2, b2])
    output = capsys.readouterr().out.strip().split("\n")
    # each group's files come before its averages, in the order the groups first appeared
    assert output[0] == a1 + ": dev 82.61  test 93.33"
    assert output[1] == a2 + ": dev 82.41  test 93.33"
    assert output[2] == "Avg en.a.*.out dev: 82.51  (std 0.14, 2 runs)"
    assert output[3] == "Avg en.a.*.out test: 93.33  (std 0.00, 2 runs)"
    assert output[4] == ""
    assert output[5] == b1 + ": dev 82.61  test 93.33"
    # an unfinished run is listed with its group, but not averaged
    assert output[6] == b2 + ": no result.  best dev so far 79.57 at step 40, last step 160 finished at 2026-12-14 00:16:21"
    assert output[7] == "Avg en.b.*.out dev: 82.61  (1 run)"
    assert output[8] == "Avg en.b.*.out test: 93.33  (1 run)"
    assert len(output) == 9

    grep_logs.main(['--no_group', a1, b1, a2, b2])
    output = capsys.readouterr().out
    assert "Avg dev: 82.54  (std 0.12, 3 runs)" in output

    grep_logs.main(['--score', 'token', a1, a2])
    output = capsys.readouterr().out
    assert "Avg dev: 79.63  (std 0.00, 2 runs)" in output
    assert "Avg test: 91.67  (std 0.00, 2 runs)" in output

def test_main_datasets(tmp_path, capsys):
    """
    Within a group, the same run on a second dataset is averaged separately
    """
    en_log = write_log(tmp_path, FINISHED_LOG, "mix.1001.out")
    hi_log = write_log(tmp_path, FINISHED_LOG.replace("en_toy", "hi_ijc").replace("82.61", "81.13"), "mix.1002.out")
    grep_logs.main([en_log, hi_log])
    output = capsys.readouterr().out
    assert "Avg en_toy dev: 82.61  (1 run)" in output
    assert "Avg hi_ijc dev: 81.13  (1 run)" in output
