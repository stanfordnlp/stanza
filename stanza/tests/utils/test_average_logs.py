"""
Test the pieces shared by the grep_logs scripts
"""

import pytest

from stanza.utils import average_logs
from stanza.utils.average_logs import StepProgress

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def test_run_group():
    assert average_logs.run_group("it_vit.lattn.1004.out") == "it_vit.lattn.*.out"
    assert average_logs.run_group("logs/id.lattn_proj.1001.out") == "id.lattn_proj.*.out"
    # only the last number is replaced
    assert average_logs.run_group("en_ptb3_peft.1002.out") == "en_ptb3_peft.*.out"
    assert average_logs.run_group("en_worldwide-8class.peft.1004.out") == "en_worldwide-8class.peft.*.out"
    assert average_logs.run_group("train.out") == "train.out"

def test_eval_split():
    assert average_logs.eval_split("data/depparse/it_vit.dev.in.conllu") == "dev"
    assert average_logs.eval_split("data/ner/en_toy.test.json") == "test"
    assert average_logs.eval_split("data/constituency/en_ptb3-revised_dev.mrg") == "dev"
    # a piece between periods counts before "dev" or "test" elsewhere in the name
    assert average_logs.eval_split("data/ner/en_contest.dev.json") == "dev"
    assert average_logs.eval_split("data/depparse/sa_devanagari.test.in.conllu") == "test"
    assert average_logs.eval_split("data/ner/en_toy.json") == "en_toy.json"

def test_split_order():
    assert sorted(["train", "test", "dev", "extra"], key=average_logs.split_order) == ["dev", "test", "extra", "train"]

def test_summarize():
    assert average_logs.summarize([90.0]) == "90.00  (1 run)"
    assert average_logs.summarize([90.0, 91.0]) == "90.50  (std 0.71, 2 runs)"
    assert average_logs.summarize([0.9, 0.91], precision=5) == "0.90500  (std 0.00707, 2 runs)"

def test_format_scores():
    scores = {("en_ewt", "test"): 93.65, ("en_ewt", "dev"): 93.99}
    assert average_logs.format_scores(scores) == "dev 93.99  test 93.65"
    scores[("it_vit", "dev")] = 90.1
    assert average_logs.format_scores(scores) == "dev 93.99  test 93.65  dev 90.10  (en_ewt, it_vit)"
    assert average_logs.format_scores({("en_ptb3", "dev"): 0.95789}, precision=5) == "dev 0.95789"

def test_read_score_table():
    table = average_logs.read_score_table(["   UPOS    XPOS  UFeats AllTags\n", "  95.80   96.02   99.28   95.33\n"])
    assert table == {"UPOS": 95.80, "XPOS": 96.02, "UFeats": 99.28, "AllTags": 95.33}
    assert average_logs.read_score_table(["Prec.\tRec.\tF1\n", "79.63\t79.63\t79.63\n"])["F1"] == 79.63
    # the second line isn't scores, doesn't match the header, or is missing
    assert average_logs.read_score_table(["UPOS XPOS\n", "2026-12-13 INFO: next line\n"]) is None
    assert average_logs.read_score_table(["UPOS XPOS\n", "95.80\n"]) is None
    assert average_logs.read_score_table(["UPOS XPOS\n"]) is None

STEPS = [
    "2026-12-04 00:10:00 INFO: step 100: train_loss = 420.100000, dev_score = 0.9053",
    "2026-12-04 00:30:00 INFO: step 200: train_loss = 418.100000, dev_score = 0.9049",
    "2026-12-04 00:50:00 INFO: step 300: train_loss = 417.100000, dev_score = 0.9053",
]

def read_steps(later_ties, lines):
    progress = StepProgress(later_ties)
    for line in lines:
        progress.read_line(line)
    return progress

def test_step_ties():
    """
    Without saved model lines, a tie goes to the step training would keep
    """
    progress = read_steps(True, STEPS)
    assert progress.best_dev == pytest.approx((90.53, 300))
    assert progress.last_step == 300
    assert progress.last_time == ("2026-12-04 00:50:00", False)

    progress = read_steps(False, STEPS)
    assert progress.best_dev == pytest.approx((90.53, 100))

def test_step_saved():
    """
    The saved model lines decide a tie, in either capitalization
    """
    saved = "2026-12-04 00:10:01 INFO: new best model saved."
    progress = read_steps(True, STEPS[:1] + [saved] + STEPS[1:])
    assert progress.best_dev == pytest.approx((90.53, 100))

    saved = "2026-12-04 00:50:01 INFO: New best model saved."
    progress = read_steps(False, STEPS + [saved])
    assert progress.best_dev == pytest.approx((90.53, 300))

def test_read_line():
    progress = StepProgress(True)
    assert progress.read_line(STEPS[0])
    assert progress.read_line("2026-12-04 00:10:01 INFO: new best model saved.")
    assert not progress.read_line("2026-12-04 00:10:02 INFO: Model saved to foo.pt")
    assert not progress.read_line("2026-12-04 00:10:02 INFO: the dev_score is not a step line")

def test_step_checkpoint():
    """
    The best score can come from the checkpoint a run continued from
    """
    checkpoint = "2026-12-04 04:00:00 INFO: Continuing from checkpoint"
    progress = StepProgress(True)
    progress.continue_from_checkpoint(checkpoint, 5000, 84.0)
    assert progress.best_dev == (84.0, None)
    assert progress.last_step == 5000
    assert progress.last_time == ("2026-12-04 04:00:00", True)

    progress.read_line("2026-12-04 05:00:00 INFO: step 5100: train_loss = 0.834567, dev_score = 0.8350")
    assert progress.best_dev == (84.0, None)
    assert progress.last_step == 5100
    assert progress.last_time == ("2026-12-04 05:00:00", False)

def test_format_progress():
    assert average_logs.format_progress(None, None, None) == "no result"
    assert (average_logs.format_progress((90.53, 200), 300, ("2026-12-04 00:50:00", False)) ==
            "no result.  best dev so far 90.53 at step 200, last step 300 finished at 2026-12-04 00:50:00")
    assert (average_logs.format_progress((84.0, None), 5000, ("2026-12-04 04:00:00", True)) ==
            "no result.  best dev so far 84.00 (from a checkpoint), last step 5000 from a checkpoint, continued at 2026-12-04 04:00:00")
    assert average_logs.format_progress((90.53, 200), 300, None) == "no result.  best dev so far 90.53 at step 200, last step 300"

def test_describe_step_log():
    scores = {("en_ewt", "dev"): 93.99}
    assert average_logs.describe_step_log(scores, (93.99, 100), 100, None) == (scores, "dev 93.99")
    assert average_logs.describe_step_log({}, None, None, None) == ({}, "no result")

FAKE_LOGS = {
    "it.a.1001.out": ({("it_vit", "dev"): 90.0, ("it_vit", "test"): 91.0}, "first"),
    "it.a.1002.out": ({("it_vit", "dev"): 92.0, ("it_vit", "test"): 93.0}, "second"),
    "it.b.1001.out": ({}, "no result"),
    "it.b.1002.out": ({("it_vit", "dev"): 80.0, ("en_ewt", "dev"): 70.0}, "two treebanks"),
}

def test_summarize_logs(capsys):
    """
    Each group's files are listed with its averages after them, labeled when there is more than one group
    """
    average_logs.summarize_logs(["it.a.1001.out", "it.a.1002.out"], FAKE_LOGS.get)
    output = capsys.readouterr().out.strip().split("\n")
    assert output == ["it.a.1001.out: first",
                      "it.a.1002.out: second",
                      "Avg dev: 91.00  (std 1.41, 2 runs)",
                      "Avg test: 92.00  (std 1.41, 2 runs)"]

    average_logs.summarize_logs(["it.b.1001.out", "it.a.1001.out", "it.b.1002.out", "it.a.1002.out"], FAKE_LOGS.get)
    output = capsys.readouterr().out.strip().split("\n")
    assert output == ["it.b.1001.out: no result",
                      "it.b.1002.out: two treebanks",
                      "Avg it.b.*.out en_ewt dev: 70.00  (1 run)",
                      "Avg it.b.*.out it_vit dev: 80.00  (1 run)",
                      "",
                      "it.a.1001.out: first",
                      "it.a.1002.out: second",
                      "Avg it.a.*.out dev: 91.00  (std 1.41, 2 runs)",
                      "Avg it.a.*.out test: 92.00  (std 1.41, 2 runs)"]

    average_logs.summarize_logs(["it.a.1001.out", "it.b.1002.out", "it.a.1002.out"], FAKE_LOGS.get, group=False)
    output = capsys.readouterr().out.strip().split("\n")
    assert output[3:] == ["Avg en_ewt dev: 70.00  (1 run)",
                          "Avg it_vit dev: 87.33  (std 6.43, 3 runs)",
                          "Avg it_vit test: 92.00  (std 1.41, 2 runs)"]

def test_summarize_unknown_treebank(capsys):
    """
    Dev scores without a treebank join the only treebank of a group, or are averaged by themselves
    """
    logs = dict(FAKE_LOGS)
    logs["it.a.1003.out"] = ({(None, "dev"): 0.0}, "from training")
    average_logs.summarize_logs(["it.a.1001.out", "it.a.1003.out"], logs.get)
    output = capsys.readouterr().out.strip().split("\n")
    assert output[2:] == ["Avg dev: 45.00  (std 63.64, 2 runs)",
                          "Avg test: 91.00  (1 run)"]

    average_logs.summarize_logs(["it.b.1002.out", "it.a.1003.out"], logs.get, group=False)
    output = capsys.readouterr().out.strip().split("\n")
    assert output[2:] == ["Avg en_ewt dev: 70.00  (1 run)",
                          "Avg it_vit dev: 80.00  (1 run)",
                          "Avg dev (training logs only): 0.00  (1 run)"]

def test_log_message():
    assert average_logs.log_message("2026-12-14 00:54:55 INFO: UPOS\tXPOS\tUFeats\tAllTags\n") == "UPOS\tXPOS\tUFeats\tAllTags"
    # the second line of a multiline message has no prefix
    assert average_logs.log_message("   UPOS    XPOS  UFeats AllTags\n") == "   UPOS    XPOS  UFeats AllTags"
