"""
Test reading the conparser training logs
"""

import os

import pytest

from stanza.utils.constituency import grep_logs

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

def epoch_block(epoch, dev, best_epoch, best_dev, time="2026-12-02 08:08:06"):
    return """{time} INFO: Epoch {epoch} finished
  Transitions correct:   28
  Transitions incorrect: 86
  Total loss for epoch: 225.57612
  Dev score      ({epoch:5d}): {dev:8f}
  Best dev score ({best_epoch:5d}): {best_dev:8f}
{time} INFO: Model saved to saved_models/test_checkpoint.pt
""".format(time=time, epoch=epoch, dev=dev, best_epoch=best_epoch, best_dev=best_dev)

def final_eval(treebank, dev, test):
    return """2026-12-02 09:00:00 INFO: F1 score on data/constituency/{treebank}_dev.mrg: {dev:f}
2026-12-02 09:00:00 INFO: KBest F1 score on data/constituency/{treebank}_dev.mrg: 0.990000
2026-12-02 09:01:00 INFO: F1 score on data/constituency/{treebank}_test.mrg: {test:f}
""".format(treebank=treebank, dev=dev, test=test)

def training(epochs, scores):
    """
    Log lines for epochs 1..epochs, with the given dev scores
    """
    text = "2026-12-02 08:00:00 INFO: Expanded save_name: test.pt\n"
    best = (0.0, 0)
    for epoch, score in zip(range(1, epochs + 1), scores):
        if score > best[0]:
            best = (score, epoch)
        text += epoch_block(epoch, score, best[1], best[0], time="2026-12-02 08:%02d:00" % epoch)
    return text

def write(tmp_path, name, text):
    filename = os.path.join(tmp_path, name)
    with open(filename, "w", encoding="utf-8") as fout:
        fout.write(text)
    return filename

def test_read_finished(tmp_path):
    filename = write(tmp_path, "a.out", training(3, [0.90, 0.95, 0.94]) + final_eval("en_ptb3-revised", 0.95, 0.955))
    result = grep_logs.read_log(filename)
    assert result['final'] == {("en_ptb3-revised", "dev"): 0.95, ("en_ptb3-revised", "test"): 0.955}
    assert result['best_dev'] == (0.95, 2)
    assert result['last_epoch'] == 3
    assert result['finish_time'] == "2026-12-02 08:03:00"

def test_read_unfinished(tmp_path):
    filename = write(tmp_path, "a.out", training(4, [0.90, 0.95, 0.94, 0.93]))
    result = grep_logs.read_log(filename, epochs=3)
    assert result['final'] == {}
    assert result['best_dev'] == (0.95, 2)
    assert result['at_epochs'] == (0.95, 2)
    assert result['last_epoch'] == 4

    result = grep_logs.read_log(filename, epochs=10)
    assert result['at_epochs'] is None

def test_read_restart(tmp_path):
    text = "2026-12-02 08:00:00 INFO: Restarting trainer with a model trained for 7 epochs.  Best epoch 5, f1 0.960000\n"
    filename = write(tmp_path, "a.out", text)
    result = grep_logs.read_log(filename)
    assert result['best_dev'] == (0.96, 5)
    assert result['last_epoch'] == 7

def test_eval_split():
    assert grep_logs.eval_split("data/constituency/en_ptb3-revised_dev.mrg") == ("en_ptb3-revised", "dev")
    assert grep_logs.eval_split("data/constituency/zh-hans_ctb-51_test.mrg") == ("zh-hans_ctb-51", "test")
    assert grep_logs.eval_split("data/foo.mrg") == ("foo", "foo.mrg")

def test_main(tmp_path, capsys):
    a = write(tmp_path, "a.out", training(3, [0.90, 0.95, 0.94]) + final_eval("en_ptb3-revised", 0.95, 0.955))
    b = write(tmp_path, "b.out", training(3, [0.90, 0.93, 0.94]) + final_eval("en_ptb3-revised", 0.97, 0.965))
    c = write(tmp_path, "c.out", training(2, [0.90, 0.92]))
    d = write(tmp_path, "d.out", training(3, [0.90, 0.92, 0.91]))

    grep_logs.main([a, b, c, d])
    lines = capsys.readouterr().out.strip().split("\n")
    assert lines[0] == "%s: dev 0.95000  test 0.95500  (best epoch 2)" % a
    # the final dev score doesn't match training, so both are shown
    assert lines[1] == "%s: dev 0.97000  test 0.96500  (best epoch 3, training dev 0.94000)" % b
    assert lines[2] == "%s: no result.  best dev so far 0.92000 at epoch 2, last epoch 2 finished at 2026-12-02 08:02:00" % c
    assert lines[3].startswith("%s: no result." % d)
    assert lines[4] == "Avg dev: 0.96000  (std 0.01414, 2 runs)"
    assert lines[5] == "Avg test: 0.96000  (std 0.00707, 2 runs)"

    # with --epochs, a run which reached that epoch counts towards the dev average
    grep_logs.main(['--epochs', '3', a, b, c, d])
    lines = capsys.readouterr().out.strip().split("\n")
    assert lines[3] == "%s: dev 0.92000*  (best epoch 2 of 3, no final evaluation)" % d
    assert lines[4] == "Avg dev: 0.94667  (std 0.02517, 3 runs)"

def test_main_two_treebanks(tmp_path, capsys):
    a = write(tmp_path, "a.out", training(1, [0.95]) + final_eval("en_ptb3-revised", 0.95, 0.955))
    b = write(tmp_path, "b.out", training(1, [0.92]) + final_eval("zh-hans_ctb-51", 0.92, 0.93))
    grep_logs.main([a, b])
    lines = capsys.readouterr().out.strip().split("\n")
    assert lines[2:] == ["Avg en_ptb3-revised dev: 0.95000  (1 run)",
                         "Avg en_ptb3-revised test: 0.95500  (1 run)",
                         "Avg zh-hans_ctb-51 dev: 0.92000  (1 run)",
                         "Avg zh-hans_ctb-51 test: 0.93000  (1 run)"]
