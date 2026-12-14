"""
Test reading the NER training logs

As with the conparser's grep_logs tests, these train a tiny NER model,
evaluate it on dev & test, and read the logs that produced, so that a
change to the log messages breaks the tests.  The scores read from the
logs are checked against the scores of the predictions written by the
tagger
"""

import pytest

from stanza.models import ner_tagger
from stanza.models.ner import scorer
from stanza.tests import TEST_WORKING_DIR
from stanza.tests.capture_logs import capture_log, concatenate
from stanza.tests.ner.test_ner_training import EN_TRAIN_BIO, EN_DEV_BIO, write_temp_file
from stanza.utils.confusion import confusion_to_weighted_f1
from stanza.utils.ner import grep_logs

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

MAX_STEPS = 100
EVAL_INTERVAL = 20

def score_results(results_file):
    """
    The entity, token, and weighted F1 of the word, gold, pred lines written by --eval_output_file
    """
    gold_tags = [[]]
    pred_tags = [[]]
    with open(results_file, encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                if gold_tags[-1]:
                    gold_tags.append([])
                    pred_tags.append([])
                continue
            _, gold, pred = line.split("\t")
            gold_tags[-1].append(gold)
            pred_tags[-1].append(pred)
    if not gold_tags[-1]:
        gold_tags.pop()
        pred_tags.pop()
    _, _, entity_f1, _ = scorer.score_by_entity(pred_tags, gold_tags, verbose=False)
    _, _, token_f1, confusion = scorer.score_by_token(pred_tags, gold_tags, verbose=False)
    weighted_f1 = confusion_to_weighted_f1(confusion, exclude=["O"])
    return {"entity": entity_f1 * 100, "token": token_f1 * 100, "weighted": weighted_f1 * 100}

@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    """
    Train for MAX_STEPS steps, then evaluate on dev & test

    Returns the log filenames, and the scores of the dev & test
    predictions for each score type, which the logs should report
    """
    tmp_path = tmp_path_factory.mktemp("grep_logs")
    data = {}
    # test is the training data, so that dev & test have different scores
    for split, text in (("train", EN_TRAIN_BIO), ("dev", EN_DEV_BIO), ("test", EN_TRAIN_BIO)):
        data[split] = str(tmp_path / ("en_test.%s.json" % split))
        write_temp_file(data[split], text)

    common_args = ["--wordvec_pretrain_file", f'{TEST_WORKING_DIR}/in/tiny_emb.pt',
                   "--shorthand", "en_test",
                   "--save_dir", str(tmp_path / "models"),
                   "--save_name", "test_ner.pt"]

    files = {}
    files['train'] = str(tmp_path / "train.out")
    with capture_log(files['train']):
        ner_tagger.main(common_args + ["--data_dir", str(tmp_path),
                                       "--train_file", data['train'],
                                       "--eval_file", data['dev'],
                                       "--mode", "train",
                                       "--eval_interval", str(EVAL_INTERVAL),
                                       "--max_steps", str(MAX_STEPS)])

    scores = {}
    files['eval'] = str(tmp_path / "eval.out")
    with capture_log(files['eval']):
        for split in ("dev", "test"):
            results_file = str(tmp_path / ("en_test.%s.results" % split))
            ner_tagger.main(common_args + ["--eval_file", data[split],
                                           "--eval_output_file", results_file,
                                           "--mode", "predict"])
            scores[split] = score_results(results_file)
    files['finished'] = concatenate(str(tmp_path / "finished.out"), files['train'], files['eval'])

    return {
        'files': files,
        'scores': scores,
    }

def test_read_finished(logs):
    """
    Each kind of score is read for both dev & test
    """
    scores = logs['scores']
    for score_type in grep_logs.SCORE_TYPES:
        final_scores, _, _, _ = grep_logs.read_log(logs['files']['finished'], score_type)
        # the weighted F1 is logged with 4 digits after the decimal point, the others with 2
        assert final_scores == {("en_test", "dev"): pytest.approx(scores["dev"][score_type], abs=0.005),
                                ("en_test", "test"): pytest.approx(scores["test"][score_type], abs=0.005)}

def test_read_unfinished(logs):
    """
    The training log alone has the best dev score, which is the score of the model saved

    The training log also has "Score by entity" tables, but no NER
    tagger score lines, so it has no final scores
    """
    final_scores, best_dev, last_step, last_time = grep_logs.read_log(logs['files']['train'])
    assert final_scores == {}
    assert best_dev[0] == pytest.approx(logs['scores']['dev']['entity'], abs=0.005)
    assert best_dev[1] % EVAL_INTERVAL == 0
    assert last_step == MAX_STEPS
    assert last_time[0] is not None
    assert not last_time[1]

def test_read_truncated(logs, tmp_path):
    """
    A log which ends before the last score line has only the dev score

    The token & weighted scores logged before the cut aren't mistaken for test scores
    """
    with open(logs['files']['finished'], encoding="utf-8") as fin:
        lines = fin.readlines()
    last_score = max(idx for idx, line in enumerate(lines) if "NER tagger score" in line)
    truncated = tmp_path / "truncated.out"
    truncated.write_text("".join(lines[:last_score]), encoding="utf-8")
    for score_type in grep_logs.SCORE_TYPES:
        final_scores, _, _, _ = grep_logs.read_log(str(truncated), score_type)
        assert final_scores == {("en_test", "dev"): pytest.approx(logs['scores']["dev"][score_type], abs=0.005)}

def test_main(logs, capsys):
    files = logs['files']
    scores = logs['scores']
    grep_logs.main([files['finished']])
    output = capsys.readouterr().out.strip().split("\n")
    assert output[0] == "%s: dev %.2f  test %.2f" % (files['finished'], scores['dev']['entity'], scores['test']['entity'])
    assert output[1] == "Avg dev: %.2f  (1 run)" % scores['dev']['entity']
    assert output[2] == "Avg test: %.2f  (1 run)" % scores['test']['entity']

    grep_logs.main(['--score', 'token', files['finished']])
    output = capsys.readouterr().out.strip().split("\n")
    assert output[0] == "%s: dev %.2f  test %.2f" % (files['finished'], scores['dev']['token'], scores['test']['token'])

    grep_logs.main([files['train']])
    output = capsys.readouterr().out.strip().split("\n")
    assert len(output) == 1
    assert output[0].startswith("%s: no result.  best dev so far %.2f at step " % (files['train'], scores['dev']['entity']))
    assert ", last step %d finished at " % MAX_STEPS in output[0]

# an evaluation from a real log, where all three scores are different
EVAL_LOG = """
2026-12-14 00:16:22 INFO: Start evaluation...
2026-12-14 00:16:22 INFO: Score by entity:
Prec.	Rec.	F1
79.17	86.36	82.61
2026-12-14 00:16:22 INFO: Score by token:
Prec.	Rec.	F1
79.63	79.63	79.63
2026-12-14 00:16:22 INFO: Weighted f1 for non-O tokens: 0.734950
2026-12-14 00:16:22 INFO: NER tagger score: en_toy models/en_toy.pt data/ner/en_toy.dev.json 82.61
"""

def test_score_types(tmp_path):
    """
    Each score type reads its own score, which the tiny model above can't show, as its scores tie
    """
    log_file = tmp_path / "eval.out"
    log_file.write_text(EVAL_LOG.lstrip(), encoding="utf-8")
    expected = {"entity": 82.61, "token": 79.63, "weighted": 73.4950}
    for score_type in grep_logs.SCORE_TYPES:
        final_scores, _, _, _ = grep_logs.read_log(str(log_file), score_type)
        assert final_scores == {("en_toy", "dev"): pytest.approx(expected[score_type])}
