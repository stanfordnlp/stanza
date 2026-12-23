"""
Test the error breakdown of stanza/utils/constituency/analyze_errors.py
"""

import random

import pytest

from stanza.models.constituency import tree_reader
from stanza.models.constituency.parse_tree import Tree
from stanza.tests import TEST_WORKING_DIR
from stanza.tests.constituency.test_lstm_model import build_model
from stanza.utils.constituency import analyze_errors

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

CORRECT_ATTACH = "(ROOT (S (NP (PRP I)) (VP (VBP want) (S (VP (TO to) (VP (VB eat) (NP (NP (NN spaghetti)) (PP (IN with) (NP (NNS meatballs))))))))))"
WRONG_ATTACH   = "(ROOT (S (NP (PRP I)) (VP (VBP want) (S (VP (TO to) (VP (VB eat) (NP (NN spaghetti)) (PP (IN with) (NP (NNS meatballs)))))))))"

def analyze(gold, pred):
    return analyze_errors.analyze_treebank(tree_reader.read_trees(gold), tree_reader.read_trees(pred))

def test_correct():
    stats = analyze(CORRECT_ATTACH, CORRECT_ATTACH)
    assert stats.trees == 1
    assert stats.trees_correct == 1
    # the root and the preterminals are not brackets
    assert stats.gold_brackets == 10
    assert stats.matched_brackets == 10
    assert sum(stats.categories["missing"].values()) == 0
    assert sum(stats.categories["extra"].values()) == 0
    assert stats.first_errors == {"NONE": 1}

def test_missing_single_node():
    stats = analyze(CORRECT_ATTACH, WRONG_ATTACH)
    assert stats.trees_correct == 0
    assert stats.gold_brackets == 10
    assert stats.pred_brackets == 9
    assert stats.matched_brackets == 9
    assert stats.categories["missing"] == {"single node": 1}
    assert stats.labels["missing"]["single node"] == {"NP": 1}
    assert sum(stats.categories["extra"].values()) == 0
    assert stats.single_nodes == {("VP", "NP", "NP", "PP", True): 1}

def test_extra_single_node():
    stats = analyze(WRONG_ATTACH, CORRECT_ATTACH)
    assert stats.categories["extra"] == {"single node": 1}
    assert sum(stats.categories["missing"].values()) == 0
    assert stats.single_nodes == {("VP", "NP", "NP", "PP", False): 1}

def test_single_node_matches_flips():
    """
    The single node patterns flip the gold tree into the predicted tree
    """
    stats = analyze(CORRECT_ATTACH, WRONG_ATTACH)
    gold = tree_reader.read_trees(CORRECT_ATTACH)[0]
    flips = gold.missing_node_flips(list(stats.single_nodes.keys()))
    assert len(flips) == 1
    assert gold.apply_missing_node_flip(flips[0]) == tree_reader.read_trees(WRONG_ATTACH)[0]

def test_single_node_predicted_tags():
    """
    Different predicted tags on the children still count as a single node error, using the gold tags
    """
    pred = WRONG_ATTACH.replace("(NN spaghetti)", "(NNS spaghetti)")
    stats = analyze(CORRECT_ATTACH, pred)
    assert stats.single_nodes == {("VP", "NP", "NP", "PP", True): 1}
    assert stats.tags == 7
    assert stats.tags_correct == 6

def test_label():
    stats = analyze("(ROOT (S (NP (PRP I)) (VP (VBP eat) (ADJP (JJ fast)))))",
                    "(ROOT (S (NP (PRP I)) (VP (VBP eat) (ADVP (JJ fast)))))")
    assert stats.categories["missing"] == {"label": 1}
    assert stats.categories["extra"] == {"label": 1}
    assert stats.label_errors == {("ADJP", "ADVP"): 1}
    assert stats.label_error_tags[("ADJP", "ADVP")] == {"JJ/JJ": 1}

def test_label_error_tags():
    """
    The first word tags of a label error show the predicted tag as well as the gold tag
    """
    stats = analyze("(ROOT (S (NP (PRP I)) (VP (VBP eat) (ADJP (JJ fast) (RB today)))))",
                    "(ROOT (S (NP (PRP I)) (VP (VBP eat) (ADVP (RB fast) (RB today)))))")
    assert stats.label_error_tags[("ADJP", "ADVP")] == {"JJ/RB": 1}
    report = analyze_errors.report_errors(stats, 5, 20)
    assert "| ADJP | ADVP | 1 | JJ/RB 1 |" in report

def test_tagset_overlap():
    """
    Predicted tags from a different tagset are pointed out in the report
    """
    gold = "(ROOT (S (NP (PRP I)) (VP (VBP eat))))"
    stats = analyze(gold, gold)
    assert stats.pred_tags_in_gold_tagset == 2
    assert "not in the gold tagset" not in analyze_errors.report_errors(stats, 5, 20)

    stats = analyze(gold, "(ROOT (S (NP (PRON I)) (VP (VERB eat))))")
    assert stats.pred_tags_in_gold_tagset == 0
    report = analyze_errors.report_errors(stats, 5, 20)
    assert "| predicted tags in the gold tagset | 0.0% |" in report
    assert "not in the gold tagset" in report

def test_unary():
    stats = analyze("(ROOT (S (S (VP (VB Seek))) (CC and) (S (VP (VB find)))))",
                    "(ROOT (S (VP (VB Seek)) (CC and) (S (VP (VB find)))))")
    assert stats.categories["missing"] == {"unary": 1}
    assert stats.labels["missing"]["unary"] == {"S": 1}
    assert sum(stats.categories["extra"].values()) == 0

def test_crossing():
    stats = analyze("(ROOT (S (NP (DT the) (NN dog)) (VP (VBZ barks) (ADVP (RB loudly)))))",
                    "(ROOT (S (NP (DT the)) (VP (NN dog) (VBZ barks)) (ADVP (RB loudly))))")
    # NP (0, 2) and VP (2, 4) both cross the predicted VP (1, 3)
    assert stats.categories["missing"] == {"crossing": 2}
    # the predicted NP (0, 1) is inside the gold NP, so it is other
    # the predicted VP (1, 3) crosses the gold NP and VP
    assert stats.categories["extra"] == {"crossing": 1, "other": 1}

def test_other():
    """
    A missing node with three children does not cross anything, but is not a single node error
    """
    stats = analyze("(ROOT (S (NP (DT the) (JJ big) (NN dog)) (VP (VBZ barks))))",
                    "(ROOT (S (DT the) (JJ big) (NN dog) (VP (VBZ barks))))")
    assert stats.categories["missing"] == {"other": 1}

def test_different_words():
    with pytest.raises(ValueError):
        analyze(CORRECT_ATTACH, WRONG_ATTACH.replace("meatballs", "sauce"))

def test_report():
    stats = analyze(CORRECT_ATTACH + "\n" + CORRECT_ATTACH, WRONG_ATTACH + "\n" + CORRECT_ATTACH)
    report = analyze_errors.report_errors(stats, 5, 20)
    assert "## Missing brackets" in report
    assert "| single node | 1 | 100.0% | NP 1 |" in report
    assert "| VP | NP | NP | PP | missing | 1 |" in report

def test_first_divergence():
    stats = analyze(CORRECT_ATTACH, WRONG_ATTACH)
    assert stats.divergences == {"MISSING_OPEN": 1}
    assert stats.divergence_labels["MISSING_OPEN"] == {"NP": 1}

    stats = analyze(WRONG_ATTACH, CORRECT_ATTACH)
    assert stats.divergences == {"EXTRA_OPEN": 1}

    stats = analyze(CORRECT_ATTACH, CORRECT_ATTACH)
    assert stats.divergences == {}

def test_first_divergence_kinds():
    """
    Each kind of divergence, with its label
    """
    from stanza.models.constituency.error_analysis_in_order import first_divergence, Divergence
    def divergence(gold, pred):
        result = first_divergence(tree_reader.read_trees(gold)[0], tree_reader.read_trees(pred)[0])
        return result.kind, result.label

    # the predicted NP ends after "the", the gold NP after "dog"
    gold = "(ROOT (S (NP (DT the) (NN dog)) (VP (VBZ barks))))"
    pred = "(ROOT (S (NP (DT the)) (VP (NN dog) (VBZ barks))))"
    assert divergence(gold, pred) == (Divergence.CLOSED_TOO_EARLY, "NP")
    assert divergence(pred, gold) == (Divergence.CLOSED_TOO_LATE, "NP")

    # the label of the VP is wrong
    pred = "(ROOT (S (NP (DT the) (NN dog)) (ADJP (VBZ barks))))"
    assert divergence(gold, pred) == (Divergence.WRONG_OPEN_LABEL, "VP->ADJP")

def test_report_divergence():
    stats = analyze(CORRECT_ATTACH, WRONG_ATTACH)
    report = analyze_errors.report_errors(stats, 5, 20)
    assert "| MISSING_OPEN | 1 | 100.0% | 0 | NP 1 |" in report

def test_mirror_edit():
    assert analyze_errors.mirror_edit(("VP", "NP", "NP", "PP")) == ("VP", "NP", "PP", "NP")
    assert analyze_errors.mirror_edit(("VP", "NP", "NP", "PP", True)) == ("VP", "NP", "PP", "NP", True)

@pytest.fixture(scope="module")
def pretrain_file():
    return f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

@pytest.mark.parametrize("reverse", [False, True])
def test_flip_cosines(pretrain_file, reverse):
    model = build_model(pretrain_file, *(['--reversed'] if reverse else []))
    trees = tree_reader.read_trees(CORRECT_ATTACH + "\n" + WRONG_ATTACH)
    edits = [("VP", "NP", "NP", "PP")]
    if reverse:
        trees = [tree.reverse() for tree in trees]
        edits = [analyze_errors.mirror_edit(edit) for edit in edits]
    edits = Tree.prepare_flip_edits(analyze_errors.usable_edits(model, edits))
    cosines = analyze_errors.flip_cosines(model, trees, edits, 5, 100, random.Random(1234))
    # one removal in the first tree, one addition in the second
    assert len(cosines) == 2
    assert all(-1.0001 <= x <= 1.0001 for x in cosines)

    # the cap on flips per tree
    assert len(analyze_errors.flip_cosines(model, trees[:1], edits, 0, 100, random.Random(1234))) == 0

def test_report_cosines():
    report = analyze_errors.report_cosines([("some flips", [0.1, 0.2, 0.6, 0.9]), ("no flips", [])], [0.5, 0.0])
    assert "| some flips | 4 | 0.450 |" in report
    assert "| 50.0% | 0.0% |" in report
    assert "| no flips | 0 | - |" in report
