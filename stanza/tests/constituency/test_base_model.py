"""
Tests for the batching in BaseModel.parse_sentences
"""

import logging

import pytest

from stanza.models.constituency import tree_reader
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import TransitionScheme

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

# the trees are different lengths so that parses finish at different times
TREES = """
(ROOT (S (NN a1)))
(ROOT (S (NN b1) (NN b2) (NN b3) (NN b4) (NN b5) (NN b6)))
(ROOT (S (NN c1) (NN c2)))
(ROOT (S (NN d1) (NN d2) (NN d3) (NN d4) (NN d5) (NN d6) (NN d7) (NN d8)))
(ROOT (S (NN e1)))
(ROOT (S (NN f1) (NN f2) (NN f3)))
(ROOT (S (NN g1)))
(ROOT (S (NN h1) (NN h2)))
"""

def first_word(tree):
    return tree.leaf_labels()[0]

@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_parse_sentences_order(batch_size):
    """
    The results come back in the original order, even if they finish in a different order
    """
    trees = tree_reader.read_trees(TREES)
    model = SimpleModel(transition_scheme=TransitionScheme.IN_ORDER)
    results = model.parse_sentences(iter(trees), model.build_batch_from_trees_with_gold_sequence, batch_size, model.predict_gold)
    assert [first_word(r.predictions[0].tree) for r in results] == [first_word(t) for t in trees]
    assert [r.predictions[0].tree for r in results] == trees

@pytest.mark.parametrize("broken_words", [("a1", "c1"), ("b1",), ("c1", "d1"), ("e1", "f1", "g1")])
@pytest.mark.parametrize("broken_step", [0, 1, 3])
@pytest.mark.parametrize("batch_size", [2, 3])
def test_parse_sentences_broken(broken_words, broken_step, batch_size, caplog):
    """
    If some parses break, the rest still come back in the original order
    """
    caplog.set_level(logging.CRITICAL, logger='stanza.constituency.trainer')
    trees = tree_reader.read_trees(TREES)
    model = SimpleModel(transition_scheme=TransitionScheme.IN_ORDER)

    def choose(states):
        _, transitions, _ = model.predict_gold(states)
        transitions = [None if first_word(state.gold_tree) in broken_words and state.num_transitions >= broken_step else transition
                       for state, transition in zip(states, transitions)]
        return None, transitions, None

    results = model.parse_sentences(iter(trees), model.build_batch_from_trees_with_gold_sequence, batch_size, choose)
    expected = [first_word(t) for t in trees if first_word(t) not in broken_words]
    assert [first_word(r.predictions[0].tree) for r in results] == expected
