"""
Test some use cases of the chuliu_edmonds algorithm

(currently just the tarjan implementation)
"""

import numpy as np
import pytest

from stanza.models.common.chuliu_edmonds import tarjan

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def test_tarjan_basic():
    simple = np.array([0, 4, 4, 4, 0])
    result = tarjan(simple)
    assert result == []

    simple = np.array([0, 2, 0, 4, 2, 2])
    result = tarjan(simple)
    assert result == []

def test_tarjan_cycle():
    cycle_graph = np.array([0, 3, 1, 2])
    result = tarjan(cycle_graph)
    expected = np.array([False,  True,  True,  True])
    assert len(result) == 1
    np.testing.assert_array_equal(result[0], expected)

    cycle_graph = np.array([0, 3, 1, 2, 5, 6, 4])
    result = tarjan(cycle_graph)
    assert len(result) == 2
    expected = [np.array([False,  True,  True,  True, False, False, False]),
                np.array([False, False, False, False,  True,  True,  True])]
    for r, e in zip(result, expected):
        np.testing.assert_array_equal(r, e)

def test_one_root_all_positive_scores():
    # the scores are raw arc scores, not necessarily log probabilities,
    # so they can all be positive.  rescaling the root arcs by the
    # lowest score used to reward root arcs in that case, producing
    # a tree with two roots and tripping the assertion in
    # chuliu_edmonds_one_root
    from stanza.models.common.chuliu_edmonds import chuliu_edmonds_one_root
    scores = np.array([[0., 0., 0.],
                       [5., 0., 1.],
                       [5., 1., 0.]])
    tree = chuliu_edmonds_one_root(scores)
    # exactly one of the two words attaches to the root, the other
    # attaches to it: total score 5 + 1 either way
    assert list(tree[1:]).count(0) == 1
    assert scores[1, tree[1]] + scores[2, tree[2]] == 6.

def test_one_root_small_negative_minimum():
    # a lowest score close to zero used to make the root penalty
    # smaller than the gain from a second root arc
    from stanza.models.common.chuliu_edmonds import chuliu_edmonds_one_root
    scores = np.array([[0., 0., 0.],
                       [100., 0., -0.1],
                       [100., -0.1, 0.]])
    tree = chuliu_edmonds_one_root(scores)
    assert list(tree[1:]).count(0) == 1
    assert scores[1, tree[1]] + scores[2, tree[2]] == 99.9

def test_one_root_equal_scores():
    from stanza.models.common.chuliu_edmonds import chuliu_edmonds_one_root
    scores = np.ones((4, 4))
    tree = chuliu_edmonds_one_root(scores)
    assert list(tree[1:]).count(0) == 1
