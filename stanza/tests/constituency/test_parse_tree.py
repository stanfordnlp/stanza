import pytest

from stanza.models.constituency.parse_tree import Tree, MissingNodeFlip, FlipEdits, RelabelFlip
from stanza.models.constituency import tree_reader

from stanza.tests import *

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

def test_leaf_preterminal():
    foo = Tree(label="foo")
    assert foo.is_leaf()
    assert not foo.is_preterminal()
    assert len(foo.children) == 0
    assert str(foo) == 'foo'

    bar = Tree(label="bar", children=foo)
    assert not bar.is_leaf()
    assert bar.is_preterminal()
    assert len(bar.children) == 1
    assert str(bar) == "(bar foo)"

    baz = Tree(label="baz", children=[bar])
    assert not baz.is_leaf()
    assert not baz.is_preterminal()
    assert len(baz.children) == 1
    assert str(baz) == "(baz (bar foo))"


def test_yield_preterminals():
    text = "((S (VP (VB Unban)) (NP (NNP Mox) (NNP Opal))))"
    trees = tree_reader.read_trees(text)

    preterminals = list(trees[0].yield_preterminals())
    assert len(preterminals) == 3
    assert str(preterminals) == "[(VB Unban), (NNP Mox), (NNP Opal)]"

def test_depth():
    text = "(foo) ((S (VP (VB Unban)) (NP (NNP Mox) (NNP Opal))))"
    trees = tree_reader.read_trees(text)
    assert trees[0].depth() == 0
    assert trees[1].depth() == 4

def test_unique_labels():
    """
    Test getting the unique labels from a tree

    Assumes tree_reader works, which should be fine since it is tested elsewhere
    """
    text="((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?))) ((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))"

    trees = tree_reader.read_trees(text)

    labels = Tree.get_unique_constituent_labels(trees)
    expected = ['NP', 'PP', 'ROOT', 'SBARQ', 'SQ', 'VP', 'WHNP']
    assert labels == expected

def test_unique_tags():
    """
    Test getting the unique tags from a tree
    """
    text="((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))"

    trees = tree_reader.read_trees(text)

    tags = Tree.get_unique_tags(trees)
    expected = ['.', 'DT', 'IN', 'NN', 'VBZ', 'WP']
    assert tags == expected


def test_unique_words():
    """
    Test getting the unique words from a tree
    """
    text="((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))"

    trees = tree_reader.read_trees(text)

    words = Tree.get_unique_words(trees)
    expected = ['?', 'Who', 'in', 'seat', 'sits', 'this']
    assert words == expected

def test_rare_words():
    """
    Test getting the unique words from a tree
    """
    text="((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))  ((SBARQ (NP (DT this) (NN seat)) (. ?)))"

    trees = tree_reader.read_trees(text)

    words = Tree.get_rare_words(trees, 0.5)
    expected = ['Who', 'in', 'sits']
    assert words == expected

def test_common_words():
    """
    Test getting the unique words from a tree
    """
    text="((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))  ((SBARQ (NP (DT this) (NN seat)) (. ?)))"

    trees = tree_reader.read_trees(text)

    words = Tree.get_common_words(trees, 3)
    expected = ['?', 'seat', 'this']
    assert words == expected

def test_root_labels():
    text="( (SBARQ-FOO (WHNP-BAR (WP Who)) (SQ#ASDF (VP=1 (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))"
    trees = tree_reader.read_trees(text)
    assert ["ROOT"] == Tree.get_root_labels(trees)

    text=("( (SBARQ-FOO (WHNP-BAR (WP Who)) (SQ#ASDF (VP=1 (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))" +
          "( (SBARQ-FOO (WHNP-BAR (WP Who)) (SQ#ASDF (VP=1 (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))" +
          "( (SBARQ-FOO (WHNP-BAR (WP Who)) (SQ#ASDF (VP=1 (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))")
    trees = tree_reader.read_trees(text)
    assert ["ROOT"] == Tree.get_root_labels(trees)

    text="(FOO) (BAR)"
    trees = tree_reader.read_trees(text)
    assert ["BAR", "FOO"] == Tree.get_root_labels(trees)

def test_prune_none():
    text=["((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (-NONE- in) (NP (DT this) (NN seat))))) (. ?)))", # test one dead node
          "((SBARQ (WHNP (-NONE- Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))", # test recursive dead nodes
          "((SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (-NONE- this) (-NONE- seat))))) (. ?)))"] # test all children dead
    expected=["(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (NP (DT this) (NN seat))))) (. ?)))",
              "(ROOT (SBARQ (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))",
              "(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in)))) (. ?)))"]

    for t, e in zip(text, expected):
        trees = tree_reader.read_trees(t)
        assert len(trees) == 1
        tree = trees[0].prune_none()
        assert e == str(tree)

def test_simplify_labels():
    text="( (SBARQ-FOO (WHNP-BAR (WP Who)) (SQ#ASDF (VP=1 (VBZ sits) (PP (IN in) (NP (DT this) (- -))))) (. ?)))"
    expected = "(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (- -))))) (. ?)))"
    trees = tree_reader.read_trees(text)
    trees = [t.simplify_labels() for t in trees]
    assert len(trees) == 1
    assert expected == str(trees[0])

def test_remap_constituent_labels():
    text="(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in)))) (. ?)))"
    expected="(ROOT (FOO (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in)))) (. ?)))"

    label_map = { "SBARQ": "FOO" }
    trees = tree_reader.read_trees(text)
    trees = [t.remap_constituent_labels(label_map) for t in trees]
    assert len(trees) == 1
    assert expected == str(trees[0])

def test_remap_constituent_words():
    text="(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in)))) (. ?)))"
    expected="(ROOT (SBARQ (WHNP (WP unban)) (SQ (VP (VBZ mox) (PP (IN opal)))) (. ?)))"

    word_map = { "Who": "unban", "sits": "mox", "in": "opal" }
    trees = tree_reader.read_trees(text)
    trees = [t.remap_words(word_map) for t in trees]
    assert len(trees) == 1
    assert expected == str(trees[0])

def test_replace_words():
    text="(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in)))) (. ?)))"
    expected="(ROOT (SBARQ (WHNP (WP unban)) (SQ (VP (VBZ mox) (PP (IN opal)))) (. ?)))"
    new_words = ["unban", "mox", "opal", "?"]

    trees = tree_reader.read_trees(text)
    assert len(trees) == 1
    tree = trees[0]
    new_tree = tree.replace_words(new_words)
    assert expected == str(new_tree)


def test_compound_constituents():
    # TODO: add skinny trees like this to the various transition tests
    text="((VP (VB Unban)))"
    trees = tree_reader.read_trees(text)
    assert Tree.get_compound_constituents(trees) == [('ROOT', 'VP')]

    text="(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in)))) (. ?)))"
    trees = tree_reader.read_trees(text)
    assert Tree.get_compound_constituents(trees) == [('PP',), ('ROOT', 'SBARQ'), ('SQ', 'VP'), ('WHNP',)]

    text="((VP (VB Unban)))   (ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in)))) (. ?)))"
    trees = tree_reader.read_trees(text)
    assert Tree.get_compound_constituents(trees) == [('PP',), ('ROOT', 'SBARQ'), ('ROOT', 'VP'), ('SQ', 'VP'), ('WHNP',)]

def test_equals():
    """
    Check one tree from the actual dataset for ==

    when built with compound Open, this didn't work because of a silly bug
    """
    text = "(ROOT (S (NP (DT The) (NNP Arizona) (NNPS Corporations) (NNP Commission)) (VP (VBD authorized) (NP (NP (DT an) (ADJP (CD 11.5)) (NN %) (NN rate) (NN increase)) (PP (IN at) (NP (NNP Tucson) (NNP Electric) (NNP Power) (NNP Co.))) (, ,) (UCP (ADJP (ADJP (RB substantially) (JJR lower)) (SBAR (IN than) (S (VP (VBN recommended) (NP (JJ last) (NN month)) (PP (IN by) (NP (DT a) (NN commission) (NN hearing) (NN officer))))))) (CC and) (NP (NP (QP (RB barely) (PDT half)) (DT the) (NN rise)) (VP (VBN sought) (PP (IN by) (NP (DT the) (NN utility)))))))) (. .)))"

    trees = tree_reader.read_trees(text)
    assert len(trees) == 1
    tree = trees[0]

    assert tree == tree

    trees2 = tree_reader.read_trees(text)
    tree2 = trees2[0]

    assert tree is not tree2
    assert tree == tree2


# This tree was causing the model to barf on CTB7,
# although it turns out the problem was just the
# depth of the unary, not the list
CHINESE_LONG_LIST_TREE = """
(ROOT
 (IP
  (NP (NNP 证券法))
  (VP
   (PP
    (IN 对)
    (NP
     (DNP
      (NP
       (NP (NNP 中国))
       (NP
        (NN 证券)
        (NN 市场)))
      (DEC 的))
     (NP (NN 运作))))
   (, ，)
   (PP
    (PP
     (IN 从)
     (NP
      (NP (NN 股票))
      (NP (VV 发行) (EC 、) (VV 交易))))
    (, ，)
    (PP
     (VV 到)
     (NP
      (NP (NN 上市) (NN 公司) (NN 收购))
      (EC 、)
      (NP (NN 证券) (NN 交易所))
      (EC 、)
      (NP (NN 证券) (NN 公司))
      (EC 、)
      (NP (NN 登记) (NN 结算) (NN 机构))
      (EC 、)
      (NP (NN 交易) (NN 服务) (NN 机构))
      (EC 、)
      (NP (NN 证券业) (NN 协会))
      (EC 、)
      (NP (NN 证券) (NN 监督) (NN 管理) (NN 机构))
      (CC 和)
      (NP
       (DNP
        (NP (CP (CP (IP (VP (VV 违法))))))
        (DEC 的))
       (NP (NN 法律) (NN 责任))))))
   (ADVP (RB 都))
   (VP
    (VV 作)
    (AS 了)
    (NP
     (ADJP (JJ 详细))
     (NP (NN 规定)))))
  (. 。)))
"""

WEIRD_UNARY = """
  (DNP
    (NP (CP (CP (IP (VP (ASDF
      (NP (NN 上市) (NN 公司) (NN 收购))
      (EC 、)
      (NP (NN 证券) (NN 交易所))
      (EC 、)
      (NP (NN 证券) (NN 公司))
      (EC 、)
      (NP (NN 登记) (NN 结算) (NN 机构))
      (EC 、)
      (NP (NN 交易) (NN 服务) (NN 机构))
      (EC 、)
      (NP (NN 证券业) (NN 协会))
      (EC 、)
      (NP (NN 证券) (NN 监督) (NN 管理) (NN 机构))))))))
    (DEC 的))
"""


def test_count_unaries():
    trees = tree_reader.read_trees(CHINESE_LONG_LIST_TREE)
    assert len(trees) == 1
    assert trees[0].count_unary_depth() == 5

    trees = tree_reader.read_trees(WEIRD_UNARY)
    assert len(trees) == 1
    assert trees[0].count_unary_depth() == 5

def test_str_bracket_labels():
    text = "((S (VP (VB Unban)) (NP (NNP Mox) (NNP Opal))))"
    expected = "(_ROOT (_S (_VP (_VB Unban )_VB )_VP (_NP (_NNP Mox )_NNP (_NNP Opal )_NNP )_NP )_S )_ROOT"

    trees = tree_reader.read_trees(text)
    assert len(trees) == 1
    assert "{:L}".format(trees[0]) == expected

def test_all_leaves_are_preterminals():
    text = "((S (VP (VB Unban)) (NP (NNP Mox) (NNP Opal))))"
    trees = tree_reader.read_trees(text)
    assert len(trees) == 1
    assert trees[0].all_leaves_are_preterminals()

    text = "((S (VP (VB Unban)) (NP (Mox) (NNP Opal))))"
    trees = tree_reader.read_trees(text)
    assert len(trees) == 1
    assert not trees[0].all_leaves_are_preterminals()

def test_latex():
    """
    Test the latex format for trees
    """
    expected = "\\Tree [.S [.NP Jennifer ] [.VP has [.NP nice antennae ] ] ]"
    tree = "(ROOT (S (NP (NNP Jennifer)) (VP (VBZ has) (NP (JJ nice) (NNS antennae)))))"
    tree = tree_reader.read_trees(tree)[0]
    text = "{:T}".format(tree)
    assert text == expected

def test_pretty_print():
    """
    Pretty print a couple trees - newlines & indentation
    """
    text = "(ROOT (S (VP (VB Unban)) (NP (NNP Mox) (NNP Opal)))) (ROOT (S (NP (DT The) (NNP Arizona) (NNPS Corporations) (NNP Commission)) (VP (VBD authorized) (NP (NP (DT an) (ADJP (CD 11.5)) (NN %) (NN rate) (NN increase)) (PP (IN at) (NP (NNP Tucson) (NNP Electric)))))))"
    trees = tree_reader.read_trees(text)
    assert len(trees) == 2

    expected = """(ROOT
  (S
    (VP (VB Unban))
    (NP (NNP Mox) (NNP Opal))))
"""

    assert "{:P}".format(trees[0]) == expected

    expected = """(ROOT
  (S
    (NP (DT The) (NNP Arizona) (NNPS Corporations) (NNP Commission))
    (VP
      (VBD authorized)
      (NP
        (NP
          (DT an)
          (ADJP (CD 11.5))
          (NN %)
          (NN rate)
          (NN increase))
        (PP
          (IN at)
          (NP (NNP Tucson) (NNP Electric)))))))
"""
    assert "{:P}".format(trees[1]) == expected

    assert text == "{:O} {:O}".format(*trees)

def test_reverse():
    text = "(ROOT (S (NP (PRP I)) (VP (VBP want) (S (VP (TO to) (VP (VB lick) (NP (NP (NNP Jennifer) (POS 's)) (NNS antennae))))))))"
    trees = tree_reader.read_trees(text)
    assert len(trees) == 1
    reversed_tree = trees[0].reverse()
    assert str(reversed_tree) == "(ROOT (S (VP (S (VP (VP (NP (NNS antennae) (NP (POS 's) (NNP Jennifer))) (VB lick)) (TO to))) (VBP want)) (NP (PRP I))))"

def read_single_tree(text):
    trees = tree_reader.read_trees(text)
    assert len(trees) == 1
    return trees[0]

def test_mark_spans():
    tree = read_single_tree("(ROOT (S (NP (PRP I)) (VP (VBP want) (S (VP (TO to) (VP (VB lick) (NP (NP (NNP Jennifer) (POS 's)) (NNS antennae))))))))")
    tree.mark_spans()

    assert tree.start_index == 0
    assert tree.end_index == 7
    for idx, pt in enumerate(tree.yield_preterminals()):
        assert pt.start_index == idx
        assert pt.end_index == idx + 1
    vp = tree.children[0].children[1]
    assert vp.start_index == 1
    assert vp.end_index == 7

CORRECT_ATTACH = "(ROOT (S (NP (PRP I)) (VP (VBP want) (S (VP (TO to) (VP (VB eat) (NP (NP (NN spaghetti)) (PP (IN with) (NP (NNS meatballs))))))))))"
WRONG_ATTACH   = "(ROOT (S (NP (PRP I)) (VP (VBP want) (S (VP (TO to) (VP (VB eat) (NP (NN spaghetti)) (PP (IN with) (NP (NNS meatballs)))))))))"

def test_single_missing_node_errors():
    correct_attach = read_single_tree(CORRECT_ATTACH)
    wrong_attach = read_single_tree(WRONG_ATTACH)

    errors = Tree.single_missing_node_errors(correct_attach, wrong_attach)
    assert errors == [('VP', 'NP', 'NP', 'PP', True)]

    errors = Tree.single_missing_node_errors(wrong_attach, correct_attach)
    assert errors == [('VP', 'NP', 'NP', 'PP', False)]

    assert Tree.single_missing_node_errors(correct_attach, correct_attach) == []

def test_count_binary_nodes():
    tree = read_single_tree(CORRECT_ATTACH)
    counts = tree.count_binary_nodes()
    assert counts[('VP', 'NP', 'NP', 'PP')] == 1
    assert counts[('NP', 'PP', 'IN', 'NP')] == 1
    assert counts[('S', 'VP', 'TO', 'VP')] == 1
    assert counts[('ROOT', 'S', 'NP', 'VP')] == 1
    # preterminals and unary nodes are not binary nodes
    assert all(len(key) == 4 for key in counts)
    assert sum(counts.values()) == 6

    # counts accumulate across trees
    tree.count_binary_nodes(counts)
    assert counts[('VP', 'NP', 'NP', 'PP')] == 2

COORD_TREE = "(ROOT (S (NP (PRP I)) (VP (VB eat) (NP (NN spaghetti)) (PP (IN with) (NP (NNS meatballs))) (PP (IN at) (NP (NN noon))))))"

def test_flip_remove():
    correct_attach = read_single_tree(CORRECT_ATTACH)
    wrong_attach = read_single_tree(WRONG_ATTACH)
    edits = [('VP', 'NP', 'NP', 'PP')]

    flips = correct_attach.missing_node_flips(edits)
    assert flips == [MissingNodeFlip((0, 1, 1, 0, 1), 1, True, edits[0])]
    flipped = correct_attach.apply_missing_node_flip(flips[0])
    assert flipped == wrong_attach
    # the original is unchanged
    assert correct_attach == read_single_tree(CORRECT_ATTACH)

    # the parent of the flip is the same in both trees
    assert flipped.follow_path(flips[0].path).label == 'VP'
    assert len(flipped.follow_path(flips[0].path).children) == 3

def test_flip_add():
    wrong_attach = read_single_tree(WRONG_ATTACH)
    correct_attach = read_single_tree(CORRECT_ATTACH)
    edits = [('VP', 'NP', 'NP', 'PP')]

    flips = wrong_attach.missing_node_flips(edits)
    assert flips == [MissingNodeFlip((0, 1, 1, 0, 1), 1, False, edits[0])]
    flipped = wrong_attach.apply_missing_node_flip(flips[0])
    assert flipped == correct_attach

def test_flip_add_needs_three_children():
    """
    Adding a node under a parent with two children would leave the parent unary
    """
    tree = read_single_tree("(ROOT (S (NP (PRP I)) (VP (VB eat))))")
    assert tree.missing_node_flips([('S', 'X', 'NP', 'VP')]) == []

def test_flip_remove_checks_parent():
    """
    A removal only applies if the parent label matches
    """
    correct_attach = read_single_tree(CORRECT_ATTACH)
    assert correct_attach.missing_node_flips([('S', 'NP', 'NP', 'PP')]) == []
    assert correct_attach.missing_node_flips([('S', 'NP', 'NP', 'PP', True)]) == []

def test_flip_direction():
    """
    An edit with should_nest only flips in the direction of the error
    """
    correct_attach = read_single_tree(CORRECT_ATTACH)
    wrong_attach = read_single_tree(WRONG_ATTACH)

    # the model left out the NP, so the gold tree can have it removed...
    missing = [('VP', 'NP', 'NP', 'PP', True)]
    assert len(correct_attach.missing_node_flips(missing)) == 1
    # ... but nothing can be added
    assert wrong_attach.missing_node_flips(missing) == []

    # the model added the NP, so the gold tree can have it added...
    added = [('VP', 'NP', 'NP', 'PP', False)]
    assert len(wrong_attach.missing_node_flips(added)) == 1
    # ... but nothing can be removed
    assert correct_attach.missing_node_flips(added) == []

    # the output of single_missing_node_errors can be used directly
    errors = Tree.single_missing_node_errors(correct_attach, wrong_attach)
    flips = correct_attach.missing_node_flips(errors)
    assert len(flips) == 1
    assert correct_attach.apply_missing_node_flip(flips[0]) == wrong_attach

def test_flip_multiple_sites():
    """
    Each flip changes exactly one place in the tree
    """
    tree = read_single_tree(COORD_TREE)
    edits = [('VP', 'NP', 'NP', 'PP'), ('VP', 'PP', 'PP', 'PP')]
    flips = tree.missing_node_flips(edits)
    assert len(flips) == 2

    expected = ["(ROOT (S (NP (PRP I)) (VP (VB eat) (NP (NP (NN spaghetti)) (PP (IN with) (NP (NNS meatballs)))) (PP (IN at) (NP (NN noon))))))",
                "(ROOT (S (NP (PRP I)) (VP (VB eat) (NP (NN spaghetti)) (PP (PP (IN with) (NP (NNS meatballs))) (PP (IN at) (NP (NN noon)))))))"]
    results = sorted(str(tree.apply_missing_node_flip(flip)) for flip in flips)
    assert results == sorted(expected)

    # flipping back and forth gets the original tree
    for flip in flips:
        flipped = tree.apply_missing_node_flip(flip)
        back = [x for x in flipped.missing_node_flips(edits) if x.path == flip.path and x.remove != flip.remove]
        assert len(back) == 1
        assert flipped.apply_missing_node_flip(back[0]) == tree

def test_apply_flip_mismatch():
    tree = read_single_tree(COORD_TREE)
    with pytest.raises(ValueError):
        tree.apply_missing_node_flip(MissingNodeFlip((0, 1), 1, True, ('VP', 'NP', 'NP', 'PP')))
    with pytest.raises(ValueError):
        tree.apply_missing_node_flip(MissingNodeFlip((0,), 1, False, ('VP', 'NP', 'NP', 'PP')))

def test_prepare_flip_edits():
    tree = read_single_tree(COORD_TREE)
    edits = [('VP', 'NP', 'NP', 'PP'), ('VP', 'PP', 'PP', 'PP', True), ('VP', 'NP', 'NP', 'PP')]
    prepared = Tree.prepare_flip_edits(edits)
    assert isinstance(prepared, FlipEdits)
    assert prepared.removals == {('VP', 'NP', 'NP', 'PP'), ('VP', 'PP', 'PP', 'PP')}
    # the duplicate edit is only added once
    assert prepared.additions == {('VP', 'NP', 'PP'): [('VP', 'NP', 'NP', 'PP')]}
    assert tree.missing_node_flips(prepared) == tree.missing_node_flips(edits)
    assert len(tree.missing_node_flips(prepared)) == 1

def test_count_first_child_labels():
    tree = read_single_tree("(ROOT (S (NP (PRP I)) (VP (VBP eat) (ADJP (JJ fast) (RB today)))))")
    counts = tree.count_first_child_labels()
    # the root and the preterminals are not counted
    assert counts == {('S', 'NP'): 1, ('NP', 'PRP'): 1, ('VP', 'VBP'): 1, ('ADJP', 'JJ'): 1}
    tree.count_first_child_labels(counts)
    assert counts[('ADJP', 'JJ')] == 2

def test_relabel_flips():
    tree = read_single_tree("(ROOT (S (NP (PRP I)) (VP (VBP eat) (ADJP (JJ fast) (RB today)))))")
    relabels = {('ADJP', 'JJ'): ['VP', 'ADVP'], ('VP', 'VBP'): ['ADJP']}
    flips = tree.relabel_flips(relabels)
    assert flips == [RelabelFlip((0, 1), 'ADJP'), RelabelFlip((0, 1, 1), 'VP'), RelabelFlip((0, 1, 1), 'ADVP')]

    relabeled = tree.apply_relabel_flip(flips[1])
    assert relabeled == read_single_tree("(ROOT (S (NP (PRP I)) (VP (VBP eat) (VP (JJ fast) (RB today)))))")
    # the original is unchanged
    assert tree == read_single_tree("(ROOT (S (NP (PRP I)) (VP (VBP eat) (ADJP (JJ fast) (RB today)))))")
    # the relabeled node keeps its span
    tree.mark_spans()
    relabeled.mark_spans()
    assert (relabeled.follow_path((0, 1, 1)).start_index, relabeled.follow_path((0, 1, 1)).end_index) == (2, 4)

def test_relabel_root():
    tree = read_single_tree("(ROOT (S (NP (PRP I)) (VP (VBP eat))))")
    # the root is never a flip, even if it matches
    assert tree.relabel_flips({('ROOT', 'S'): ['FRAG']}) == []
    with pytest.raises(ValueError):
        tree.apply_relabel_flip(RelabelFlip((), 'FRAG'))
