"""
Build a transition sequence from parse trees.

Supports multiple transition schemes - TOP_DOWN and variants, IN_ORDER
"""

import functools
import logging

from stanza.models.common import utils
from stanza.models.constituency.parse_transitions import Shift, CompoundUnary, OpenConstituent, CloseConstituent, TransitionScheme, Finalize
from stanza.models.constituency.parse_tree import Tree
from stanza.models.constituency.tree_reader import read_trees
from stanza.utils.get_tqdm import get_tqdm

tqdm = get_tqdm()

logger = logging.getLogger('stanza.constituency.trainer')

# Transitions cannot be changed once they are created, so the sequences can share them.
# There are only a few different transitions in a treebank, but millions of uses of them
SHIFT = Shift()
CLOSE = CloseConstituent()

@functools.lru_cache(maxsize=10000)
def open_constituent(*labels):
    return OpenConstituent(*labels)

@functools.lru_cache(maxsize=10000)
def compound_unary(*labels):
    return CompoundUnary(*labels)

@functools.lru_cache(maxsize=10000)
def finalize(*labels):
    return Finalize(*labels)

def yield_top_down_sequence(tree, transition_scheme=TransitionScheme.TOP_DOWN_UNARY):
    """
    For tree (X A B C D), yield Open(X) A B C D Close

    The details are in how to treat unary transitions
    Three possibilities handled by this method:
      TOP_DOWN_UNARY:    (Y (X ...)) -> Open(X) ... Close Unary(Y)
      TOP_DOWN_COMPOUND: (Y (X ...)) -> Open(Y, X) ... Close
      TOP_DOWN:          (Y (X ...)) -> Open(Y) Open(X) ... Close Close
    """
    # the stack has the trees left to process and the transitions which come after them
    # it is used instead of recursion so that a very deep tree does not blow up the call stack
    stack = [tree]
    while len(stack) > 0:
        node = stack.pop()
        if not isinstance(node, Tree):
            yield node
            continue

        if node.is_preterminal():
            yield SHIFT
            continue

        if node.is_leaf():
            continue

        if transition_scheme is TransitionScheme.TOP_DOWN_UNARY and len(node.children) == 1:
            labels = []
            while not node.is_preterminal() and len(node.children) == 1:
                labels.append(node.label)
                node = node.children[0]
            stack.append(compound_unary(*labels))
            stack.append(node)
            continue

        labels = [node.label]
        if transition_scheme is TransitionScheme.TOP_DOWN_COMPOUND:
            while len(node.children) == 1 and not node.children[0].is_preterminal():
                node = node.children[0]
                labels.append(node.label)
        yield open_constituent(*labels)
        stack.append(CLOSE)
        stack.extend(reversed(node.children))

def yield_in_order_sequence(tree):
    """
    For tree (X A B C D), yield A Open(X) B C D Close
    """
    stack = [tree]
    while len(stack) > 0:
        node = stack.pop()
        if not isinstance(node, Tree):
            yield node
        elif node.is_preterminal():
            yield SHIFT
        elif not node.is_leaf():
            stack.append(CLOSE)
            stack.extend(reversed(node.children[1:]))
            stack.append(open_constituent(node.label))
            stack.append(node.children[0])


def yield_in_order_compound_sequence(tree, transition_scheme):
    if len(tree.children) == 0:
        raise ValueError("Cannot build {} on an empty tree".format(transition_scheme))
    if len(tree.children) != 1:
        raise ValueError("Cannot build {} with a tree that has two top level nodes: {}".format(transition_scheme, tree))

    stack = [tree.children[0]]
    while len(stack) > 0:
        node = stack.pop()
        if not isinstance(node, Tree):
            yield node
            continue

        if node.is_leaf():
            continue

        labels = []
        while len(node.children) == 1 and not node.is_preterminal():
            labels.append(node.label)
            node = node.children[0]

        if node.is_preterminal():
            yield SHIFT
            if len(labels) > 0:
                yield compound_unary(*labels)
            continue

        if transition_scheme is TransitionScheme.IN_ORDER_UNARY:
            if len(labels) > 0:
                stack.append(compound_unary(*labels))
            open_transition = open_constituent(node.label)
        else:
            open_transition = open_constituent(*labels, node.label)

        stack.append(CLOSE)
        stack.extend(reversed(node.children[1:]))
        stack.append(open_transition)
        stack.append(node.children[0])

    yield finalize(tree.label)

def build_sequence(tree, transition_scheme=TransitionScheme.TOP_DOWN_UNARY):
    """
    Turn a single tree into a list of transitions based on the TransitionScheme
    """
    if transition_scheme is TransitionScheme.IN_ORDER:
        return list(yield_in_order_sequence(tree))
    elif (transition_scheme is TransitionScheme.IN_ORDER_COMPOUND or
          transition_scheme is TransitionScheme.IN_ORDER_UNARY):
        return list(yield_in_order_compound_sequence(tree, transition_scheme))
    else:
        return list(yield_top_down_sequence(tree, transition_scheme))

def build_treebank(trees, transition_scheme=TransitionScheme.TOP_DOWN_UNARY, reverse=False):
    """
    Turn each of the trees in the treebank into a list of transitions based on the TransitionScheme
    """
    if reverse:
        return [build_sequence(tree.reverse(), transition_scheme) for tree in trees]
    else:
        return [build_sequence(tree, transition_scheme) for tree in trees]

def all_transitions(transition_lists):
    """
    Given a list of transition lists, combine them all into a list of unique transitions.
    """
    transitions = set()
    for trans_list in transition_lists:
        transitions.update(trans_list)
    return sorted(transitions)

def convert_trees_to_sequences(trees, treebank_name, transition_scheme, reverse=False):
    """
    Wrap both build_treebank and all_transitions, possibly with a tqdm

    Converts trees to a list of sequences, then returns the list of known transitions
    """
    if len(trees) == 0:
        return [], []
    logger.info("Building %s transition sequences", treebank_name)
    if logger.getEffectiveLevel() <= logging.INFO:
        trees = tqdm(trees)
    sequences = build_treebank(trees, transition_scheme, reverse)
    transitions = all_transitions(sequences)
    return sequences, transitions

def main():
    """
    Convert a sample tree and print its transitions
    """
    text="( (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))"
    #text = "(WP Who)"

    tree = read_trees(text)[0]

    print(tree)
    transitions = build_sequence(tree)
    print(transitions)

if __name__ == '__main__':
    main()
