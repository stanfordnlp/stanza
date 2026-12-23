"""
Tree datastructure
"""

from collections import deque, namedtuple, Counter
import copy
from enum import Enum
from io import StringIO
import itertools
import re
import warnings

from stanza.models.common.stanza_object import StanzaObject

# useful more for the "is" functionality than the time savings
CLOSE_PAREN = ')'
SPACE_SEPARATOR = ' '
OPEN_PAREN = '('

EMPTY_CHILDREN = ()

# used to split off the functional tags from various treebanks
# for example, the Icelandic treebank (which we don't currently
# incorporate) uses * to distinguish 'ADJP', 'ADJP*OC' but we treat
# those as the same
CONSTITUENT_SPLIT = re.compile("[-=#*]")

# These words occur in the VLSP dataset.
# The documentation claims there might be *O*, although those don't
# seem to exist in practice
WORDS_TO_PRUNE = ('*E*', '*T*', '*O*')

# A single node which can be removed from or added to a tree
#
# Flips are used to make corrupted versions of a tree which are wrong
# in exactly one place, in the way a parser is often wrong.  For
# example, flipping the NP in
#   (VP (VB eat) (NP (NP spaghetti) (PP with meatballs)))
# gives the wrong PP attachment
#   (VP (VB eat) (NP spaghetti) (PP with meatballs))
# and flipping that tree back adds the NP again.
# See Tree.missing_node_flips and Tree.apply_missing_node_flip
#
#   path: child indices from the root to the parent of the change
#   child_idx: for a removal, the index of the node to remove
#              for an addition, the index of the left of the two
#              children which go under the new node
#   remove: True to remove a node, False to add one
#   edit: the (parent, binary, left, right) labels which allowed this flip
MissingNodeFlip = namedtuple('MissingNodeFlip', ['path', 'child_idx', 'remove', 'edit'])

# The edits for missing_node_flips, arranged for lookups
#   removals: set of (parent, binary, left, right) which may be removed
#   additions: map from (parent, left, right) to the edits which may be added
FlipEdits = namedtuple('FlipEdits', ['removals', 'additions'])

# A single node whose label can be changed, making a tree with a label
# error in exactly one place
#   path: child indices from the root to the node
#   label: the new label
# See Tree.relabel_flips and Tree.apply_relabel_flip
RelabelFlip = namedtuple('RelabelFlip', ['path', 'label'])

class TreePrintMethod(Enum):
    """
    Describes a few options for printing trees.

    This probably doesn't need to be used directly.  See __format__
    """
    ONE_LINE          = 1  # (ROOT (S ...  ))
    LABELED_PARENS    = 2  # (_ROOT (_S ... )_S )_ROOT
    PRETTY            = 3  # multiple lines
    VLSP              = 4  # <s> (S ... ) </s>
    LATEX_TREE        = 5  # \Tree [.S [.NP ... ] ]


class Tree(StanzaObject):
    """
    A data structure to represent a parse tree
    """
    def __init__(self, label=None, children=None):
        if children is None:
            self.children = EMPTY_CHILDREN
        elif isinstance(children, Tree):
            self.children = (children,)
        else:
            self.children = tuple(children)

        self.label = label

    def is_leaf(self):
        return len(self.children) == 0

    def is_preterminal(self):
        return len(self.children) == 1 and len(self.children[0].children) == 0

    def yield_preterminals(self):
        """
        Yield the preterminals one at a time in order
        """
        if self.is_preterminal():
            yield self
            return

        if self.is_leaf():
            raise ValueError("Attempted to iterate preterminals on non-internal node")

        iterator = iter(self.children)
        node = next(iterator, None)
        while node is not None:
            if node.is_preterminal():
                yield node
            else:
                iterator = itertools.chain(node.children, iterator)
            node = next(iterator, None)

    def leaf_labels(self):
        """
        Get the labels of the leaves
        """
        if self.is_leaf():
            return [self.label]

        words = [x.children[0].label for x in self.yield_preterminals()]
        return words

    def __len__(self):
        return len(self.leaf_labels())

    def all_leaves_are_preterminals(self):
        """
        Returns True if all leaves are under preterminals, False otherwise
        """
        if self.is_leaf():
            return False

        if self.is_preterminal():
            return True

        return all(t.all_leaves_are_preterminals() for t in self.children)

    def pretty_print(self, normalize=None):
        """
        Print with newlines & indentation on each line

        Preterminals and nodes with all preterminal children go on their own line

        You can pass in your own normalize() function.  If you do,
        make sure the function updates the parens to be something
        other than () or the brackets will be broken
        """
        if normalize is None:
            normalize = lambda x: x.replace("(", "-LRB-").replace(")", "-RRB-")

        indent = 0
        with StringIO() as buf:
            stack = deque()
            stack.append(self)
            while len(stack) > 0:
                node = stack.pop()

                if node is CLOSE_PAREN:
                    # if we're trying to pretty print trees, pop all off close parens
                    # then write a newline
                    while node is CLOSE_PAREN:
                        indent -= 1
                        buf.write(CLOSE_PAREN)
                        if len(stack) == 0:
                            node = None
                            break
                        node = stack.pop()
                    buf.write("\n")
                    if node is None:
                        break
                    stack.append(node)
                elif node.is_preterminal():
                    buf.write("  " * indent)
                    buf.write("%s%s %s%s" % (OPEN_PAREN, normalize(node.label), normalize(node.children[0].label), CLOSE_PAREN))
                    if len(stack) == 0 or stack[-1] is not CLOSE_PAREN:
                        buf.write("\n")
                elif all(x.is_preterminal() for x in node.children):
                    buf.write("  " * indent)
                    buf.write("%s%s" % (OPEN_PAREN, normalize(node.label)))
                    for child in node.children:
                        buf.write(" %s%s %s%s" % (OPEN_PAREN, normalize(child.label), normalize(child.children[0].label), CLOSE_PAREN))
                    buf.write(CLOSE_PAREN)
                    if len(stack) == 0 or stack[-1] is not CLOSE_PAREN:
                        buf.write("\n")
                else:
                    buf.write("  " * indent)
                    buf.write("%s%s\n" % (OPEN_PAREN, normalize(node.label)))
                    stack.append(CLOSE_PAREN)
                    for child in reversed(node.children):
                        stack.append(child)
                    indent += 1

            buf.seek(0)
            return buf.read()

    def __format__(self, spec):
        """
        Turn the tree into a string representing the tree

        Note that this is not a recursive traversal
        Otherwise, a tree too deep might blow up the call stack

        There is a type specific format:
          O       -> one line PTB format, which is the default anyway
          L       -> open and close brackets are labeled, spaces in the tokens are replaced with _
          P       -> pretty print over multiple lines
          V       -> surround lines with <s>...</s>, don't print ROOT, and turn () into L/RBKT
          ?       -> spaces in the tokens are replaced with ? for any value of ? other than OLP
                     warning: this may be removed in the future
          ?{OLPV} -> specific format AND a custom space replacement
          Vi      -> add an ID to the <s> in the V format.  Also works with ?Vi
        """
        space_replacement = " "
        print_format = TreePrintMethod.ONE_LINE
        if spec == 'L':
            print_format = TreePrintMethod.LABELED_PARENS
            space_replacement = "_"
        elif spec and spec[-1] == 'L':
            print_format = TreePrintMethod.LABELED_PARENS
            space_replacement = spec[0]
        elif spec == 'O':
            print_format = TreePrintMethod.ONE_LINE
        elif spec and spec[-1] == 'O':
            print_format = TreePrintMethod.ONE_LINE
            space_replacement = spec[0]
        elif spec == 'P':
            print_format = TreePrintMethod.PRETTY
        elif spec and spec[-1] == 'P':
            print_format = TreePrintMethod.PRETTY
            space_replacement = spec[0]
        elif spec and spec[0] == 'V':
            print_format = TreePrintMethod.VLSP
            use_tree_id = spec[-1] == 'i'
        elif spec and len(spec) > 1 and spec[1] == 'V':
            print_format = TreePrintMethod.VLSP
            space_replacement = spec[0]
            use_tree_id = spec[-1] == 'i'
        elif spec == 'T':
            print_format = TreePrintMethod.LATEX_TREE
        elif spec and len(spec) > 1 and spec[1] == 'T':
            print_format = TreePrintMethod.LATEX_TREE
            space_replacement = spec[0]
        elif spec:
            space_replacement = spec[0]
            warnings.warn("Use of a custom replacement without a format specifier is deprecated.  Please use {}O instead".format(space_replacement), stacklevel=2)

        LRB = "LBKT" if print_format == TreePrintMethod.VLSP else "-LRB-"
        RRB = "RBKT" if print_format == TreePrintMethod.VLSP else "-RRB-"
        def normalize(text):
            return text.replace(" ", space_replacement).replace("(", LRB).replace(")", RRB)

        if print_format is TreePrintMethod.PRETTY:
            return self.pretty_print(normalize)

        with StringIO() as buf:
            stack = deque()
            if print_format == TreePrintMethod.VLSP:
                if use_tree_id:
                    buf.write("<s id={}>\n".format(self.tree_id))
                else:
                    buf.write("<s>\n")
                if len(self.children) == 0:
                    raise ValueError("Cannot print an empty tree with V format")
                elif len(self.children) > 1:
                    raise ValueError("Cannot print a tree with %d branches with V format" % len(self.children))
                stack.append(self.children[0])
            elif print_format == TreePrintMethod.LATEX_TREE:
                buf.write("\\Tree ")
                if len(self.children) == 0:
                    raise ValueError("Cannot print an empty tree with T format")
                elif len(self.children) == 1 and len(self.children[0].children) == 0:
                    buf.write("[.? ")
                    buf.write(normalize(self.children[0].label))
                    buf.write(" ]")
                elif self.label == 'ROOT':
                    stack.append(self.children[0])
                else:
                    stack.append(self)
            else:
                stack.append(self)
            while len(stack) > 0:
                node = stack.pop()

                if isinstance(node, str):
                    buf.write(node)
                    continue
                if len(node.children) == 0:
                    if node.label is not None:
                        buf.write(normalize(node.label))
                    continue

                if print_format is TreePrintMethod.LATEX_TREE:
                    if node.is_preterminal():
                        buf.write(normalize(node.children[0].label))
                        continue
                    buf.write("[.%s" % normalize(node.label))
                    stack.append(" ]")
                elif print_format is TreePrintMethod.ONE_LINE or print_format is TreePrintMethod.VLSP:
                    buf.write(OPEN_PAREN)
                    if node.label is not None:
                        buf.write(normalize(node.label))
                    stack.append(CLOSE_PAREN)
                elif print_format is TreePrintMethod.LABELED_PARENS:
                    buf.write("%s_%s" % (OPEN_PAREN, normalize(node.label)))
                    stack.append(CLOSE_PAREN + "_" + normalize(node.label))
                    stack.append(SPACE_SEPARATOR)

                for child in reversed(node.children):
                    stack.append(child)
                    stack.append(SPACE_SEPARATOR)
            if print_format == TreePrintMethod.VLSP:
                buf.write("\n</s>")
            buf.seek(0)
            return buf.read()

    def __repr__(self):
        return "{}".format(self)

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, Tree):
            return False
        if self.label != other.label:
            return False
        if len(self.children) != len(other.children):
            return False
        if any(c1 != c2 for c1, c2 in zip(self.children, other.children)):
            return False
        return True

    def depth(self):
        if not self.children:
            return 0
        return 1 + max(x.depth() for x in self.children)

    def visit_preorder(self, internal=None, preterminal=None, leaf=None):
        """
        Visit the tree in a preorder order

        Applies the given functions to each node.
        internal: if not None, applies this function to each non-leaf, non-preterminal node
        preterminal: if not None, applies this functiion to each preterminal
        leaf: if not None, applies this function to each leaf

        The functions should *not* destructively alter the trees.
        There is no attempt to interpret the results of calling these functions.
        Rather, you can use visit_preorder to collect stats on trees, etc.
        """
        if self.is_leaf():
            if leaf:
                leaf(self)
        elif self.is_preterminal():
            if preterminal:
                preterminal(self)
        else:
            if internal:
                internal(self)
        for child in self.children:
            child.visit_preorder(internal, preterminal, leaf)

    @staticmethod
    def get_unique_constituent_labels(trees):
        """
        Walks over all of the trees and gets all of the unique constituent names from the trees
        """
        if isinstance(trees, Tree):
            trees = [trees]
        constituents = Tree.get_constituent_counts(trees)
        return sorted(set(constituents.keys()))

    @staticmethod
    def get_constituent_counts(trees):
        """
        Walks over all of the trees and gets the count of the unique constituent names from the trees
        """
        if isinstance(trees, Tree):
            trees = [trees]

        constituents = Counter()
        for tree in trees:
            tree.visit_preorder(internal = lambda x: constituents.update([x.label]))
        return constituents

    @staticmethod
    def get_unique_tags(trees):
        """
        Walks over all of the trees and gets all of the unique tags from the trees
        """
        if isinstance(trees, Tree):
            trees = [trees]

        tags = set()
        for tree in trees:
            tree.visit_preorder(preterminal = lambda x: tags.add(x.label))
        return sorted(tags)

    @staticmethod
    def get_tag_counts(trees):
        """
        Walks over all of the trees and gets the count of the unique constituent names from the trees
        """
        if isinstance(trees, Tree):
            trees = [trees]

        tags = Counter()
        for tree in trees:
            tree.visit_preorder(preterminal = lambda x: tags.update([x.label]))
        return tags

    @staticmethod
    def get_unique_words(trees):
        """
        Walks over all of the trees and gets all of the unique words from the trees
        """
        if isinstance(trees, Tree):
            trees = [trees]

        words = set()
        for tree in trees:
            tree.visit_preorder(leaf = lambda x: words.add(x.label))
        return sorted(words)

    @staticmethod
    def get_common_words(trees, num_words):
        """
        Walks over all of the trees and gets the most frequently occurring words.
        """
        if num_words == 0:
            return set()

        if isinstance(trees, Tree):
            trees = [trees]

        words = Counter()
        for tree in trees:
            tree.visit_preorder(leaf = lambda x: words.update([x.label]))
        return sorted(x[0] for x in words.most_common()[:num_words])

    @staticmethod
    def get_rare_words(trees, threshold=0.05):
        """
        Walks over all of the trees and gets the least frequently occurring words.

        threshold: choose the bottom X percent
        """
        if isinstance(trees, Tree):
            trees = [trees]

        words = Counter()
        for tree in trees:
            tree.visit_preorder(leaf = lambda x: words.update([x.label]))
        threshold = max(int(len(words) * threshold), 1)
        return sorted(x[0] for x in words.most_common()[:-threshold-1:-1])

    @staticmethod
    def get_root_labels(trees):
        return sorted(set(x.label for x in trees))

    @staticmethod
    def get_compound_constituents(trees, separate_root=False):
        constituents = set()
        stack = deque()
        for tree in trees:
            if separate_root:
                constituents.add((tree.label,))
                for child in tree.children:
                    stack.append(child)
            else:
                stack.append(tree)
            while len(stack) > 0:
                node = stack.pop()
                if node.is_leaf() or node.is_preterminal():
                    continue
                labels = [node.label]
                while len(node.children) == 1 and not node.children[0].is_preterminal():
                    node = node.children[0]
                    labels.append(node.label)
                constituents.add(tuple(labels))
                for child in node.children:
                    stack.append(child)
        return sorted(constituents)

    # TODO: test different pattern
    def simplify_labels(self, pattern=CONSTITUENT_SPLIT):
        """
        Return a copy of the tree with the -=# removed

        Leaves the text of the leaves alone.
        """
        new_label = self.label
        # check len(new_label) just in case it's a tag of - or =
        if new_label and not self.is_leaf() and len(new_label) > 1 and new_label not in ('-LRB-', '-RRB-'):
            new_label = pattern.split(new_label)[0]
        new_children = [child.simplify_labels(pattern) for child in self.children]
        return Tree(new_label, new_children)

    def reverse(self):
        """
        Flip a tree backwards

        The intent is to train a parser backwards to see if the
        forward and backwards parsers can augment each other
        """
        if self.is_leaf():
            return Tree(self.label)

        new_children = [child.reverse() for child in reversed(self.children)]
        return Tree(self.label, new_children)

    def remap_constituent_labels(self, label_map):
        """
        Copies the tree with some labels replaced.

        Labels in the map are replaced with the mapped value.
        Labels not in the map are unchanged.
        """
        if self.is_leaf():
            return Tree(self.label)
        if self.is_preterminal():
            return Tree(self.label, Tree(self.children[0].label))
        new_label = label_map.get(self.label, self.label)
        return Tree(new_label, [child.remap_constituent_labels(label_map) for child in self.children])

    def remap_words(self, word_map):
        """
        Copies the tree with some labels replaced.

        Labels in the map are replaced with the mapped value.
        Labels not in the map are unchanged.
        """
        if self.is_leaf():
            new_label = word_map.get(self.label, self.label)
            return Tree(new_label)
        if self.is_preterminal():
            return Tree(self.label, self.children[0].remap_words(word_map))
        return Tree(self.label, [child.remap_words(word_map) for child in self.children])

    def replace_words(self, words):
        """
        Replace all leaf words with the words in the given list (or iterable)

        Returns a new tree
        """
        word_iterator = iter(words)
        def recursive_replace_words(subtree):
            if subtree.is_leaf():
                word = next(word_iterator, None)
                if word is None:
                    raise ValueError("Not enough words to replace all leaves")
                return Tree(word)
            return Tree(subtree.label, [recursive_replace_words(x) for x in subtree.children])

        new_tree = recursive_replace_words(self)
        if any(True for _ in word_iterator):
            raise ValueError("Too many words for the given tree")
        return new_tree


    def replace_tags(self, tags):
        if self.is_leaf():
            raise ValueError("Must call replace_tags with non-leaf")

        if isinstance(tags, Tree):
            tag_iterator = (x.label for x in tags.yield_preterminals())
        else:
            tag_iterator = iter(tags)

        new_tree = copy.deepcopy(self)
        queue = deque()
        queue.append(new_tree)
        while len(queue) > 0:
            next_node = queue.pop()
            if next_node.is_preterminal():
                try:
                    label = next(tag_iterator)
                except StopIteration:
                    raise ValueError("Not enough tags in sentence for given tree")
                next_node.label = label
            elif next_node.is_leaf():
                raise ValueError("Got a badly structured tree: {}".format(self))
            else:
                queue.extend(reversed(next_node.children))

        if any(True for _ in tag_iterator):
            raise ValueError("Too many tags for the given tree")

        return new_tree


    def prune_none(self):
        """
        Return a copy of the tree, eliminating all nodes which are in one of two categories:
            they are a preterminal -NONE-, such as appears in PTB
              *E* shows up in a VLSP dataset
            they have been pruned to 0 children by the recursive call
        """
        if self.is_leaf():
            return Tree(self.label)
        if self.is_preterminal():
            if self.label == '-NONE-' or self.children[0].label in WORDS_TO_PRUNE:
                return None
            return Tree(self.label, Tree(self.children[0].label))
        # must be internal node
        new_children = [child.prune_none() for child in self.children]
        new_children = [child for child in new_children if child is not None]
        if len(new_children) == 0:
            return None
        return Tree(self.label, new_children)

    def count_unary_depth(self):
        if self.is_preterminal() or self.is_leaf():
            return 0
        if len(self.children) == 1:
            t = self
            score = 0
            while not t.is_preterminal() and not t.is_leaf() and len(t.children) == 1:
                score = score + 1
                t = t.children[0]
            child_score = max(tc.count_unary_depth() for tc in t.children)
            score = max(score, child_score)
            return score
        score = max(t.count_unary_depth() for t in self.children)
        return score

    @staticmethod
    def write_treebank(trees, out_file, fmt="{}"):
        with open(out_file, "w", encoding="utf-8") as fout:
            for tree in trees:
                fout.write(fmt.format(tree))
                fout.write("\n")

    def mark_spans(self):
        """
        Mark each node with start_index and end_index, the span of words it covers

        end_index is exclusive, so a preterminal covering the first
        word has start_index 0 and end_index 1
        """
        self._mark_spans(0)

    def _mark_spans(self, start_index):
        self.start_index = start_index

        if len(self.children) == 0:
            self.end_index = start_index + 1
            return

        for child in self.children:
            child._mark_spans(start_index)
            start_index = child.end_index

        self.end_index = start_index

    @staticmethod
    def single_missing_node_errors(original, predicted):
        """
        Given the correct tree and the predicted tree, returns a list of single node missing / added errors.

        The return format will be:
          (outer label, missing/added label, left child label, right child label, T/F whether the node is supposed to be there)
        These tuples can be passed directly to missing_node_flips

        Operates by recursively going through both trees at the same time.
          If the span lengths of a pair of nodes are the same, it recurses on that pair of nodes.
          Otherwise, if two consecutive spans from one tree add up to one span of the other tree, this is a candidate.
          This candidate is accepted if the other tree's larger span is a node with exactly two children,
            matching the labels of the original tree's children, with the spans the same as well.
          Note that this does not guarantee the internal structure of those spans is the same.
        """
        original.mark_spans()
        predicted.mark_spans()

        def check_missing_error(separate_tree, combined_tree, separate_idx, combined_idx, should_nest):
            if separate_tree.label != combined_tree.label:
                return None
            combined_child = combined_tree.children[combined_idx]
            if len(combined_child.children) != 2:
                return None
            left = separate_tree.children[separate_idx]
            right = separate_tree.children[separate_idx+1]
            if (left.start_index == combined_child.children[0].start_index and
                left.end_index == combined_child.children[0].end_index and
                left.label == combined_child.children[0].label and
                right.start_index == combined_child.children[1].start_index and
                right.end_index == combined_child.children[1].end_index and
                right.label == combined_child.children[1].label):
                return (combined_tree.label, combined_child.label, left.label, right.label, should_nest)
            return None

        errors = []
        def missing_node_helper(original, predicted):
            if original.is_preterminal() or predicted.is_preterminal():
                return

            orig_idx = 0
            pred_idx = 0
            while orig_idx < len(original.children) and pred_idx < len(predicted.children):
                orig_child = original.children[orig_idx]
                pred_child = predicted.children[pred_idx]
                if orig_child.start_index < pred_child.start_index:
                    orig_idx += 1
                    continue
                if orig_child.start_index > pred_child.start_index:
                    pred_idx += 1
                    continue
                # the start indices are the same
                # if the end indices are also the same, can recurse
                if orig_child.end_index == pred_child.end_index:
                    missing_node_helper(orig_child, pred_child)
                    orig_idx += 1
                    pred_idx += 1
                    continue
                # otherwise, one of the end indices is lower.
                # there could potentially be an attachment error in that case
                attachment = None
                if orig_child.end_index < pred_child.end_index:
                    # the predicted tree has a node which the original does not
                    if orig_idx + 1 < len(original.children) and original.children[orig_idx+1].end_index == pred_child.end_index:
                        attachment = check_missing_error(original, predicted, orig_idx, pred_idx, False)
                else:
                    # the original tree has a node which the predicted tree does not
                    if pred_idx + 1 < len(predicted.children) and predicted.children[pred_idx+1].end_index == orig_child.end_index:
                        attachment = check_missing_error(predicted, original, pred_idx, orig_idx, True)
                orig_idx += 1
                pred_idx += 1
                if attachment:
                    errors.append(attachment)

        missing_node_helper(original, predicted)
        return errors

    def count_binary_nodes(self, counts=None):
        """
        Count the (parent, binary, left, right) labels of each node with exactly two children

        Preterminals are not counted as binary nodes, but they can be
        the left or right child.  The root is not counted, as it has no parent.

        The keys of the result can be used as the edits for missing_node_flips
        """
        if counts is None:
            counts = Counter()
        if self.is_leaf() or self.is_preterminal():
            return counts
        for child in self.children:
            if len(child.children) == 2 and not child.is_preterminal():
                counts[(self.label, child.label, child.children[0].label, child.children[1].label)] += 1
            child.count_binary_nodes(counts)
        return counts

    @staticmethod
    def prepare_flip_edits(edits):
        """
        Arrange the edits for missing_node_flips

        Calling this once is faster than passing the same list of
        edits to missing_node_flips for each tree of a treebank.
        See missing_node_flips for the format of the edits.
        """
        removals = set()
        additions = {}
        for edit in edits:
            key = tuple(edit[:4])
            if len(edit) == 4 or edit[4]:
                removals.add(key)
            if (len(edit) == 4 or not edit[4]) and key not in additions.get((key[0], key[2], key[3]), ()):
                additions.setdefault((key[0], key[2], key[3]), []).append(key)
        return FlipEdits(removals, additions)

    def missing_node_flips(self, edits):
        """
        Return a list of MissingNodeFlip, each a place where one node could be removed or added

        The purpose is to find all the ways to make a tree which is
        wrong in exactly one place, such as a different PP attachment,
        for use as a negative example in training.  Not every node can
        be removed or added, though, or most of the corrupted trees
        would look nothing like an error a parser would make.  The
        edits list the kinds of changes which are allowed, as label
        patterns.  For example, the edit
          (VP, NP, NP, PP)
        allows removing an NP with exactly two children, an NP and a
        PP, from under a VP:
          (VP (VB eat) (NP (NP spaghetti) (PP with meatballs)))
          -> (VP (VB eat) (NP spaghetti) (PP with meatballs))
        It also allows the reverse, adding an NP over an adjacent NP
        and PP under a VP.  The edits might come from count_binary_nodes
        on a treebank, which allows the binary nodes the treebank
        actually has, or from single_missing_node_errors, which allows
        the errors a parser actually made.

        This only finds the places where the edits apply.  The tree
        itself is not changed.  Pass one of the results to
        apply_missing_node_flip to make the corrupted tree.

        Edits should be of the form
          (parent, binary, left, right)
        which allows both removing and adding the binary node, or
          (parent, binary, left, right, should_nest)
        as returned by single_missing_node_errors(gold, predicted),
        in which case a flip of this tree reproduces the error:
        should_nest == True means the node was missing, so only
        removing it is allowed, and should_nest == False means the
        node was added, so only adding it is allowed.
        The edits can also be the result of prepare_flip_edits.

        A removal flip is a child with exactly two children, matching
        binary, left, and right, under a node with label parent.

        An addition flip is two adjacent children labeled left and
        right under a node labeled parent.  Additions are only allowed
        if the parent has at least three children, so that the parent
        still has at least two children after the flip.

        As the flip happens under the parent, the parent covers the
        same span with the same label in both trees, so it is the
        smallest constituent which contains the change.
        """
        if not isinstance(edits, FlipEdits):
            edits = Tree.prepare_flip_edits(edits)
        removals, additions = edits

        flips = []
        def helper(node, path):
            if node.is_leaf() or node.is_preterminal():
                return
            for child_idx, child in enumerate(node.children):
                if len(child.children) == 2 and not child.is_preterminal():
                    key = (node.label, child.label, child.children[0].label, child.children[1].label)
                    if key in removals:
                        flips.append(MissingNodeFlip(path, child_idx, True, key))
            if len(node.children) >= 3:
                for child_idx in range(len(node.children) - 1):
                    key = (node.label, node.children[child_idx].label, node.children[child_idx+1].label)
                    for edit in additions.get(key, ()):
                        flips.append(MissingNodeFlip(path, child_idx, False, edit))
            for child_idx, child in enumerate(node.children):
                helper(child, path + (child_idx,))

        helper(self, ())
        return flips

    def follow_path(self, path):
        """
        Return the node reached by following the child indices in path
        """
        node = self
        for child_idx in path:
            node = node.children[child_idx]
        return node

    def apply_missing_node_flip(self, flip):
        """
        Return a new tree with the given MissingNodeFlip applied

        The original tree is not changed.  Nodes are not shared between the two trees.
        """
        def copy_tree(node):
            if node.is_leaf():
                return Tree(node.label)
            return Tree(node.label, [copy_tree(child) for child in node.children])

        def helper(node, depth):
            if depth < len(flip.path):
                child_idx = flip.path[depth]
                children = [copy_tree(child) if idx != child_idx else helper(child, depth+1)
                            for idx, child in enumerate(node.children)]
                return Tree(node.label, children)

            parent_label, binary_label, left_label, right_label = flip.edit
            if node.label != parent_label:
                raise ValueError("Flip expected parent %s but found %s" % (parent_label, node.label))
            children = [copy_tree(child) for child in node.children]
            if flip.remove:
                removed = children[flip.child_idx]
                if (removed.label != binary_label or len(removed.children) != 2 or
                    removed.children[0].label != left_label or removed.children[1].label != right_label):
                    raise ValueError("Flip expected to remove (%s %s %s) but found %s" % (binary_label, left_label, right_label, removed))
                children = children[:flip.child_idx] + list(removed.children) + children[flip.child_idx+1:]
            else:
                left = children[flip.child_idx]
                right = children[flip.child_idx+1]
                if left.label != left_label or right.label != right_label:
                    raise ValueError("Flip expected to add %s over %s %s but found %s %s" % (binary_label, left_label, right_label, left.label, right.label))
                children = children[:flip.child_idx] + [Tree(binary_label, [left, right])] + children[flip.child_idx+2:]
            return Tree(node.label, children)

        return helper(self, 0)

    def count_first_child_labels(self, counts=None):
        """
        Count the (label, first child label) of each node, other than the root and the preterminals

        In the IN_ORDER transition scheme, a node's label is chosen
        right after its first child is built, so these counts say which
        labels the parser chooses between after a given first child.
        """
        if counts is None:
            counts = Counter()
        def helper(node, is_root):
            if node.is_leaf() or node.is_preterminal():
                return
            if not is_root:
                counts[(node.label, node.children[0].label)] += 1
            for child in node.children:
                helper(child, False)
        helper(self, True)
        return counts

    def relabel_flips(self, relabels):
        """
        Return a list of RelabelFlip, each a node whose label could be changed

        relabels maps (label, first child label) to the labels which
        that node could be changed to.  Each node other than the root
        and the preterminals is looked up, and there is one flip for
        each label it could be changed to.

        This only finds the flips.  The tree itself is not changed.
        Pass one of the results to apply_relabel_flip to make the
        relabeled tree.
        """
        flips = []
        def helper(node, path):
            if node.is_leaf() or node.is_preterminal():
                return
            if path:
                for label in relabels.get((node.label, node.children[0].label), ()):
                    flips.append(RelabelFlip(path, label))
            for child_idx, child in enumerate(node.children):
                helper(child, path + (child_idx,))
        helper(self, ())
        return flips

    def apply_relabel_flip(self, flip):
        """
        Return a new tree with the node at flip.path relabeled to flip.label

        The original tree is not changed.  Nodes are not shared between the two trees.
        """
        def helper(node, path):
            # path is the rest of flip.path below this node, or None if this node is not on it
            if node.is_leaf():
                return Tree(node.label)
            label = flip.label if path is not None and len(path) == 0 else node.label
            children = [helper(child, path[1:] if path and idx == path[0] else None)
                        for idx, child in enumerate(node.children)]
            return Tree(label, children)
        if len(flip.path) == 0:
            raise ValueError("Cannot relabel the root of a tree")
        return helper(self, flip.path)
