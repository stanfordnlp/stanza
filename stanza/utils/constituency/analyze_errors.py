"""
Break down the errors a constituency parser makes on a treebank

The question this answers is which kinds of errors cost the most F1,
so that an experiment can target those errors.  For example, the
contrastive loss (--contrastive_weight) corrupts trees by removing or
adding a single binary node, which only helps if errors of that kind
are a large part of what the parser gets wrong.

How to run it
-------------

1. Write the predicted trees of a trained model on the dev set.

   run_constituency.py with --score_dev runs only the dev step for a
   model which is already trained.  Give it the same flags as the
   training run, so that the save_name expands to the same model, and
   add --predict_dir and --predict_file.  --force and --epochs do
   nothing when scoring, so they can be left out:

     python3 stanza/utils/training/run_constituency.py id_icon --use_bert --use_peft --stage1_bert_finetune \\
         --save_name id.{contrastive}.{seed}.pt --seed 1001 \\
         --max_label_composition film --contrastive_relabel_weight 1.0 --contrastive_margin 0.0 \\
         --score_dev --predict_dir predictions --predict_file id_icon_dev.rel1m0c5.1001

   That loads saved_models/constituency/id.rel1m0c5.1001.pt and writes
   two files with the trees in the same order:
     predictions/id_icon_dev.rel1m0c5.1001.pred.mrg   the predicted trees
     predictions/id_icon_dev.rel1m0c5.1001.orig.mrg   the gold trees
   If either file already exists, neither is written, and the log says
   "Cowardly refusing to overwrite", so delete them to score again.

   constituency_parser.py can do the same directly, given the model and
   the dev file:

     python3 -m stanza.models.constituency_parser --mode predict --eval_file data/constituency/id_icon_dev.mrg \\
         --save_name saved_models/constituency/id.rel1m0c5.1001.pt \\
         --predict_dir predictions --predict_file id_icon_dev.rel1m0c5.1001

2. Break down the errors:

     python3 -m stanza.utils.constituency.analyze_errors \\
         predictions/id_icon_dev.rel1m0c5.1001.orig.mrg predictions/id_icon_dev.rel1m0c5.1001.pred.mrg

   The first file is the gold trees, and the rest are predicted trees.

Several models at once
----------------------

The error counts of a single model are noisy, so to compare two
settings it is better to total the errors of every seed of each.  Score
each seed, then give all the predicted files to one run of the script:

  for seed in {1001..1005}; do
    python3 stanza/utils/training/run_constituency.py id_icon --use_bert --use_peft --stage1_bert_finetune \\
        --save_name id.{contrastive}.{seed}.pt --seed $seed \\
        --max_label_composition film --contrastive_relabel_weight 1.0 --contrastive_margin 0.0 \\
        --score_dev --predict_dir predictions --predict_file id_icon_dev.rel1m0c5.$seed
  done

  python3 -m stanza.utils.constituency.analyze_errors \\
      predictions/id_icon_dev.rel1m0c5.1001.orig.mrg predictions/id_icon_dev.rel1m0c5.*.pred.mrg

Every predicted file is compared to the same gold trees.  The .orig.mrg
of each seed has the same gold trees, so any one of them will do.
First comes a table with the F1 and the missing brackets of each
category for each predicted file, which shows the spread between the
seeds.  All of the counts after that are totals over all the files.
Run the script once for each setting, such as film alone and film with
the relabel loss, and compare the totals.

Comparing the embeddings
------------------------

With --model and --train_file, the script also loads one model and
measures how similar its composed gold and corrupted constituents are,
as described below:

  python3 -m stanza.utils.constituency.analyze_errors \\
      predictions/id_icon_dev.rel1m0c5.1001.orig.mrg predictions/id_icon_dev.rel1m0c5.1001.pred.mrg \\
      --model saved_models/constituency/id.rel1m0c5.1001.pt --train_file data/constituency/id_icon_train.mrg

The model uses the pretrain and charlm files saved with it.  If those
are somewhere else on this machine, use --wordvec_pretrain_file,
--charlm_forward_file, and --charlm_backward_file.  With several
predicted files, the error flips come from all of them, but the cosines
are of the one model given.

Examples of the errors
----------------------

Add --examples_file errors.md to write a few random examples of each
kind of error, with the gold and predicted trees, to errors.md.
--num_examples sets how many of each kind, 5 by default.  With several
predicted files, each example names the file it came from.

What it reports
---------------

Each bracket in only one of the two trees is put in the first of these
categories which fits:

  label:       the other tree has an unmatched bracket over the same
               span, with a different label
  unary:       the other tree has the same span, but a unary chain
               there has a node more or less
  crossing:    the bracket crosses a bracket of the other tree
  single node: a missing or extra node with exactly two children, which
               is the kind of error the contrastive loss flips.  The
               other tree has the same parent, with the same two
               children next to each other directly under it
  other:       anything else, such as a flatter or deeper structure
               which does not cross the other tree

The brackets are labeled spans of the internal nodes, not counting the
root of each tree or the preterminals.  This is close to EvalB, but
not the same, as EvalB has its own rules for punctuation and some
labels, so the F1 here will differ a little from the official score.

The first error of each tree in the IN_ORDER transition sequence is
also counted, using error_analysis_in_order.  As many first errors are
UNKNOWN to that analysis, the first transitions which differ are also
counted by kind, such as closing a constituent too early or opening a
constituent the gold tree does not have.

With --model, the script also loads the parser and measures how
similar the composed embeddings of the gold and the corrupted
constituents are, for two sets of flips applied to the gold trees:
the binary node patterns of the training trees (--train_file), as
used by the contrastive loss, and the single node errors found in the
predicted trees.  If the model's composition uses the label, such as
with --max_label_composition film, it also compares gold nodes with
relabeled versions of them, for the relabelings of the training trees
which the relabel contrastive loss uses, and for the label errors found
in the predicted trees.  The model composes the trees with the tags of the
gold trees, which may differ from the tags it was trained with if
the training used retagging.

The output is markdown tables, for pasting into an issue or notes.

The predicted trees from --mode predict have the tags which the parser
used, which may come from a retagger with a different tagset than the
gold trees.  Then the tag accuracy means nothing, and the report says
so.  The first word tags of the label errors are still useful, as they
show which tags the parser saw.
"""

import argparse
from collections import Counter, defaultdict, namedtuple
import logging
import random

import numpy as np
import torch

from stanza.models.common.foundation_cache import FoundationCache
from stanza.models.constituency import error_analysis_in_order
from stanza.models.constituency import parser_training
from stanza.models.constituency import tree_reader
from stanza.models.constituency.parse_transitions import Shift, TransitionScheme
from stanza.models.constituency.parse_tree import Tree
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.trainer import Trainer

logger = logging.getLogger('stanza.constituency.analyze_errors')

CATEGORIES = ("label", "unary", "crossing", "single node", "other")

# a node of a tree, along with its parent, for one of the brackets being compared
Bracket = namedtuple('Bracket', ['node', 'parent'])

class ErrorStats:
    """
    Counts of the brackets and errors over a whole treebank

    missing are brackets in the gold trees but not the predicted trees,
    extra are brackets in the predicted trees but not the gold trees
    """
    def __init__(self):
        self.gold_brackets = 0
        self.pred_brackets = 0
        self.matched_brackets = 0
        self.tags = 0
        self.tags_correct = 0
        self.trees = 0
        self.trees_correct = 0
        self.categories = {"missing": Counter(), "extra": Counter()}
        # for each side and category, the labels of the brackets
        self.labels = {"missing": defaultdict(Counter), "extra": defaultdict(Counter)}
        # (gold label, predicted label) for each label error
        self.label_errors = Counter()
        # for each (gold label, predicted label), the gold and predicted tags of the first word
        self.label_error_tags = defaultdict(Counter)
        # (gold label, first child label, last child label, predicted label) of each label error,
        # for relabeling gold trees the same way in either direction
        self.label_error_relabels = Counter()
        self.gold_tagset = set()
        self.pred_tags_in_gold_tagset = 0
        # (parent, binary, left, right, should_nest) for each single node error
        # should_nest is True if the node was missing, the same as single_missing_node_errors
        self.single_nodes = Counter()
        self.first_errors = Counter()
        # the kind of the first divergence of each tree with an error,
        # its labels, and how many of each were UNKNOWN first errors
        self.divergences = Counter()
        self.divergence_labels = defaultdict(Counter)
        self.unknown_divergences = Counter()

    def f1(self):
        precision = self.matched_brackets / self.pred_brackets if self.pred_brackets else 0.0
        recall = self.matched_brackets / self.gold_brackets if self.gold_brackets else 0.0
        return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    def merge(self, other):
        """
        Add the counts of other to these counts
        """
        for key, value in vars(other).items():
            mine = getattr(self, key)
            if isinstance(value, int):
                setattr(self, key, mine + value)
            elif isinstance(value, set):
                mine.update(value)
            else:
                merge_counts(mine, value)

def merge_counts(mine, theirs):
    """
    Add a Counter, or a dict of Counters to any depth, into another of the same shape
    """
    if isinstance(theirs, Counter):
        mine.update(theirs)
        return
    for key, value in theirs.items():
        if key not in mine:
            mine[key] = Counter() if isinstance(value, Counter) else defaultdict(Counter)
        merge_counts(mine[key], value)

def collect_brackets(tree):
    """
    Return the Bracket of each internal node of a tree, except the root and the preterminals

    The tree has to be marked with mark_spans first
    """
    brackets = []
    def helper(node, parent):
        if node.is_leaf() or node.is_preterminal():
            return
        if parent is not None:
            brackets.append(Bracket(node, parent))
        for child in node.children:
            helper(child, node)
    helper(tree, None)
    return brackets

def index_nodes(tree):
    """
    Map (start, end, label) to the internal nodes of a tree, including the root

    The tree has to be marked with mark_spans first
    """
    index = defaultdict(list)
    def helper(node):
        if node.is_leaf() or node.is_preterminal():
            return
        index[(node.start_index, node.end_index, node.label)].append(node)
        for child in node.children:
            helper(child)
    helper(tree)
    return index

def span(node):
    return (node.start_index, node.end_index)

def crosses(first, second):
    """
    Whether two (start, end) spans overlap without one containing the other
    """
    return ((first[0] < second[0] < first[1] < second[1]) or
            (second[0] < first[0] < second[1] < first[1]))

def same_child(first, second):
    """
    Whether two nodes in different trees cover the same span with the same label

    Preterminals only need the same span, as the predicted tags may come from a different tagger
    """
    if span(first) != span(second):
        return False
    if first.is_preterminal() and second.is_preterminal():
        return True
    return first.label == second.label

def single_node_pattern(bracket, other_index, is_missing):
    """
    If bracket is a single node missing from, or added to, the other tree, return its pattern

    The pattern is (parent, binary, left, right, should_nest), with the
    left and right labels from the gold tree, so that it can be passed
    to Tree.missing_node_flips to flip a gold tree the same way.

    bracket is from one tree, other_index is index_nodes of the other tree.
    The node has exactly two children, and the other tree has a node
    with the same span and label as the parent, with the two children
    next to each other directly under it.
    """
    node, parent = bracket
    if len(node.children) != 2:
        return None
    left, right = node.children
    for other_parent in other_index.get((parent.start_index, parent.end_index, parent.label), ()):
        for other_left, other_right in zip(other_parent.children[:-1], other_parent.children[1:]):
            if same_child(left, other_left) and same_child(right, other_right):
                if is_missing:
                    return (parent.label, node.label, left.label, right.label, True)
                return (parent.label, node.label, other_left.label, other_right.label, False)
    return None

def unmatched_brackets(brackets, other_brackets):
    """
    Return the brackets whose (label, start, end) is not matched in other_brackets, counting duplicates
    """
    other_counts = Counter((x.node.label,) + span(x.node) for x in other_brackets)
    unmatched = []
    for bracket in brackets:
        key = (bracket.node.label,) + span(bracket.node)
        if other_counts[key] > 0:
            other_counts[key] -= 1
        else:
            unmatched.append(bracket)
    return unmatched

class ExampleCollector:
    """
    Keeps up to num_examples random examples of each kind of error

    Uses reservoir sampling, so the examples are spread over the whole
    treebank rather than taken from its start.
    """
    def __init__(self, num_examples, rng):
        self.num_examples = num_examples
        self.rng = rng
        self.seen = Counter()
        self.examples = defaultdict(list)

    def add(self, key, example):
        self.seen[key] += 1
        examples = self.examples[key]
        if len(examples) < self.num_examples:
            examples.append(example)
        else:
            idx = self.rng.randrange(self.seen[key])
            if idx < self.num_examples:
                examples[idx] = example

# an example of a bracket error: the tree it is in, the label and span
# of the bracket, and which of the predicted files the tree is from
BracketExample = namedtuple('BracketExample', ['tree_idx', 'label', 'start', 'end', 'pred_idx'], defaults=[0])
# an example of a first divergence: the tree it is in, the FirstDivergence,
# and which of the predicted files the tree is from
DivergenceExample = namedtuple('DivergenceExample', ['tree_idx', 'divergence', 'pred_idx'], defaults=[0])

def analyze_pair(gold, pred, stats, tree_idx=None, examples=None, pred_idx=0):
    """
    Add the brackets and errors of one gold and predicted tree to stats

    If examples is an ExampleCollector, the errors are also added to it
    as examples, using tree_idx and pred_idx to refer to the trees
    """
    gold_tags = [x.label for x in gold.yield_preterminals()]
    pred_tags = [x.label for x in pred.yield_preterminals()]
    if gold.leaf_labels() != pred.leaf_labels():
        raise ValueError("Gold and predicted trees have different words:\n{}\n{}".format(gold, pred))
    stats.trees += 1
    stats.tags += len(gold_tags)
    stats.tags_correct += sum(x == y for x, y in zip(gold_tags, pred_tags))
    stats.gold_tagset.update(gold_tags)

    gold.mark_spans()
    pred.mark_spans()
    gold_brackets = collect_brackets(gold)
    pred_brackets = collect_brackets(pred)
    stats.gold_brackets += len(gold_brackets)
    stats.pred_brackets += len(pred_brackets)

    missing = unmatched_brackets(gold_brackets, pred_brackets)
    extra = unmatched_brackets(pred_brackets, gold_brackets)
    stats.matched_brackets += len(gold_brackets) - len(missing)
    if len(missing) == 0 and len(extra) == 0:
        stats.trees_correct += 1

    try:
        first_error = error_analysis_in_order.analyze_tree(gold, pred).name
    except (IndexError, ValueError):
        # the first error analysis has some cases it cannot handle
        first_error = "ANALYSIS FAILED"
    stats.first_errors[first_error] += 1

    divergence = error_analysis_in_order.first_divergence(gold, pred)
    if divergence is not None:
        stats.divergences[divergence.kind.name] += 1
        stats.divergence_labels[divergence.kind.name][divergence.label] += 1
        if first_error == "UNKNOWN":
            stats.unknown_divergences[divergence.kind.name] += 1
        if examples is not None:
            examples.add(("divergence", divergence.kind.name), DivergenceExample(tree_idx, divergence, pred_idx))

    # brackets over the same span with different labels are label errors
    missing_by_span = defaultdict(list)
    for bracket in missing:
        missing_by_span[span(bracket.node)].append(bracket)
    extra_by_span = defaultdict(list)
    for bracket in extra:
        extra_by_span[span(bracket.node)].append(bracket)
    label_matched = set()
    for bracket_span, missing_brackets in missing_by_span.items():
        for gold_bracket, pred_bracket in zip(missing_brackets, extra_by_span.get(bracket_span, ())):
            stats.label_errors[(gold_bracket.node.label, pred_bracket.node.label)] += 1
            first_word = gold_bracket.node.start_index
            gold_children = gold_bracket.node.children
            stats.label_error_relabels[(gold_bracket.node.label, gold_children[0].label, gold_children[-1].label, pred_bracket.node.label)] += 1
            stats.label_error_tags[(gold_bracket.node.label, pred_bracket.node.label)]["%s/%s" % (gold_tags[first_word], pred_tags[first_word])] += 1
            label_matched.add(id(gold_bracket.node))
            label_matched.add(id(pred_bracket.node))

    gold_spans = set(span(x.node) for x in gold_brackets) | {span(gold)}
    pred_spans = set(span(x.node) for x in pred_brackets) | {span(pred)}
    gold_index = index_nodes(gold)
    pred_index = index_nodes(pred)

    def categorize(bracket, other_spans, other_index, is_missing):
        if id(bracket.node) in label_matched:
            return "label"
        bracket_span = span(bracket.node)
        if bracket_span in other_spans:
            return "unary"
        if any(crosses(bracket_span, other_span) for other_span in other_spans):
            return "crossing"
        pattern = single_node_pattern(bracket, other_index, is_missing)
        if pattern is not None:
            stats.single_nodes[pattern] += 1
            return "single node"
        return "other"

    for side, brackets, other_spans, other_index in (("missing", missing, pred_spans, pred_index),
                                                     ("extra", extra, gold_spans, gold_index)):
        for bracket in brackets:
            category = categorize(bracket, other_spans, other_index, side == "missing")
            stats.categories[side][category] += 1
            stats.labels[side][category][bracket.node.label] += 1
            if examples is not None:
                examples.add((side, category), BracketExample(tree_idx, bracket.node.label, bracket.node.start_index, bracket.node.end_index, pred_idx))

def analyze_treebank(gold_trees, pred_trees, examples=None, pred_idx=0):
    """
    Return the ErrorStats of one set of predicted trees against the gold trees

    pred_idx says which predicted file the trees came from, for the examples
    """
    if len(gold_trees) != len(pred_trees):
        raise ValueError("Got %d gold trees and %d predicted trees" % (len(gold_trees), len(pred_trees)))
    stats = ErrorStats()
    for tree_idx, (gold, pred) in enumerate(zip(gold_trees, pred_trees)):
        analyze_pair(gold, pred, stats, tree_idx, examples, pred_idx)
    # this needs the whole gold tagset
    for pred in pred_trees:
        stats.pred_tags_in_gold_tagset += sum(x.label in stats.gold_tagset for x in pred.yield_preterminals())
    return stats

def mirror_edit(edit):
    """
    The same edit for a reversed tree, with left and right swapped
    """
    return (edit[0], edit[1], edit[3], edit[2]) + tuple(edit[4:])

def usable_edits(model, edits):
    """
    Keep the edits the contrastive loss would also keep: no root parents, binary labels the model knows
    """
    return [edit for edit in edits
            if edit[0] not in model.root_labels and (edit[1],) in model.constituent_open_map]

def flip_cosines(model, trees, edits, max_flips_per_tree, batch_size, rng):
    """
    Return the cosine between the gold and corrupted constituent for flips of each tree

    For each tree, up to max_flips_per_tree of the flips which edits
    allow are used, chosen at random.  The trees and edits have to be in
    the orientation of the model, so reversed if the model is reversed.
    The constituents are composed the same way as in contrastive_loss,
    but with the dropout turned off.
    """
    items = []
    for tree in trees:
        flips = tree.missing_node_flips(edits)
        if len(flips) > max_flips_per_tree:
            flips = rng.sample(flips, max_flips_per_tree)
        items.extend((tree, tree.apply_missing_node_flip(flip), model.step_path(tree, flip.path)) for flip in flips)
    return pair_cosines(model, items, batch_size)

def relabel_cosines(model, trees, relabels, max_flips_per_tree, batch_size, rng):
    """
    Return the cosine between the gold and relabeled node for relabelings of each tree

    relabels is a map from (label, first child label) to new labels,
    as from build_contrastive_relabels.  For each tree, up to
    max_flips_per_tree of the relabelings are used, chosen at random.
    The trees have to be in the orientation of the model.  The nodes are
    composed the same way as in relabel_contrastive_loss, but with the
    dropout turned off.
    """
    items = []
    for tree in trees:
        flips = tree.relabel_flips(relabels)
        if len(flips) > max_flips_per_tree:
            flips = rng.sample(flips, max_flips_per_tree)
        items.extend((tree, tree.apply_relabel_flip(flip), flip.path) for flip in flips)
    return pair_cosines(model, items, batch_size)

def pair_cosines(model, items, batch_size):
    """
    Return the cosine between the composed gold and corrupted subtrees of each item

    Each item is (gold tree, corrupted tree, path), where path leads to
    the subtree to compose in both trees
    """
    model.eval()
    cosines = []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = items[start:start+batch_size]
            batch_trees = list({id(tree): tree for tree, _, _ in batch}.values())
            word_queues = model.initial_word_queues([list(tree.yield_preterminals()) for tree in batch_trees])
            queue_map = {id(tree): queue for tree, queue in zip(batch_trees, word_queues)}

            queues = [queue_map[id(tree)] for tree, _, _ in batch]
            gold_subtrees = [tree.follow_path(path) for tree, _, path in batch]
            corrupted_subtrees = [corrupted.follow_path(path) for _, corrupted, path in batch]
            offsets = [parser_training.words_before_path(tree, path) for tree, _, path in batch]

            composed = model.compose_subtrees(queues + queues, gold_subtrees + corrupted_subtrees, offsets + offsets)
            composed = torch.stack([x.tree_hx.reshape(-1) for x in composed])
            gold, corrupted = composed[:len(batch)], composed[len(batch):]
            cosines.extend(torch.nn.functional.cosine_similarity(gold, corrupted, dim=1).tolist())
    return cosines

def error_relabels(model, label_error_relabels):
    """
    Turn the label errors into relabels for relabel_flips, in the orientation of the model

    A label error was a gold node with a given first and last child
    predicted with another label.  For a reversed model, the last child
    comes first.  Root labels, and labels the model cannot build, are
    skipped, as in build_contrastive_relabels.
    """
    relabels = defaultdict(list)
    for (gold_label, first_child, last_child, pred_label) in label_error_relabels:
        if gold_label in model.root_labels or pred_label in model.root_labels:
            continue
        if (pred_label,) not in model.constituent_open_map:
            continue
        key = (gold_label, last_child if model.reverse_sentence else first_child)
        if pred_label not in relabels[key]:
            relabels[key].append(pred_label)
    return dict(relabels)

def can_relabel(model):
    """
    Whether relabeled nodes can be compared with this model, the same conditions as build_contrastive_relabels
    """
    return (model.transition_scheme in (TransitionScheme.IN_ORDER, TransitionScheme.TOP_DOWN) and
            model.composition_uses_label())

def format_table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("-" * (len(x) + 2) for x in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)

def percent(numerator, denominator):
    return "%.1f%%" % (100.0 * numerator / denominator) if denominator else "-"

def most_common(counter, num_labels):
    return ", ".join("%s %d" % (label, count) for label, count in counter.most_common(num_labels))

def report_errors(stats, num_labels, num_patterns):
    sections = []

    precision = stats.matched_brackets / stats.pred_brackets if stats.pred_brackets else 0.0
    recall = stats.matched_brackets / stats.gold_brackets if stats.gold_brackets else 0.0
    f1 = stats.f1()
    rows = [("trees", stats.trees),
            ("trees exactly correct", "%d (%s)" % (stats.trees_correct, percent(stats.trees_correct, stats.trees))),
            ("tag accuracy", percent(stats.tags_correct, stats.tags)),
            ("predicted tags in the gold tagset", percent(stats.pred_tags_in_gold_tagset, stats.tags)),
            ("gold brackets", stats.gold_brackets),
            ("predicted brackets", stats.pred_brackets),
            ("matched brackets", stats.matched_brackets),
            ("precision", "%.4f" % precision),
            ("recall", "%.4f" % recall),
            ("F1", "%.4f" % f1)]
    brackets = "## Brackets\n\n" + format_table(("", "value"), rows)
    if stats.tags > 0 and stats.pred_tags_in_gold_tagset < stats.tags / 2:
        brackets += ("\n\nMost predicted tags are not in the gold tagset, so the tag accuracy is not meaningful.\n" +
                     "The predicted trees probably have the tags of a retagger which uses a different tagset.")
    sections.append(brackets)

    for side, description in (("missing", "Missing brackets: in the gold trees, not the predicted trees"),
                              ("extra", "Extra brackets: in the predicted trees, not the gold trees")):
        total = sum(stats.categories[side].values())
        rows = [(category, stats.categories[side][category], percent(stats.categories[side][category], total),
                 most_common(stats.labels[side][category], num_labels))
                for category in CATEGORIES]
        rows.append(("total", total, "", ""))
        sections.append("## %s\n\n" % description + format_table(("category", "count", "share", "most common labels"), rows))

    rows = [(gold_label, pred_label, count, most_common(stats.label_error_tags[(gold_label, pred_label)], num_labels))
            for (gold_label, pred_label), count in stats.label_errors.most_common(num_patterns)]
    sections.append("## Most common label errors\n\n" +
                    "The tags are of the first word of the bracket, as gold tag/predicted tag.\n\n" +
                    format_table(("gold", "predicted", "count", "first word tags"), rows))

    rows = [(parent, binary, left, right, "missing" if should_nest else "extra", count)
            for (parent, binary, left, right, should_nest), count in stats.single_nodes.most_common(num_patterns)]
    sections.append("## Most common single node errors\n\n" + format_table(("parent", "node", "left", "right", "node is", "count"), rows))

    total = sum(stats.first_errors.values())
    rows = [(name, count, percent(count, total)) for name, count in stats.first_errors.most_common()]
    sections.append("## First error in the IN_ORDER transitions of each tree\n\n" + format_table(("first error", "trees", "share"), rows))

    total = sum(stats.divergences.values())
    rows = [(name, count, percent(count, total), stats.unknown_divergences[name], most_common(stats.divergence_labels[name], num_labels))
            for name, count in stats.divergences.most_common()]
    sections.append("## First transitions which differ, for each tree with an error\n\n" +
                    "The labels are the open constituent for errors closing or not closing,\n" +
                    "the label opened or not opened for errors opening, and gold->predicted for wrong labels.\n\n" +
                    format_table(("first divergence", "trees", "share", "first error UNKNOWN", "most common labels"), rows))

    return "\n\n".join(sections)

def report_files(pred_files, file_stats):
    """
    A table of the F1 and the missing brackets of each category for each predicted file
    """
    header = ("predicted file", "F1", "trees exactly correct") + tuple("missing " + category for category in CATEGORIES)
    rows = []
    for pred_file, stats in zip(pred_files, file_stats):
        rows.append((pred_file, "%.4f" % stats.f1(), stats.trees_correct) +
                    tuple(stats.categories["missing"][category] for category in CATEGORIES))
    return "## Each predicted file\n\n" + format_table(header, rows)

def report_cosines(results, margins):
    header = ("flips", "count", "mean", "10%", "50%", "90%") + tuple("below %g" % margin for margin in margins)
    rows = []
    for name, cosines in results:
        if len(cosines) == 0:
            rows.append((name, 0) + ("-",) * (len(header) - 2))
            continue
        cosines = np.array(cosines)
        quantiles = np.quantile(cosines, [0.1, 0.5, 0.9])
        rows.append((name, len(cosines), "%.3f" % cosines.mean()) +
                    tuple("%.3f" % x for x in quantiles) +
                    tuple(percent((cosines < margin).sum(), len(cosines)) for margin in margins))
    return "## Cosine of gold and corrupted constituents\n\n" + format_table(header, rows)

def mark_span(words, start, end, label):
    """
    The sentence with the words from start to end in brackets, labeled
    """
    return " ".join(words[:start] + ["[%s" % label] + words[start:end] + ["]"] + words[end:])

def words_before_divergence(gold_tree, divergence):
    """
    How many words were shifted before the first divergence
    """
    sequence = build_sequence(gold_tree, TransitionScheme.IN_ORDER)
    return sum(isinstance(x, Shift) for x in sequence[:divergence.position])

def format_example(header, sentence, gold, pred):
    return "\n".join(["### " + header,
                      "",
                      sentence,
                      "",
                      "gold:",
                      "```",
                      "{:P}".format(gold).rstrip(),
                      "```",
                      "predicted:",
                      "```",
                      "{:P}".format(pred).rstrip(),
                      "```",
                      ""])

def write_examples(filename, examples, gold_trees, pred_treebanks, pred_files=None):
    """
    Write the examples of each kind of error as markdown, with the gold and predicted trees

    pred_treebanks is a list of the predicted treebanks, which
    pred_idx of the examples refers to.  If there is more than one,
    the example headers name the file from pred_files.

    Bracket errors show the sentence with the bracket marked.  First
    divergences show the sentence with a | where the transitions first
    differ.
    """
    sections = []
    keys = [(side, category) for side in ("missing", "extra") for category in CATEGORIES]
    keys += [("divergence", kind.name) for kind in error_analysis_in_order.Divergence]
    for key in keys:
        key_examples = sorted(examples.examples.get(key, []), key=lambda x: (x.tree_idx, x.pred_idx))
        if not key_examples:
            continue
        side, name = key
        if side == "divergence":
            title = "First divergence %s: %d examples of %d" % (name, len(key_examples), examples.seen[key])
        else:
            title = "%s %s: %d examples of %d" % (side.capitalize(), name, len(key_examples), examples.seen[key])
        lines = ["## " + title, ""]
        for example in key_examples:
            gold = gold_trees[example.tree_idx]
            pred = pred_treebanks[example.pred_idx][example.tree_idx]
            words = gold.leaf_labels()
            tree_name = "tree %d" % example.tree_idx
            if len(pred_treebanks) > 1:
                tree_name += " of %s" % (pred_files[example.pred_idx] if pred_files else example.pred_idx)
            if side == "divergence":
                num_words = words_before_divergence(gold, example.divergence)
                sentence = " ".join(words[:num_words] + ["|"] + words[num_words:])
                header = "%s: %s %s" % (tree_name, name, example.divergence.label)
            else:
                sentence = mark_span(words, example.start, example.end, example.label)
                header = "%s: %s over words %d-%d" % (tree_name, example.label, example.start, example.end - 1)
            lines.append(format_example(header, sentence, gold, pred))
        sections.append("\n".join(lines))
    with open(filename, "w", encoding="utf-8") as fout:
        fout.write("\n".join(sections))

def load_model(args):
    load_args = {'device': args.device}
    for key in ('wordvec_pretrain_file', 'charlm_forward_file', 'charlm_backward_file'):
        if getattr(args, key) is not None:
            load_args[key] = getattr(args, key)
    trainer = Trainer.load(args.model, args=load_args, foundation_cache=FoundationCache())
    return trainer.model

def parse_args(args=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gold_file', help='The gold trees, such as the .orig.mrg from --mode predict')
    parser.add_argument('pred_files', nargs='+', help='The predicted trees, in the same order, such as the .pred.mrg from --mode predict.  With more than one, such as the models of several seeds, the counts are totals over all of them')
    parser.add_argument('--num_labels', type=int, default=5, help='How many labels to list for each error category')
    parser.add_argument('--num_patterns', type=int, default=20, help='How many label errors and single node errors to list')
    parser.add_argument('--examples_file', default=None, help='Write random examples of each kind of error to this file, as markdown')
    parser.add_argument('--num_examples', type=int, default=5, help='How many examples of each kind of error to write')

    parser.add_argument('--model', default=None, help='A parser model, such as saved_models/constituency/id.rel1m0c5.1001.pt, to compare the cosines of gold and corrupted constituents')
    parser.add_argument('--train_file', default=None, help='The training trees, such as data/constituency/id_icon_train.mrg, for the binary node patterns and relabelings the contrastive losses use')
    parser.add_argument('--min_count', type=int, default=5, help='How many times a binary node pattern or a label after a first child must occur in the training trees, as in --contrastive_min_count')
    parser.add_argument('--max_flips_per_tree', type=int, default=5, help='How many flips to use at most for each tree')
    parser.add_argument('--margins', type=float, nargs='+', default=[0.5, 0.0], help='Report the share of cosines below each of these')
    parser.add_argument('--batch_size', type=int, default=100, help='How many flips to compose at once')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed for choosing the flips')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='Device for the model')
    parser.add_argument('--wordvec_pretrain_file', default=None, help='Override the pretrain file saved with the model')
    parser.add_argument('--charlm_forward_file', default=None, help='Override the forward charlm saved with the model')
    parser.add_argument('--charlm_backward_file', default=None, help='Override the backward charlm saved with the model')
    return parser.parse_args(args)

def main(args=None):
    args = parse_args(args)

    gold_trees = tree_reader.read_treebank(args.gold_file)
    pred_treebanks = [tree_reader.read_treebank(pred_file) for pred_file in args.pred_files]
    examples = ExampleCollector(args.num_examples, random.Random(args.seed)) if args.examples_file else None
    file_stats = [analyze_treebank(gold_trees, pred_trees, examples, pred_idx)
                  for pred_idx, pred_trees in enumerate(pred_treebanks)]
    stats = ErrorStats()
    for one_stats in file_stats:
        stats.merge(one_stats)
    if len(file_stats) > 1:
        print(report_files(args.pred_files, file_stats))
        print()
        print("The rest of the counts are totals over the %d predicted files" % len(file_stats))
        print()
    print(report_errors(stats, args.num_labels, args.num_patterns))
    if examples is not None:
        write_examples(args.examples_file, examples, gold_trees, pred_treebanks, args.pred_files)
        logger.info("Wrote examples of each kind of error to %s", args.examples_file)

    if args.model is None:
        return

    model = load_model(args)
    rng = random.Random(args.seed)
    if model.reverse_sentence:
        flip_trees = [tree.reverse() for tree in gold_trees]
    else:
        flip_trees = gold_trees

    results = []
    train_trees = tree_reader.read_treebank(args.train_file) if args.train_file is not None else None
    if train_trees is not None:
        train_edits = parser_training.build_contrastive_edits(model, train_trees, {'contrastive_weight': 1.0, 'contrastive_min_count': args.min_count})
        if train_edits is None:
            train_edits = Tree.prepare_flip_edits([])
        results.append(("training binary nodes", flip_cosines(model, flip_trees, train_edits, args.max_flips_per_tree, args.batch_size, rng)))

    error_edits = list(stats.single_nodes.keys())
    if model.reverse_sentence:
        error_edits = [mirror_edit(edit) for edit in error_edits]
    error_edits = Tree.prepare_flip_edits(usable_edits(model, error_edits))
    results.append(("single node errors", flip_cosines(model, flip_trees, error_edits, args.max_flips_per_tree, args.batch_size, rng)))

    if can_relabel(model):
        if train_trees is not None:
            train_relabels = parser_training.build_contrastive_relabels(model, train_trees, {'contrastive_relabel_weight': 1.0, 'contrastive_min_count': args.min_count})
            results.append(("training relabels", relabel_cosines(model, flip_trees, train_relabels or {}, args.max_flips_per_tree, args.batch_size, rng)))
        relabels = error_relabels(model, stats.label_error_relabels)
        results.append(("label errors", relabel_cosines(model, flip_trees, relabels, args.max_flips_per_tree, args.batch_size, rng)))
    else:
        logger.info("Not comparing relabeled nodes, as the model's composition does not use the label or its transition scheme builds unary chains in one step")

    print()
    print(report_cosines(results, args.margins))

if __name__ == '__main__':
    main()
