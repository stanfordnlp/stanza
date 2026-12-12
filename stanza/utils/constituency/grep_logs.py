"""
Read the logs of several conparser training runs and average their dev & test scores

  python3 -m stanza.utils.constituency.grep_logs en_ptb3_peft.100*.out

A finished run ends with lines such as

  F1 score on data/constituency/en_ptb3-revised_dev.mrg: 0.957890
  F1 score on data/constituency/en_ptb3-revised_test.mrg: 0.962345

and those scores are averaged, separately for each treebank if there
is more than one.  A file is counted as dev or test according to
whether "dev" or "test" appears in its name.  KBest scores are skipped.

The epoch of the best dev score from training is read from the
per-epoch summary, and if the final dev evaluation doesn't match the
best dev score from training, that score is shown as well:

  Dev score      (  400): 0.957123
  Best dev score (  357): 0.957890

For a run which hasn't been evaluated yet, the best dev score so far
is reported along with the last epoch & when it finished, and the run
is left out of the averages.  With --epochs N, a run which reached
epoch N but has no final evaluation is counted in the dev average,
using the best dev score as of epoch N, and is marked with a *.

Runs are averaged in groups: files whose names differ only in their
last number, such as the seed in id.lattn.1001.out and id.lattn.1002.out,
are one group, id.lattn.*.out.  Each group's files are listed with
its averages after them.  --no_group averages all of the files together.
"""

import argparse
from collections import defaultdict
import os
import re
import statistics

F1_SCORE_RE = re.compile(r"(?<!KBest )F1 score on (\S+): ([0-9.]+)\s*$")
DEV_SCORE_RE = re.compile(r"^\s*Dev score\s+\(\s*([0-9]+)\): ([0-9.]+)")
BEST_DEV_RE = re.compile(r"^\s*Best dev score\s+\(\s*([0-9]+)\): ([0-9.]+)")
EPOCH_FINISHED_RE = re.compile(r"^(.*?)\s+INFO\b.*Epoch ([0-9]+) finished")
RESTART_RE = re.compile(r"Restarting trainer with a model trained for ([0-9]+) epochs.  Best epoch ([0-9]+), f1 ([0-9.]+)")

def eval_split(eval_file):
    """
    Returns (treebank, split) for an eval file

    split is dev, test, or the name of the file if it doesn't look like either.
    The treebank is the file's name without the split and extension,
    such as en_ptb3-revised for en_ptb3-revised_dev.mrg
    """
    basename = os.path.basename(eval_file)
    stem = os.path.splitext(basename)[0]
    for split in ("dev", "test"):
        if split in basename:
            treebank = re.sub(r"[._-]?%s$" % split, "", stem)
            return treebank, split
    return stem, basename

def read_log(filename, epochs=None):
    """
    Read one log

    Returns a dict with
      final:       (treebank, split) -> the last F1 score logged for that eval file
      best_dev:    (score, epoch) of the best dev score from training, or None
      at_epochs:   (score, epoch) of the best dev score as of epoch `epochs`, or None
      last_epoch:  the last epoch which finished, or None
      finish_time: the timestamp of the last epoch which finished, or None
    """
    result = {
        'final': {},
        'best_dev': None,
        'at_epochs': None,
        'last_epoch': None,
        'finish_time': None,
    }
    current_epoch = None
    with open(filename, encoding="utf-8", errors="replace") as fin:
        for line in fin:
            if "F1 score on" in line:
                match = F1_SCORE_RE.search(line)
                if match:
                    eval_file, score = match.groups()
                    result['final'][eval_split(eval_file)] = float(score)
            elif "Best dev score" in line:
                match = BEST_DEV_RE.search(line)
                if match:
                    best = (float(match.group(2)), int(match.group(1)))
                    result['best_dev'] = best
                    if epochs is not None and current_epoch == epochs:
                        result['at_epochs'] = best
            elif "Dev score" in line:
                match = DEV_SCORE_RE.search(line)
                if match:
                    current_epoch = int(match.group(1))
                    # in case the log has no timestamps for EPOCH_FINISHED_RE
                    if result['last_epoch'] is None or current_epoch > result['last_epoch']:
                        result['last_epoch'] = current_epoch
            elif "finished" in line:
                match = EPOCH_FINISHED_RE.search(line)
                if match:
                    result['finish_time'] = match.group(1)
                    result['last_epoch'] = int(match.group(2))
            elif "Restarting trainer" in line:
                match = RESTART_RE.search(line)
                if match:
                    restart_epoch = int(match.group(1))
                    best = (float(match.group(3)), int(match.group(2)))
                    if result['best_dev'] is None or best[0] > result['best_dev'][0]:
                        result['best_dev'] = best
                    if result['last_epoch'] is None or restart_epoch > result['last_epoch']:
                        result['last_epoch'] = restart_epoch
    return result

def format_progress(result):
    if result['best_dev'] is None:
        return "no result"
    score, epoch = result['best_dev']
    text = "no result.  best dev so far %.5f at epoch %d" % (score, epoch)
    if result['last_epoch'] is not None:
        text += ", last epoch %d" % result['last_epoch']
        if result['finish_time'] is not None:
            text += " finished at %s" % result['finish_time']
    return text

def split_order(split):
    # dev before test, then anything else
    return (split != "dev", split != "test", split)

def summarize(scores):
    """
    Returns "avg (std, N runs)" for a list of scores
    """
    if len(scores) == 1:
        return "%.5f  (1 run)" % scores[0]
    return "%.5f  (std %.5f, %d runs)" % (statistics.mean(scores), statistics.stdev(scores), len(scores))

LAST_NUMBER_RE = re.compile(r"[0-9]+(?=[^0-9]*$)")

def run_group(filename):
    """
    The name of a log file with its last number replaced by *

    id.lattn.1001.out -> id.lattn.*.out
    A name with no number is a group of its own
    """
    return LAST_NUMBER_RE.sub("*", os.path.basename(filename), count=1)

def summarize_group(lines, all_scores, label):
    """
    Print the lines of one group's files, then its averages

    all_scores is treebank -> split -> scores, with None for the runs
    counted from the training log only.  label goes in front of each
    average, or nothing if it is None
    """
    for line in lines:
        print(line)

    # runs counted from the training log only have the dev score,
    # and don't know their treebank.  If all of the evaluated runs
    # are on one treebank, those runs go with it
    if None in all_scores:
        named = [x for x in all_scores if x is not None]
        if len(named) == 1:
            all_scores[named[0]]["dev"].extend(all_scores.pop(None)["dev"])

    prefix = "Avg " if label is None else "Avg %s " % label
    named_treebanks = [x for x in all_scores if x is not None]
    for treebank in sorted(all_scores, key=lambda x: (x is None, x or "")):
        for split in sorted(all_scores[treebank], key=split_order):
            scores = all_scores[treebank][split]
            if treebank is None:
                print("{}dev (training logs only): {}".format(prefix, summarize(scores)))
            elif len(named_treebanks) > 1:
                print("{}{} {}: {}".format(prefix, treebank, split, summarize(scores)))
            else:
                print("{}{}: {}".format(prefix, split, summarize(scores)))

def main(args=None):
    parser = argparse.ArgumentParser(description="Average the final dev & test scores of conparser training logs")
    parser.add_argument('--epochs', type=int, default=None, help='Count runs which reached this epoch without a final evaluation, using the best dev score as of this epoch')
    parser.add_argument('--no_group', dest='group', default=True, action='store_false', help='Average all of the files together, rather than grouping files whose names differ only in their last number')
    parser.add_argument('filenames', nargs='+', help='Log files to read')
    args = parser.parse_args(args=args)

    # group -> lines to print, and group -> treebank -> split -> list of scores
    group_lines = defaultdict(list)
    group_scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for filename in args.filenames:
        group = run_group(filename) if args.group else None
        lines = group_lines[group]
        all_scores = group_scores[group]

        result = read_log(filename, args.epochs)
        final = result['final']
        best_epoch = ""
        if result['best_dev'] is not None:
            best_epoch = "  (best epoch %d)" % result['best_dev'][1]
            # the final dev evaluation should match the best dev score
            # from training.  if it doesn't, show both
            final_dev = [score for (_, split), score in final.items() if split == "dev"]
            if len(final_dev) == 1 and abs(final_dev[0] - result['best_dev'][0]) > 0.00005:
                best_epoch = "  (best epoch %d, training dev %.5f)" % (result['best_dev'][1], result['best_dev'][0])

        if len(final) == 0:
            if result['at_epochs'] is not None:
                score, epoch = result['at_epochs']
                all_scores[None]["dev"].append(score)
                lines.append("{}: dev {:.5f}*  (best epoch {} of {}, no final evaluation)".format(filename, score, epoch, args.epochs))
            else:
                lines.append("{}: {}".format(filename, format_progress(result)))
            continue

        treebanks = sorted(set(treebank for treebank, _ in final))
        pieces = []
        for treebank in treebanks:
            splits = sorted([split for x, split in final if x == treebank], key=split_order)
            for split in splits:
                score = final[(treebank, split)]
                all_scores[treebank][split].append(score)
                pieces.append("%s %.5f" % (split, score))
        if len(treebanks) > 1:
            lines.append("{}: {}  ({}){}".format(filename, "  ".join(pieces), ", ".join(treebanks), best_epoch))
        else:
            lines.append("{}: {}{}".format(filename, "  ".join(pieces), best_epoch))

    # with one group, the averages need no label
    groups = list(group_lines)
    for idx, group in enumerate(groups):
        if idx > 0:
            print()
        summarize_group(group_lines[group], group_scores[group], group if len(groups) > 1 else None)

if __name__ == '__main__':
    main()
