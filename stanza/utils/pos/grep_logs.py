"""
Read the logs of several POS training runs and average their dev & test scores

  python3 -m stanza.utils.pos.grep_logs zh-hans_gsdsimp.100*.out

A finished run from run_pos ends with chunks such as

  2026-12-13 22:23:02 INFO: Finished running test set on
  zh-hans_gsdsimp
     UPOS    XPOS  UFeats AllTags
    95.80   96.02   99.28   95.33

and one of those scores, AllTags unless --score picks another column,
is averaged, separately for each treebank if there is more than one.

For a run which hasn't finished, the best dev score so far is
reported from the "step N: ... dev_score = X" lines logged during
training, along with the last step and when it finished.  A run whose
last step finished long ago has probably died.  Those runs are not
included in the averages.  The dev score logged during training is the
tagger's --eval_type, which is AllTags by default, whatever --score
is used for the final scores.

The best step is the one followed by "new best model saved", as
training compares the dev scores at full precision and a tie goes to
the earlier step, so two steps with the same score at the logged
precision may have either one as the best.  Logs without those lines
use the logged scores, also giving ties to the earlier step.

Runs are averaged in groups: files whose names differ only in their
last number, such as the seed in zh-hans_gsdsimp.peft.1001.out and
zh-hans_gsdsimp.peft.1002.out, are one group,
zh-hans_gsdsimp.peft.*.out.  Each group's files are listed with its
averages after them.  --no_group averages all of the files together.
"""

import argparse
from collections import defaultdict
import os
import re
import statistics

SCORE_COLUMNS = ("UPOS", "XPOS", "UFeats", "AllTags")

FINISHED_RE = re.compile(r"Finished running (\S+) set on\s*$")
STEP_SCORE_RE = re.compile(r"step ([0-9]+): train_loss = [-0-9.e+naif]+, dev_score = ([0-9.]+)")
# the timestamp at the start of a logged line, such as
#   2026-12-13 12:00:00 INFO: step 100: ...
TIMESTAMP_RE = re.compile(r"^(.*?)\s+INFO\b")

def read_score_table(lines):
    """
    Returns a map from column name to score for a header line and a line of scores

    Returns None if the two lines don't look like a score table
    """
    if len(lines) < 2:
        return None
    header = lines[0].split()
    try:
        scores = [float(x) for x in lines[1].split()]
    except ValueError:
        return None
    if len(header) == 0 or len(header) != len(scores):
        return None
    return dict(zip(header, scores))

def read_log(filename, score_column="AllTags"):
    """
    Returns the final scores of the log and the progress of training

    final scores: a map from (treebank, split) to the last score_column logged for that split
    best_dev: (score, step) of the best dev score logged during training, or None
    last_step: the last step logged with a dev score, or None
    last_time: the timestamp of last_step, or None if it has no timestamp
    """
    with open(filename, encoding="utf-8", errors="replace") as fin:
        lines = fin.readlines()

    final_scores = {}
    # the best according to the logged scores, and according to the saved models
    best_logged = None
    best_saved = None
    # the score and step of the most recent dev score
    last_dev = None
    last_step = None
    last_time = None
    for idx, line in enumerate(lines):
        if "Finished running" in line:
            match = FINISHED_RE.search(line)
            if match and idx + 1 < len(lines):
                split = match.group(1)
                treebank = lines[idx+1].strip()
                table = read_score_table(lines[idx+2:idx+4])
                if treebank and table is not None and score_column in table:
                    final_scores[(treebank, split)] = table[score_column]
        elif "dev_score" in line:
            match = STEP_SCORE_RE.search(line)
            if match:
                step = int(match.group(1))
                score = float(match.group(2)) * 100
                last_step = step
                last_dev = (score, step)
                time_match = TIMESTAMP_RE.search(line)
                last_time = time_match.group(1) if time_match else None
                if best_logged is None or score > best_logged[0]:
                    best_logged = (score, step)
        elif "new best model saved" in line:
            if last_dev is not None:
                best_saved = last_dev
    best_dev = best_saved if best_saved is not None else best_logged
    return final_scores, best_dev, last_step, last_time

def format_best(best_dev, last_step, last_time):
    if best_dev is None:
        return "no result"
    score, step = best_dev
    text = "no result.  best dev so far %.2f at step %d" % (score, step)
    if last_step is not None:
        text += ", last step %d" % last_step
        if last_time is not None:
            text += " finished at %s" % last_time
    return text

def summarize(scores):
    """
    Returns "avg (std, N runs)" for a list of scores
    """
    if len(scores) == 1:
        return "%.2f  (1 run)" % scores[0]
    return "%.2f  (std %.2f, %d runs)" % (statistics.mean(scores), statistics.stdev(scores), len(scores))

def split_order(split):
    """
    dev before test, then anything else
    """
    return (split != "dev", split != "test", split)

LAST_NUMBER_RE = re.compile(r"[0-9]+(?=[^0-9]*$)")

def run_group(filename):
    """
    The name of a log file with its last number replaced by *

    zh-hans_gsdsimp.peft.1001.out -> zh-hans_gsdsimp.peft.*.out
    A name with no number is a group of its own
    """
    return LAST_NUMBER_RE.sub("*", os.path.basename(filename), count=1)

def summarize_group(lines, all_scores, label):
    """
    Print the lines of one group's files, then its averages

    all_scores is treebank -> split -> scores.  label goes in front
    of each average, or nothing if it is None
    """
    for line in lines:
        print(line)

    prefix = "Avg " if label is None else "Avg %s " % label
    for treebank in sorted(all_scores):
        for split in sorted(all_scores[treebank], key=split_order):
            if len(all_scores) > 1:
                print("{}{} {}: {}".format(prefix, treebank, split, summarize(all_scores[treebank][split])))
            else:
                print("{}{}: {}".format(prefix, split, summarize(all_scores[treebank][split])))

def main(args=None):
    parser = argparse.ArgumentParser(description="Average the final dev & test scores of POS training logs")
    parser.add_argument('--score', default="AllTags", choices=SCORE_COLUMNS, help='Which score to average.  Default %(default)s')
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

        final_scores, best_dev, last_step, last_time = read_log(filename, args.score)
        if len(final_scores) == 0:
            lines.append("{}: {}".format(filename, format_best(best_dev, last_step, last_time)))
            continue
        treebanks = sorted(set(treebank for treebank, _ in final_scores))
        pieces = []
        for treebank in treebanks:
            splits = sorted([split for x, split in final_scores if x == treebank], key=split_order)
            for split in splits:
                score = final_scores[(treebank, split)]
                all_scores[treebank][split].append(score)
                pieces.append("%s %.2f" % (split, score))
        if len(treebanks) > 1:
            lines.append("{}: {}  ({})".format(filename, "  ".join(pieces), ", ".join(treebanks)))
        else:
            lines.append("{}: {}".format(filename, "  ".join(pieces)))

    # with one group, the averages need no label
    groups = list(group_lines)
    for idx, group in enumerate(groups):
        if idx > 0:
            print()
        summarize_group(group_lines[group], group_scores[group], group if len(groups) > 1 else None)

if __name__ == '__main__':
    main()
