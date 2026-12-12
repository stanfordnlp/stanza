"""
Read the logs of several depparse training runs and average their dev & test scores

  python3 -m stanza.utils.depparse.grep_logs it_vit_transition_baseline.100*.out

A finished run ends with lines such as

  Parser score on it_vit file .../it_vit.dev.in.conllu: 90.13
  Parser score on it_vit file .../it_vit.test.in.conllu: 90.61

and those scores are averaged, separately for each treebank if there
is more than one.  A file is counted as dev or test according to
whether "dev" or "test" appears in its name.

For a run which hasn't finished, the best dev score so far is
reported from the "step N: ... dev_score = X" lines logged during
training, including the best score from a checkpoint the run
continued from, along with the last step and when it finished.  A run
whose last step finished long ago has probably died.  Those runs are
not included in the averages.

The best step is the one followed by "new best model saved", as
training compares the dev scores at full precision and a tie goes to
the later step, so two steps with the same score at the logged
precision may have either one as the best.  Logs without those lines
use the logged scores, also giving ties to the later step.

Runs are averaged in groups: files whose names differ only in their
last number, such as the seed in it_vit.lattn.1001.out and
it_vit.lattn.1002.out, are one group, it_vit.lattn.*.out.  Each group's
files are listed with its averages after them.  --no_group averages
all of the files together.
"""

import argparse
from collections import defaultdict
import os
import re
import statistics

PARSER_SCORE_RE = re.compile(r"Parser score on (\S+) file (\S+): ([0-9.]+)\s*$")
STEP_SCORE_RE = re.compile(r"step ([0-9]+): train_loss = [-0-9.e+naif]+, dev_score = ([0-9.]+)")
# the timestamp at the start of a logged line, such as
#   2026-12-03 12:00:00 INFO: step 100: ...
TIMESTAMP_RE = re.compile(r"^(.*?)\s+INFO\b")
CHECKPOINT_RE = re.compile(r"Continuing from checkpoint .* previously trained for ([0-9]+) steps, with a best dev score of ([0-9.]+)")

def eval_split(eval_file):
    """
    Returns dev, test, or the name of the eval file if it doesn't look like either
    """
    basename = os.path.basename(eval_file)
    if "dev" in basename:
        return "dev"
    if "test" in basename:
        return "test"
    return basename

def read_log(filename):
    """
    Returns the final scores of the log and the progress of training

    final scores: a map from (shorthand, split) to the last score logged for that split
    best_dev: (score, step) of the best dev score logged during training, or None.
      step is None if the best score is from a checkpoint
    last_step: the last step logged with a dev score or from a checkpoint, or None
    last_time: (timestamp, continued) for last_step, or None if it has no timestamp.
      continued is True if last_step is from a checkpoint, in which case the
      timestamp is when training continued, as the checkpoint doesn't log
      when that step finished
    """
    final_scores = {}
    # the best according to the logged scores, and according to the saved models
    best_logged = None
    best_saved = None
    # the score and step of the most recent dev score
    last_dev = None
    last_step = None
    last_time = None
    with open(filename, encoding="utf-8", errors="replace") as fin:
        for line in fin:
            if "Parser score" in line:
                match = PARSER_SCORE_RE.search(line)
                if match:
                    shorthand, eval_file, score = match.groups()
                    final_scores[(shorthand, eval_split(eval_file))] = float(score)
            elif "dev_score" in line:
                match = STEP_SCORE_RE.search(line)
                if match:
                    step = int(match.group(1))
                    score = float(match.group(2)) * 100
                    last_step = step
                    last_dev = (score, step)
                    time_match = TIMESTAMP_RE.search(line)
                    last_time = (time_match.group(1), False) if time_match else None
                    if best_logged is None or score >= best_logged[0]:
                        best_logged = (score, step)
            elif "new best model saved" in line:
                if last_dev is not None:
                    best_saved = last_dev
            elif "Continuing from checkpoint" in line:
                match = CHECKPOINT_RE.search(line)
                if match:
                    step = int(match.group(1))
                    score = float(match.group(2)) * 100
                    # the step of the best score isn't logged, only the step of the checkpoint
                    if best_logged is None or score > best_logged[0]:
                        best_logged = (score, None)
                    if best_saved is not None and score > best_saved[0]:
                        best_saved = (score, None)
                    if last_step is None or step > last_step:
                        last_step = step
                        time_match = TIMESTAMP_RE.search(line)
                        last_time = (time_match.group(1), True) if time_match else None
    best_dev = best_saved if best_saved is not None else best_logged
    return final_scores, best_dev, last_step, last_time

def format_best(best_dev, last_step, last_time):
    if best_dev is None:
        return "no result"
    score, step = best_dev
    if step is None:
        text = "no result.  best dev so far %.2f (from a checkpoint)" % score
    else:
        text = "no result.  best dev so far %.2f at step %d" % (score, step)
    if last_step is not None:
        text += ", last step %d" % last_step
        if last_time is not None:
            timestamp, continued = last_time
            if continued:
                text += " from a checkpoint, continued at %s" % timestamp
            else:
                text += " finished at %s" % timestamp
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

    it_vit.lattn.1001.out -> it_vit.lattn.*.out
    A name with no number is a group of its own
    """
    return LAST_NUMBER_RE.sub("*", os.path.basename(filename), count=1)

def summarize_group(lines, all_scores, label):
    """
    Print the lines of one group's files, then its averages

    all_scores is shorthand -> split -> scores.  label goes in front
    of each average, or nothing if it is None
    """
    for line in lines:
        print(line)

    prefix = "Avg " if label is None else "Avg %s " % label
    for shorthand in sorted(all_scores):
        for split in sorted(all_scores[shorthand], key=split_order):
            if len(all_scores) > 1:
                print("{}{} {}: {}".format(prefix, shorthand, split, summarize(all_scores[shorthand][split])))
            else:
                print("{}{}: {}".format(prefix, split, summarize(all_scores[shorthand][split])))

def main(args=None):
    parser = argparse.ArgumentParser(description="Average the final dev & test scores of depparse training logs")
    parser.add_argument('--no_group', dest='group', default=True, action='store_false', help='Average all of the files together, rather than grouping files whose names differ only in their last number')
    parser.add_argument('filenames', nargs='+', help='Log files to read')
    args = parser.parse_args(args=args)

    # group -> lines to print, and group -> shorthand -> split -> list of scores
    group_lines = defaultdict(list)
    group_scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for filename in args.filenames:
        group = run_group(filename) if args.group else None
        lines = group_lines[group]
        all_scores = group_scores[group]

        final_scores, best_dev, last_step, last_time = read_log(filename)
        if len(final_scores) == 0:
            lines.append("{}: {}".format(filename, format_best(best_dev, last_step, last_time)))
            continue
        shorthands = sorted(set(shorthand for shorthand, _ in final_scores))
        pieces = []
        for shorthand in shorthands:
            splits = sorted([split for x, split in final_scores if x == shorthand], key=split_order)
            for split in splits:
                score = final_scores[(shorthand, split)]
                all_scores[shorthand][split].append(score)
                pieces.append("%s %.2f" % (split, score))
        if len(shorthands) > 1:
            lines.append("{}: {}  ({})".format(filename, "  ".join(pieces), ", ".join(shorthands)))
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
