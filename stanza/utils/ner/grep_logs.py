"""
Read the logs of several NER training runs and average their dev & test scores

  python3 -m stanza.utils.ner.grep_logs en_worldwide-8class.100*.out

Each evaluation of a finished run logs its scores as

  Score by entity:
  Prec.	Rec.	F1
  89.62	88.95	89.28
  Score by token:
  Prec.	Rec.	F1
  91.30	90.42	90.86
  Weighted f1 for non-O tokens: 0.907133
  NER tagger score: en_worldwide-8class saved_models/ner/... data/ner/en_worldwide-8class.dev.json 89.28

and one of those scores is averaged, separately for each dataset if
there is more than one.  --score picks which one:

  entity    micro F1 of whole entities.  The NER tagger score, and the
            dev score used during training.  The default
  token     micro F1 of the tags of the tokens which aren't O
  weighted  F1 of the tokens which aren't O, weighted by how often
            each tag occurs

A score is counted as dev or test according to whether "dev" or
"test" appears in the name of the eval file.

For a run which hasn't finished, the best dev score so far is
reported from the "step N: ... dev_score = X" lines logged during
training, along with the last step and when it finished.  A run whose
last step finished long ago has probably died.  Those runs are not
included in the averages.  The dev score logged during training is
always the entity F1, whatever --score is.

The best step is the one followed by "New best model saved", as
training compares the dev scores at full precision and a tie goes to
the earlier step, so two steps with the same score at the logged
precision may have either one as the best.  Logs without those lines
use the logged scores, also giving ties to the earlier step.

Runs are averaged in groups: files whose names differ only in their
last number, such as the seed in en_worldwide-8class.peft.1001.out and
en_worldwide-8class.peft.1002.out, are one group,
en_worldwide-8class.peft.*.out.  The number replaced is the last one,
so the 8 in 8class stays.  Each group's files are listed with its
averages after them.  --no_group averages all of the files together.
"""

import argparse
from collections import defaultdict
import os
import re
import statistics

SCORE_TYPES = ("entity", "token", "weighted")

# the shorthand, the model file, the eval file, and the score
# the model file goes in the middle so that only it can have spaces
NER_SCORE_RE = re.compile(r"NER tagger score: (\S+) (.*) (\S+) ([0-9.]+)\s*$")
WEIGHTED_RE = re.compile(r"Weighted f1 for non-O tokens: ([0-9.]+)")
STEP_SCORE_RE = re.compile(r"step ([0-9]+): train_loss = [-0-9.e+naif]+, dev_score = ([0-9.]+)")
# the timestamp at the start of a logged line, such as
#   2026-12-13 12:00:00 INFO: step 100: ...
TIMESTAMP_RE = re.compile(r"^(.*?)\s+INFO\b")

def eval_split(eval_file):
    """
    Returns dev, test, or the name of the eval file if it doesn't look like either

    A piece of the name between periods, such as en_foo.dev.json,
    counts before dev or test elsewhere in the name
    """
    basename = os.path.basename(eval_file)
    pieces = basename.split(".")
    for split in ("dev", "test"):
        if split in pieces:
            return split
    for split in ("dev", "test"):
        if split in basename:
            return split
    return basename

def read_f1_table(lines):
    """
    Returns the F1 from a "Prec. Rec. F1" header line and a line of scores, or None
    """
    if len(lines) < 2:
        return None
    header = lines[0].split()
    try:
        scores = [float(x) for x in lines[1].split()]
    except ValueError:
        return None
    if len(header) != len(scores) or "F1" not in header:
        return None
    return scores[header.index("F1")]

def read_log(filename, score_type="entity"):
    """
    Returns the final scores of the log and the progress of training

    final scores: a map from (shorthand, split) to the last score_type logged for that split
    best_dev: (score, step) of the best dev score logged during training, or None
    last_step: the last step logged with a dev score, or None
    last_time: the timestamp of last_step, or None if it has no timestamp
    """
    with open(filename, encoding="utf-8", errors="replace") as fin:
        lines = fin.readlines()

    final_scores = {}
    # the token & weighted scores logged before the next NER tagger score line
    token_f1 = None
    weighted_f1 = None
    # the best according to the logged scores, and according to the saved models
    best_logged = None
    best_saved = None
    # the score and step of the most recent dev score
    last_dev = None
    last_step = None
    last_time = None
    for idx, line in enumerate(lines):
        if "Score by token" in line:
            token_f1 = read_f1_table(lines[idx+1:idx+3])
        elif "Weighted f1 for non-O tokens" in line:
            match = WEIGHTED_RE.search(line)
            if match:
                weighted_f1 = float(match.group(1)) * 100
        elif "NER tagger score" in line:
            match = NER_SCORE_RE.search(line)
            if match:
                shorthand, _, eval_file, entity_f1 = match.groups()
                score = {"entity": float(entity_f1), "token": token_f1, "weighted": weighted_f1}[score_type]
                if score is not None:
                    final_scores[(shorthand, eval_split(eval_file))] = score
            token_f1 = None
            weighted_f1 = None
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
        elif "new best model saved" in line.lower():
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

    en_worldwide-8class.peft.1001.out -> en_worldwide-8class.peft.*.out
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
    parser = argparse.ArgumentParser(description="Average the final dev & test scores of NER training logs")
    parser.add_argument('--score', default="entity", choices=SCORE_TYPES, help='Which score to average: entity F1, token F1, or the weighted F1 of the non-O tokens.  Default %(default)s, the NER tagger score')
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

        final_scores, best_dev, last_step, last_time = read_log(filename, args.score)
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
