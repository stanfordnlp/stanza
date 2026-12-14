"""
Shared pieces of the grep_logs scripts, which average the dev & test scores of several training runs

The scripts are

  python3 -m stanza.utils.constituency.grep_logs ...
  python3 -m stanza.utils.depparse.grep_logs ...
  python3 -m stanza.utils.ner.grep_logs ...
  python3 -m stanza.utils.pos.grep_logs ...

Each script reads the final scores from one log, along with how far
training got if the run hasn't finished, and summarize_logs prints
each file's scores and their averages.

Runs are averaged in groups: files whose names differ only in their
last number, such as the seed in it_vit.lattn.1001.out and
it_vit.lattn.1002.out, are one group, it_vit.lattn.*.out.  Each group's
files are listed with its averages after them, and the averages are
labeled with the group when there is more than one.  Within a group,
treebanks or datasets are averaged separately.  --no_group averages
all of the files together.

The depparse, POS, and NER logs report the dev score during training
with lines such as

  2026-12-13 12:00:00 INFO: step 100: train_loss = 0.42, dev_score = 0.9053
  2026-12-13 12:00:01 INFO: new best model saved.

which StepProgress reads to report the best dev score so far of a run
which hasn't finished.
"""

import argparse
from collections import defaultdict
import os
import re
import statistics

# the timestamp at the start of a logged line, such as
#   2026-12-03 12:00:00 INFO: step 100: ...
TIMESTAMP_RE = re.compile(r"^(.*?)\s+INFO\b")
STEP_SCORE_RE = re.compile(r"step ([0-9]+): train_loss = [-0-9.e+naif]+, dev_score = ([0-9.]+)")
# the depparse logs "new best model saved.", the NER tagger "New best model saved."
MODEL_SAVED_RE = re.compile(r"new best model saved", re.IGNORECASE)

LAST_NUMBER_RE = re.compile(r"[0-9]+(?=[^0-9]*$)")

def build_argparse(description):
    """
    An argparse with the options all of the scripts share: --no_group and the files to read
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--no_group', dest='group', default=True, action='store_false', help='Average all of the files together, rather than grouping files whose names differ only in their last number')
    parser.add_argument('filenames', nargs='+', help='Log files to read')
    return parser

def log_timestamp(line):
    """
    The timestamp at the start of a logged line, or None
    """
    match = TIMESTAMP_RE.search(line)
    return match.group(1) if match else None

# the timestamp and level at the start of a logged line, up to the message
MESSAGE_PREFIX_RE = re.compile(r"^.*?\sINFO: ")

def log_message(line):
    """
    The message of a logged line, without the timestamp or level in front of it

    A line without them, such as the second line of a multiline
    message, is returned without its newline
    """
    match = MESSAGE_PREFIX_RE.match(line)
    message = line[match.end():] if match else line
    return message.rstrip("\n")

def eval_split(eval_file):
    """
    Returns dev, test, or the name of the eval file if it doesn't look like either

    A piece of the name between periods, as in en_contest.dev.json,
    counts before dev or test anywhere else in the name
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

def split_order(split):
    """
    dev before test, then anything else
    """
    return (split != "dev", split != "test", split)

def run_group(filename):
    """
    The name of a log file with its last number replaced by *

    it_vit.lattn.1001.out -> it_vit.lattn.*.out
    A name with no number is a group of its own
    """
    return LAST_NUMBER_RE.sub("*", os.path.basename(filename), count=1)

def read_score_table(lines):
    """
    Returns a map from column name to score for a header line and a line of scores,
    such as

       UPOS    XPOS  UFeats AllTags
      95.80   96.02   99.28   95.33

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

class StepProgress:
    """
    The dev scores logged during training, for a run which hasn't finished

    best_dev:  (score, step) of the best dev score so far, or None.
      The score is a percentage, and step is None if the best score is
      from a checkpoint the run continued from
    last_step: the last step logged with a dev score or from a checkpoint, or None
    last_time: (timestamp, continued) for last_step, or None if it has
      no timestamp.  continued is True if last_step is from a
      checkpoint, in which case the timestamp is when training
      continued, as the checkpoint doesn't log when that step finished

    The best step is the one followed by "new best model saved", as
    training compares the dev scores at full precision, so two steps
    with the same score at the logged precision may have either one as
    the best.  Logs without those lines use the logged scores, giving
    ties to the later step if later_ties is True and the earlier one
    otherwise, which should match how training picks its best model
    """
    def __init__(self, later_ties):
        self.later_ties = later_ties
        # the best according to the logged scores, and according to the saved models
        self.best_logged = None
        self.best_saved = None
        # the score and step of the most recent dev score
        self.last_dev = None
        self.last_step = None
        self.last_time = None

    def read_line(self, line):
        """
        Read a dev score or saved model line

        Returns True if the line was one of those
        """
        if "dev_score" in line:
            match = STEP_SCORE_RE.search(line)
            if not match:
                return False
            step = int(match.group(1))
            score = float(match.group(2)) * 100
            self.last_step = step
            self.last_dev = (score, step)
            timestamp = log_timestamp(line)
            self.last_time = (timestamp, False) if timestamp is not None else None
            if (self.best_logged is None or score > self.best_logged[0] or
                (self.later_ties and score == self.best_logged[0])):
                self.best_logged = (score, step)
            return True
        if "best model saved" in line and MODEL_SAVED_RE.search(line):
            if self.last_dev is not None:
                self.best_saved = self.last_dev
            return True
        return False

    def continue_from_checkpoint(self, line, step, score):
        """
        Record a checkpoint trained for step steps, with a best dev score of score (a percentage)
        """
        # the step of the best score isn't logged, only the step of the checkpoint
        if self.best_logged is None or score > self.best_logged[0]:
            self.best_logged = (score, None)
        if self.best_saved is not None and score > self.best_saved[0]:
            self.best_saved = (score, None)
        if self.last_step is None or step > self.last_step:
            self.last_step = step
            timestamp = log_timestamp(line)
            self.last_time = (timestamp, True) if timestamp is not None else None

    @property
    def best_dev(self):
        return self.best_saved if self.best_saved is not None else self.best_logged

def format_progress(best_dev, last_step, last_time):
    """
    Describes a run which hasn't finished, using the best_dev, last_step, and last_time of a StepProgress
    """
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

def describe_step_log(final_scores, best_dev, last_step, last_time):
    """
    The (scores, text) for summarize_logs from a log read with a StepProgress

    The final scores if there are any, or else the progress of training
    """
    if len(final_scores) == 0:
        return {}, format_progress(best_dev, last_step, last_time)
    return final_scores, format_scores(final_scores)

def summarize(scores, precision=2):
    """
    Returns "avg (std, N runs)" for a list of scores
    """
    if len(scores) == 1:
        return "%.*f  (1 run)" % (precision, scores[0])
    return "%.*f  (std %.*f, %d runs)" % (precision, statistics.mean(scores), precision, statistics.stdev(scores), len(scores))

def format_scores(scores, precision=2):
    """
    Describes the final scores of one log, a map from (treebank, split) to score

    dev 90.13  test 90.61
    or, for more than one treebank,
    dev 90.13  test 90.61  dev 93.99  test 93.65  (en_ewt, it_vit)
    """
    treebanks = sorted(set(treebank for treebank, _ in scores))
    pieces = []
    for treebank in treebanks:
        splits = sorted([split for x, split in scores if x == treebank], key=split_order)
        for split in splits:
            pieces.append("%s %.*f" % (split, precision, scores[(treebank, split)]))
    text = "  ".join(pieces)
    if len(treebanks) > 1:
        text += "  (%s)" % ", ".join(treebanks)
    return text

def summarize_group(lines, all_scores, label, precision=2):
    """
    Print the lines of one group's files, then its averages

    all_scores is treebank -> split -> scores.  The treebank is None
    for dev scores which came from training without knowing their
    treebank, as with conparse --epochs.  label goes in front of each
    average, or nothing if it is None
    """
    for line in lines:
        print(line)

    # if all of the other runs are on one treebank, the runs without
    # a treebank go with it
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
                print("{}dev (training logs only): {}".format(prefix, summarize(scores, precision)))
            elif len(named_treebanks) > 1:
                print("{}{} {}: {}".format(prefix, treebank, split, summarize(scores, precision)))
            else:
                print("{}{}: {}".format(prefix, split, summarize(scores, precision)))

def summarize_logs(filenames, read_file, group=True, precision=2):
    """
    Print each file's scores, then the averages of each group of files

    read_file(filename) returns (scores, text): scores is a map from
    (treebank, split) to the score to average, which may be empty, and
    text describes the file in its line of the output
    """
    # group -> lines to print, and group -> treebank -> split -> list of scores
    group_lines = defaultdict(list)
    group_scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for filename in filenames:
        key = run_group(filename) if group else None
        scores, text = read_file(filename)
        group_lines[key].append("{}: {}".format(filename, text))
        for (treebank, split), score in scores.items():
            group_scores[key][treebank][split].append(score)

    # with one group, the averages need no label
    groups = list(group_lines)
    for idx, key in enumerate(groups):
        if idx > 0:
            print()
        summarize_group(group_lines[key], group_scores[key], key if len(groups) > 1 else None, precision)
