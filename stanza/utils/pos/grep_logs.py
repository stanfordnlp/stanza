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
is used for the final scores.  A tie between two steps at the logged
precision goes to the earlier step, as in training, unless the "new
best model saved" lines say otherwise.

The runs are averaged in groups of files whose names differ only in
their last number, as described in stanza.utils.average_logs
"""

import re

from stanza.utils import average_logs

SCORE_COLUMNS = ("UPOS", "XPOS", "UFeats", "AllTags")

FINISHED_RE = re.compile(r"Finished running (\S+) set on\s*$")

def read_log(filename, score_column="AllTags"):
    """
    Returns the final scores of the log and the progress of training

    final scores: a map from (treebank, split) to the last score_column logged for that split
    best_dev, last_step, last_time: the progress of training, as in average_logs.StepProgress
    """
    with open(filename, encoding="utf-8", errors="replace") as fin:
        lines = fin.readlines()

    final_scores = {}
    progress = average_logs.StepProgress(later_ties=False)
    for idx, line in enumerate(lines):
        if "Finished running" in line:
            match = FINISHED_RE.search(line)
            if match and idx + 1 < len(lines):
                split = match.group(1)
                treebank = lines[idx+1].strip()
                table = average_logs.read_score_table(lines[idx+2:idx+4])
                if treebank and table is not None and score_column in table:
                    final_scores[(treebank, split)] = table[score_column]
        else:
            progress.read_line(line)
    return final_scores, progress.best_dev, progress.last_step, progress.last_time

def main(args=None):
    parser = average_logs.build_argparse("Average the final dev & test scores of POS training logs")
    parser.add_argument('--score', default="AllTags", choices=SCORE_COLUMNS, help='Which score to average.  Default %(default)s')
    args = parser.parse_args(args=args)

    def read_file(filename):
        return average_logs.describe_step_log(*read_log(filename, args.score))
    average_logs.summarize_logs(args.filenames, read_file, group=args.group)

if __name__ == '__main__':
    main()
