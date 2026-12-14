"""
Read the logs of several POS training runs and average their dev & test scores

  python3 -m stanza.utils.pos.grep_logs zh-hans_gsdsimp.100*.out

Each time the tagger evaluates a model in predict mode, as run_pos does
on dev and test at the end of training, it logs

  2026-12-13 22:23:02 INFO: UPOS	XPOS	UFeats	AllTags
  2026-12-13 22:23:02 INFO: 95.80	96.02	99.28	95.33
  2026-12-13 22:23:02 INFO: POS Tagger score on zh-hans_gsdsimp file data/pos/zh-hans_gsdsimp.test.in.conllu: 95.33

and one of the scores in the table, AllTags unless --score picks
another column, is averaged, separately for each treebank if there is
more than one.  A score is counted as dev or test according to whether
"dev" or "test" appears in the name of the eval file.  Logs from before
the tagger included the eval file in its score line (November 2026)
can't tell dev from test, so they aren't read.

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
from stanza.utils.average_logs import eval_split

SCORE_COLUMNS = ("UPOS", "XPOS", "UFeats", "AllTags")

# the header of the table which the POS scorer logs
TABLE_HEADER = "\t".join(SCORE_COLUMNS)
# the shorthand, the eval file, and the score of --eval_type
# the eval file comes before ": " so that it can have spaces
POS_SCORE_RE = re.compile(r"POS Tagger score on (\S+) file (.*): ([0-9.]+)\s*$")

def read_log(filename, score_column="AllTags"):
    """
    Returns the final scores of the log and the progress of training

    final scores: a map from (shorthand, split) to the last score_column logged for that split
    best_dev, last_step, last_time: the progress of training, as in average_logs.StepProgress
    """
    with open(filename, encoding="utf-8", errors="replace") as fin:
        lines = fin.readlines()

    final_scores = {}
    # the most recent table, which goes with the next POS Tagger score line
    # tables are also logged for the dev set during training
    table = None
    progress = average_logs.StepProgress(later_ties=False)
    for idx, line in enumerate(lines):
        if TABLE_HEADER in line:
            table = average_logs.read_score_table([average_logs.log_message(x) for x in lines[idx:idx+2]])
        elif "POS Tagger score on" in line:
            match = POS_SCORE_RE.search(line)
            if match and table is not None and score_column in table:
                shorthand, eval_file, _ = match.groups()
                final_scores[(shorthand, eval_split(eval_file))] = table[score_column]
            table = None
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
