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
not included in the averages.  A tie between two steps at the logged
precision goes to the later step, as in training, unless the "new best
model saved" lines say otherwise.

The runs are averaged in groups of files whose names differ only in
their last number, as described in stanza.utils.average_logs
"""

import re

from stanza.utils import average_logs
from stanza.utils.average_logs import eval_split

PARSER_SCORE_RE = re.compile(r"Parser score on (\S+) file (\S+): ([0-9.]+)\s*$")
CHECKPOINT_RE = re.compile(r"Continuing from checkpoint .* previously trained for ([0-9]+) steps, with a best dev score of ([0-9.]+)")

def read_log(filename):
    """
    Returns the final scores of the log and the progress of training

    final scores: a map from (shorthand, split) to the last score logged for that split
    best_dev, last_step, last_time: the progress of training, as in average_logs.StepProgress
    """
    final_scores = {}
    progress = average_logs.StepProgress(later_ties=True)
    with open(filename, encoding="utf-8", errors="replace") as fin:
        for line in fin:
            if "Parser score" in line:
                match = PARSER_SCORE_RE.search(line)
                if match:
                    shorthand, eval_file, score = match.groups()
                    final_scores[(shorthand, eval_split(eval_file))] = float(score)
            elif progress.read_line(line):
                pass
            elif "Continuing from checkpoint" in line:
                match = CHECKPOINT_RE.search(line)
                if match:
                    progress.continue_from_checkpoint(line, int(match.group(1)), float(match.group(2)) * 100)
    return final_scores, progress.best_dev, progress.last_step, progress.last_time

def main(args=None):
    parser = average_logs.build_argparse("Average the final dev & test scores of depparse training logs")
    args = parser.parse_args(args=args)
    def read_file(filename):
        return average_logs.describe_step_log(*read_log(filename))
    average_logs.summarize_logs(args.filenames, read_file, group=args.group)

if __name__ == '__main__':
    main()
