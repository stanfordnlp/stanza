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
always the entity F1, whatever --score is.  A tie between two steps at
the logged precision goes to the earlier step, as in training, unless
the "New best model saved" lines say otherwise.

The runs are averaged in groups of files whose names differ only in
their last number, as described in stanza.utils.average_logs.  The
number replaced is the last one, so the 8 in 8class stays.
"""

import re

from stanza.utils import average_logs
from stanza.utils.average_logs import eval_split

SCORE_TYPES = ("entity", "token", "weighted")

# the shorthand, the model file, the eval file, and the score
# the model file goes in the middle so that only it can have spaces
NER_SCORE_RE = re.compile(r"NER tagger score: (\S+) (.*) (\S+) ([0-9.]+)\s*$")
WEIGHTED_RE = re.compile(r"Weighted f1 for non-O tokens: ([0-9.]+)")

def read_log(filename, score_type="entity"):
    """
    Returns the final scores of the log and the progress of training

    final scores: a map from (shorthand, split) to the last score_type logged for that split
    best_dev, last_step, last_time: the progress of training, as in average_logs.StepProgress
    """
    with open(filename, encoding="utf-8", errors="replace") as fin:
        lines = fin.readlines()

    final_scores = {}
    # the token & weighted scores logged before the next NER tagger score line
    token_f1 = None
    weighted_f1 = None
    progress = average_logs.StepProgress(later_ties=False)
    for idx, line in enumerate(lines):
        if "Score by token" in line:
            # Prec.  Rec.  F1
            table = average_logs.read_score_table(lines[idx+1:idx+3])
            token_f1 = table.get("F1") if table is not None else None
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
        else:
            progress.read_line(line)
    return final_scores, progress.best_dev, progress.last_step, progress.last_time

def main(args=None):
    parser = average_logs.build_argparse("Average the final dev & test scores of NER training logs")
    parser.add_argument('--score', default="entity", choices=SCORE_TYPES, help='Which score to average: entity F1, token F1, or the weighted F1 of the non-O tokens.  Default %(default)s, the NER tagger score')
    args = parser.parse_args(args=args)

    def read_file(filename):
        return average_logs.describe_step_log(*read_log(filename, args.score))
    average_logs.summarize_logs(args.filenames, read_file, group=args.group)

if __name__ == '__main__':
    main()
