"""
Convert the spaces of a Thai NER dataset from words to an annotation on the previous word

Thai has no spaces between words, so datasets such as LST20 and NNER22
represent an actual space in the text as a word, _

However, the tokenizer in a Pipeline does not turn spaces into words,
so an NER model trained on that data sees words it will never see in a
Pipeline.  This removes them.  A word which did not have a space after
it gets SpaceAfter=No, the same as in a conllu file.
"""

import json
import os

from stanza.models.ner.trainer import fix_singleton_tags
from stanza.utils.datasets.ner.utils import SHARDS

SPACE_WORD = "_"

def remove_space_words(sentence):
    """
    Remove the spaces from one sentence, a list of {"text": ..., "ner": ...}

    The tags must be BIOES.  They are fixed for entities which started or ended with a space.
    """
    words = []
    for word in sentence:
        if word["text"] != SPACE_WORD:
            words.append({"text": word["text"], "ner": word["ner"], "misc": "SpaceAfter=No"})
        elif words:
            words[-1].pop("misc", None)
    for word, tag in zip(words, fix_singleton_tags([word["ner"] for word in words])):
        word["ner"] = tag
    return words

def convert_dataset(ner_data_dir, input_name, output_name):
    """
    Remove the spaces from the train, dev, and test files of input_name, already converted to json
    """
    for shard in SHARDS:
        with open(os.path.join(ner_data_dir, "%s.%s.json" % (input_name, shard)), encoding="utf-8") as fin:
            sentences = json.load(fin)
        sentences = [remove_space_words(sentence) for sentence in sentences]
        sentences = [sentence for sentence in sentences if sentence]
        output_path = os.path.join(ner_data_dir, "%s.%s.json" % (output_name, shard))
        with open(output_path, "w", encoding="utf-8") as fout:
            json.dump(sentences, fout, indent=1)
        print("Wrote %d sentences to %s" % (len(sentences), output_path))
