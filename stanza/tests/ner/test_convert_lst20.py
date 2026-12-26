"""
Test the conversion of the Thai LST20 dataset to the json NER format
"""

import json
import os

import pytest

from stanza.tests import *
from stanza.utils.datasets.ner.convert_lst20 import convert_lst20

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

def run_conversion(tmp_path, documents, include_space_char=True):
    """
    Convert documents, a list of lists of sentences, each a list of (word, tag), and return the train sentences

    Each document is written to its own file with no blank line at the end
    """
    ner_base = tmp_path / "nerbase"
    ner_data = tmp_path / "ner"
    os.makedirs(ner_data)
    for shard in ("train", "eval", "test"):
        shard_dir = ner_base / "thai" / "LST20_Corpus" / shard
        os.makedirs(shard_dir)
        for doc_idx, document in enumerate(documents):
            text = "\n\n".join("\n".join("%s\tNN\t%s\tO" % word for word in sentence) for sentence in document)
            with open(shard_dir / ("T%05d.txt" % doc_idx), "w", encoding="utf-8") as fout:
                fout.write(text + "\n")
    short_name = "th_lst20"
    convert_lst20({"NERBASE": str(ner_base), "NER_DATA_DIR": str(ner_data)}, short_name, include_space_char)
    if not include_space_char:
        short_name = short_name + "_no_ws"
    with open(ner_data / (short_name + ".train.json"), encoding="utf-8") as fin:
        return json.load(fin)

def get_tags(sentences):
    return [[word["ner"] for word in sentence] for sentence in sentences]

def test_unusable_tags(tmp_path):
    """
    Tags which do not represent an entity should become O
    """
    sentence = [("a", "__"), ("b", "DDEM"), ("c", "I"), ("d", "B_ABB"), ("e", "O")]
    assert get_tags(run_conversion(tmp_path, [[sentence]])) == [["O"] * 5]

def test_bioes(tmp_path):
    """
    One word entities should be S-, and longer entities should end with E-
    """
    sentences = [[("a", "B_PER"), ("b", "O"), ("c", "B_ORG"), ("d", "I_ORG"), ("e", "E_ORG")],
                 [("a", "B_DTM"), ("b", "I_DTM"), ("c", "O"), ("d", "B_LOC"), ("e", "B_LOC")]]
    expected = [["S-PER", "O", "B-ORG", "I-ORG", "E-ORG"],
                ["B-DTM", "E-DTM", "O", "S-LOC", "S-LOC"]]
    assert get_tags(run_conversion(tmp_path, [sentences])) == expected

def test_skip_spaces(tmp_path):
    """
    The tags should still be valid if the end of an entity is a skipped space
    """
    sentence = [("a", "B_PER"), ("_", "E_PER"), ("b", "O")]
    result = run_conversion(tmp_path, [[sentence]], include_space_char=False)
    assert result == [[{"text": "a", "ner": "S-PER"}, {"text": "b", "ner": "O"}]]

def test_document_boundary(tmp_path):
    """
    Sentences from different files should not be combined
    """
    documents = [[[("a", "B_PER")]], [[("b", "O")]]]
    assert sorted(get_tags(run_conversion(tmp_path, documents))) == [["O"], ["S-PER"]]
