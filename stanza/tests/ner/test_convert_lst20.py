"""
Test the conversion of the Thai LST20 dataset to the json NER format
"""

import json
import os

import pytest

from stanza.models.common.doc import Document
from stanza.tests import *
from stanza.utils.datasets.ner.prepare_ner_dataset import DATASET_MAPPING

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

def run_conversion(tmp_path, documents, short_name="th_lst20"):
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
    DATASET_MAPPING[short_name]({"NERBASE": str(ner_base), "NER_DATA_DIR": str(ner_data)}, short_name)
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

def test_nows(tmp_path):
    """
    th_lst20-nows has no words for the spaces, but does have SpaceAfter, and the tags are still valid
    """
    sentence = [("_", "O"), ("a", "B_PER"), ("_", "E_PER"), ("b", "O"), ("c", "B_ORG"), ("_", "I_ORG"), ("d", "E_ORG"), ("_", "O")]
    result = run_conversion(tmp_path, [[sentence, [("_", "O")]]], short_name="th_lst20-nows")
    assert result == [[{"text": "a", "ner": "S-PER"},
                       {"text": "b", "ner": "O", "misc": "SpaceAfter=No"},
                       {"text": "c", "ner": "B-ORG"},
                       {"text": "d", "ner": "E-ORG"}]]
    tokens = Document(result).sentences[0].tokens
    assert [token.spaces_after for token in tokens] == [" ", "", " ", " "]

def test_document_boundary(tmp_path):
    """
    Sentences from different files should not be combined
    """
    documents = [[[("a", "B_PER")]], [[("b", "O")]]]
    assert sorted(get_tags(run_conversion(tmp_path, documents))) == [["O"], ["S-PER"]]
