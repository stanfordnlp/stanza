"""
Test that a WordPiece tokenizer gives each line of its vocab.txt its own id

google/muril-base-cased has pieces which end in a no-break space or
another space character, such as "छ\u202f".  Each line of vocab.txt
is a piece, with only the newline removed, so the piece "छ" and the
piece "छ\u202f" have different ids.
"""

import json

import pytest

from stanza.models.common.bert_embedding import load_tokenizer

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "हो", "गया", "।", "छ",
         "हो\u00a0", "।\u202f", "छ\u202f", "\u00a0", "##\u00a0"]

@pytest.fixture
def model_dir(tmp_path):
    with open(tmp_path / "vocab.txt", "w", encoding="utf-8") as fout:
        fout.write("\n".join(VOCAB) + "\n")
    with open(tmp_path / "config.json", "w", encoding="utf-8") as fout:
        json.dump({"model_type": "bert"}, fout)
    with open(tmp_path / "tokenizer_config.json", "w", encoding="utf-8") as fout:
        json.dump({"tokenizer_class": "BertTokenizer", "do_lower_case": False, "strip_accents": False}, fout)
    return str(tmp_path)

def test_pieces_with_whitespace_keep_their_ids(model_dir):
    tokenizer = load_tokenizer(model_dir)
    words = ["गया", "हो", "छ", "।"]
    ids = tokenizer([words], is_split_into_words=True, add_special_tokens=False)["input_ids"][0]
    assert ids == [VOCAB.index(word) for word in words]
    assert len(tokenizer) == len(VOCAB)
