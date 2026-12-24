"""
Test check_transformer_case.py on small BERT tokenizers built here, without downloading anything
"""

import json
import unicodedata

import pytest

from stanza.models.common.bert_embedding import load_tokenizer
from stanza.utils.bert.check_transformer_case import TEST_WORDS, folded, known_only_lowercased, strip_marks, unknown_words

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def write_bert(path, do_lower_case, words=TEST_WORDS):
    """
    A BERT tokenizer whose vocabulary has each word, lowercased, without its marks, and both
    """
    forms = sorted({form for word in words for form in (word, word.lower(), strip_marks(word), strip_marks(word.lower()))})
    path.mkdir()
    with open(path / "vocab.txt", "w", encoding="utf-8") as fout:
        fout.write("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + forms) + "\n")
    with open(path / "config.json", "w", encoding="utf-8") as fout:
        json.dump({"model_type": "bert"}, fout)
    with open(path / "tokenizer_config.json", "w", encoding="utf-8") as fout:
        json.dump({"tokenizer_class": "BertTokenizer", "do_lower_case": do_lower_case}, fout)
    return load_tokenizer(str(path))

def test_strip_marks():
    assert strip_marks("Rīga") == "Riga"
    assert strip_marks("Бойко") == "Бойко".replace("й", "и")
    # the virama is a combining mark
    assert strip_marks("सोहम्") == "सोहम"
    assert strip_marks("Budapest") == "Budapest"

def test_cased(tmp_path):
    tokenizer = write_bert(tmp_path / "cased", do_lower_case=False)
    unknown = unknown_words(tokenizer)
    assert unknown == []
    case_words, case_total = folded(tokenizer, str.lower, unknown)
    mark_words, mark_total = folded(tokenizer, strip_marks, unknown)
    assert case_words == [] and case_total > 0
    assert mark_words == [] and mark_total > 0

def test_uncased(tmp_path):
    tokenizer = write_bert(tmp_path / "uncased", do_lower_case=True)
    unknown = unknown_words(tokenizer)
    case_words, case_total = folded(tokenizer, str.lower, unknown)
    mark_words, mark_total = folded(tokenizer, strip_marks, unknown)
    assert len(case_words) == case_total
    assert len(mark_words) == mark_total

def test_unknown_words(tmp_path):
    """
    Words missing from the vocabulary are reported as unknown, not as folded
    """
    tokenizer = write_bert(tmp_path / "latin", do_lower_case=False, words=["Budapest", "Naïve"])
    unknown = unknown_words(tokenizer)
    assert "Москва" in unknown
    assert "Budapest" not in unknown
    case_words, _ = folded(tokenizer, str.lower, unknown)
    assert "Москва" not in case_words

def test_known_only_lowercased(tmp_path):
    """
    A cased tokenizer with a lowercase vocabulary knows the words only once they are lowercased
    """
    lowercase_words = [word.lower() for word in TEST_WORDS]
    tokenizer = write_bert(tmp_path / "lowercase_vocab", do_lower_case=False, words=lowercase_words)
    unknown = unknown_words(tokenizer)
    lowercase_only = known_only_lowercased(tokenizer, unknown)
    assert "Budapest" in lowercase_only
    assert "Москва" in lowercase_only
    # a word without case can't be fixed by lowercasing
    assert "नमस्ते" not in lowercase_only

    # the full vocabulary knows everything as written
    full = write_bert(tmp_path / "full_vocab", do_lower_case=False)
    assert known_only_lowercased(full, unknown_words(full)) == []

