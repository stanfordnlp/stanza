"""
Test compare_tokenization.py on made up dumps, without loading any transformers
"""

import argparse
import json
import os

import pytest

from stanza.utils.bert import compare_tokenization
from stanza.utils.bert.compare_tokenization import class_family, use_stanza_dir

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def make_model(tokenizer_class, digests, **extra):
    model = {"source": "dev.conllu", "tokenizer_class": tokenizer_class, "model_max_length": 512,
             "special_token_ids": {"cls_token": 2, "sep_token": 3}, "digests": digests}
    model.update(extra)
    return model

def run_compare(tmp_path, capsys, first_models, second_models):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    with open(first, "w", encoding="utf-8") as fout:
        json.dump({"stanza": "first", "models": first_models}, fout)
    with open(second, "w", encoding="utf-8") as fout:
        json.dump({"stanza": "second", "models": second_models}, fout)
    compare_tokenization.compare(argparse.Namespace(first=str(first), second=str(second), verbose=False, examples=3))
    return capsys.readouterr().out

def test_class_family():
    """
    The class names transformers 5 changed are the same class
    """
    assert class_family("BertTokenizerFast") == class_family("BertTokenizer")
    assert class_family("ElectraTokenizerFast") == class_family("BertTokenizer")
    assert class_family("PreTrainedTokenizerFast") == class_family("TokenizersBackend")
    assert class_family("CamembertTokenizerFast") != class_family("TokenizersBackend")

def test_compare_same_and_different(tmp_path, capsys):
    first = {"en bert": make_model("BertTokenizerFast", ["a", "b"]),
             "nl robbert": make_model("RobertaTokenizerFast", ["c", "d"])}
    second = {"en bert": make_model("BertTokenizer", ["a", "b"]),
              "nl robbert": make_model("RobertaTokenizer", ["c", "e"])}
    output = run_compare(tmp_path, capsys, first, second)
    assert "en bert" not in output
    assert "nl robbert: DIFFERENT" in output
    assert "1 of 2 sentences tokenized differently" in output
    assert "1 of 2 tokenize identically" in output

def test_compare_class_change_is_a_note(tmp_path, capsys):
    """
    A different class with the same pieces is reported, but not as a difference
    """
    output = run_compare(tmp_path, capsys,
                         {"sl sloberta": make_model("CamembertTokenizerFast", ["a"])},
                         {"sl sloberta": make_model("TokenizersBackend", ["a"])})
    assert "sl sloberta: same pieces" in output
    assert "1 of 1 tokenize identically" in output

def test_compare_pieces(tmp_path, capsys):
    """
    With pieces in the dumps, compare shows where they differ, including a piece with the same text but a different id
    """
    words = [["Ett", "av"]]
    first = make_model("AlbertTokenizerFast", ["a"], words=words, pieces=[["[CLS]", "\u2581Ett", "\u2581av", "[SEP]"]],
                       ids=[[2, 10, 11, 3]], word_ids=[[None, 0, 1, None]])
    second = make_model("AlbertTokenizer", ["b"], words=words, pieces=[["[CLS]", "\u2581Ett", "\u2581av", "[SEP]"]],
                        ids=[[2, 10, 12, 3]], word_ids=[[None, 0, 1, None]])
    output = run_compare(tmp_path, capsys, {"sv albert": first}, {"sv albert": second})
    assert "first difference at piece 2" in output
    assert "with id 11 vs 12" in output
    assert "in the word 'av'" in output

def test_use_stanza_dir_conflict(tmp_path):
    """
    Stanza is already imported here, so another --stanza_dir is an error rather than silently ignored
    """
    with pytest.raises(ValueError, match="already imported"):
        use_stanza_dir(str(tmp_path))

def test_use_stanza_dir_same():
    """
    The checkout Stanza was imported from is fine
    """
    import stanza
    checkout = os.path.dirname(os.path.dirname(os.path.abspath(stanza.__file__)))
    use_stanza_dir(checkout)
