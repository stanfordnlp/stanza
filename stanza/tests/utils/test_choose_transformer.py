"""
Test choose_transformer in the training utils
"""

from types import SimpleNamespace

import pytest

from stanza.utils.training import common

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

USE_BERT = SimpleNamespace(use_bert=True)

def test_default_transformer():
    assert common.choose_transformer("vi", USE_BERT, []) == ["--bert_model", "vinai/phobert-large"]
    assert common.choose_transformer("vi", SimpleNamespace(use_bert=False), []) == []
    # a transformer given on the command line is used instead
    assert common.choose_transformer("vi", USE_BERT, ["--bert_model", "vinai/phobert-base"]) == []

def test_layers():
    """
    The layers of a transformer in TRANSFORMER_LAYERS are only added if requested
    """
    assert common.choose_transformer("vi", USE_BERT, [], layers=True) == ["--bert_model", "vinai/phobert-large", "--bert_hidden_layers", "7"]
    # a number of layers given on the command line is used instead
    assert common.choose_transformer("vi", USE_BERT, ["--bert_hidden_layers", "4"], layers=True) == ["--bert_model", "vinai/phobert-large"]

def test_layers_given_transformer():
    """
    A transformer given on the command line gets its layers too
    """
    assert common.choose_transformer("vi", USE_BERT, ["--bert_model", "vinai/phobert-large"], layers=True) == ["--bert_hidden_layers", "7"]
    assert common.choose_transformer("vi", USE_BERT, ["--bert_model=vinai/phobert-large"], layers=True) == ["--bert_hidden_layers", "7"]
    assert common.choose_transformer("vi", USE_BERT, ["--bert_model", "vinai/phobert-large"]) == []
    assert common.choose_transformer("vi", USE_BERT, ["--bert_model", "vinai/phobert-large", "--bert_hidden_layers=4"], layers=True) == []
    # the language does not need a default transformer
    assert common.choose_transformer("xx", USE_BERT, ["--bert_model", "vinai/phobert-large"], layers=True) == ["--bert_hidden_layers", "7"]
    assert common.choose_transformer("vi", USE_BERT, ["--bert_model", "vinai/phobert-base"], layers=True) == []

def test_find_arg():
    assert common.find_arg(["--foo", "bar", "--baz", "3"], "--baz") == "3"
    assert common.find_arg(["--baz=3"], "--baz") == "3"
    assert common.find_arg(["--bazz", "3"], "--baz") is None
    assert common.find_arg(["--bazz=3"], "--baz") is None
    assert common.find_arg(["--baz"], "--baz") is None
    assert common.find_arg([], "--baz") is None

def test_layers_follow_transformer(monkeypatch):
    """
    The number of layers belongs to the transformer, not the language
    """
    monkeypatch.setitem(common.TRANSFORMERS, "vi", "vinai/phobert-base")
    assert common.choose_transformer("vi", USE_BERT, [], layers=True) == ["--bert_model", "vinai/phobert-base"]
