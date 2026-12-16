"""
Tests for TRANSFORMER_RENAMES, the transformers HuggingFace has moved under an organization
"""

import pytest

from stanza.models.common import bert_embedding
from stanza.models.common.foundation_cache import FoundationCache
from stanza.models.common.utils import embedding_name
from stanza.resources.default_packages import TRANSFORMER_NICKNAMES, TRANSFORMER_RENAMES, TRANSFORMERS

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def test_renames_are_consistent():
    """
    Each new name has a nickname, and the old names are not used in
    TRANSFORMER_NICKNAMES or TRANSFORMERS
    """
    for old_name, new_name in TRANSFORMER_RENAMES.items():
        assert new_name in TRANSFORMER_NICKNAMES
        assert old_name not in TRANSFORMER_NICKNAMES
    for lang, model_name in TRANSFORMERS.items():
        assert model_name not in TRANSFORMER_RENAMES, "Default transformer for %s should use the new name of %s" % (lang, model_name)

def test_embedding_name():
    """
    A model saved with an old name gets the nickname of its new name
    """
    assert embedding_name({"bert_model": "bert-base-multilingual-cased"}) == "mbert"
    assert embedding_name({"bert_model": "google-bert/bert-base-multilingual-cased"}) == "mbert"
    assert embedding_name({"bert_model": "xlm-roberta-large"}) == "xlm-roberta-large"
    assert embedding_name({"bert_model": "someone/new-model"}) == "transformer"

def test_foundation_cache_shares_renamed(monkeypatch):
    """
    Models saved with the old and new names of a transformer share one loaded copy
    """
    loaded = []
    def fake_load_bert(model_name, local_files_only=False):
        loaded.append(model_name)
        return object(), object()
    monkeypatch.setattr(bert_embedding, "load_bert", fake_load_bert)

    foundation_cache = FoundationCache()
    old_model, old_tokenizer = foundation_cache.load_bert("xlm-roberta-large")
    new_model, new_tokenizer = foundation_cache.load_bert("FacebookAI/xlm-roberta-large")
    assert old_model is new_model
    assert old_tokenizer is new_tokenizer
    assert loaded == ["FacebookAI/xlm-roberta-large"]
