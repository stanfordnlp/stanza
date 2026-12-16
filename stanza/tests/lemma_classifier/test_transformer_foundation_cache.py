"""
Tests that LemmaClassifierWithTransformer loads its transformer through the foundation cache
"""

import pytest
import torch

from stanza.models.common.foundation_cache import FoundationCache
from stanza.models.lemma_classifier.base_model import LemmaClassifier
from stanza.models.lemma_classifier.transformer_model import LemmaClassifierWithTransformer

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

BERT_MODEL = "hf-internal-testing/tiny-bert"

def build_classifier(foundation_cache=None):
    return LemmaClassifierWithTransformer({"bert_model": BERT_MODEL}, 2, BERT_MODEL,
                                          {"be": 0, "have": 1}, {"'s"}, {"AUX"},
                                          foundation_cache=foundation_cache)

def test_shares_transformer():
    foundation_cache = FoundationCache()
    first = build_classifier(foundation_cache)
    second = build_classifier(foundation_cache)
    assert first.transformer is second.transformer
    assert first.tokenizer is second.tokenizer

    bert_model, _ = foundation_cache.load_bert(BERT_MODEL)
    assert first.transformer is bert_model

def test_no_cache():
    first = build_classifier()
    second = build_classifier()
    assert first.transformer is not second.transformer

def test_from_checkpoint_shares_transformer():
    """
    The transformer is not saved with the classifier, and a classifier
    loaded with a foundation cache uses the cached transformer
    """
    classifier = build_classifier()
    checkpoint = classifier.get_save_dict()
    assert not any(key.startswith("transformer.") for key in checkpoint["params"])

    foundation_cache = FoundationCache()
    loaded = LemmaClassifier.from_checkpoint(checkpoint, foundation_cache=foundation_cache)
    bert_model, _ = foundation_cache.load_bert(BERT_MODEL)
    assert loaded.transformer is bert_model

    sentences = [["He", "'s", "been", "there", "."], ["It", "'s", "a", "day", "."]]
    predictions = loaded.predict(torch.tensor([1, 1]), sentences)
    assert len(predictions) == 2
    assert all(prediction in ("be", "have") for prediction in predictions)
