"""
Tests for the message when a transformer is gated on HuggingFace

transformers raises an OSError from huggingface_hub's GatedRepoError
when the current user cannot download a gated model.  These tests
build that chain by hand, so they need no downloads
"""

import pytest

import transformers
from huggingface_hub.utils import GatedRepoError

from stanza.models.common.bert_embedding import GatedTransformerError, explain_gated_repo, is_gated_repo_error, load_bert, load_tokenizer

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

MODEL_NAME = "vinai/phobert-large"

def gated_os_error():
    """
    An OSError raised from a GatedRepoError, as transformers raises it

    GatedRepoError needs an HTTP response to build normally, so this
    makes one without calling its constructor
    """
    gated = GatedRepoError.__new__(GatedRepoError)
    gated.args = ("401 Client Error",)
    try:
        try:
            raise gated
        except GatedRepoError as e:
            raise OSError("You are trying to access a gated repo.") from e
    except OSError as e:
        return e

def raise_gated(*args, **kwargs):
    raise gated_os_error()

def test_is_gated_repo_error():
    assert is_gated_repo_error(gated_os_error())
    assert not is_gated_repo_error(OSError("not gated"))
    assert not is_gated_repo_error(None)

def test_explain_gated_repo():
    with pytest.raises(GatedTransformerError) as excinfo:
        with explain_gated_repo(MODEL_NAME):
            raise gated_os_error()
    error = excinfo.value
    assert error.model_name == MODEL_NAME
    assert "https://huggingface.co/%s" % MODEL_NAME in str(error)
    assert "hf auth login" in str(error)
    assert is_gated_repo_error(error)

def test_other_errors_unchanged():
    original = OSError("some other problem")
    with pytest.raises(OSError) as excinfo:
        with explain_gated_repo(MODEL_NAME):
            raise original
    assert excinfo.value is original

def test_not_wrapped_twice():
    with pytest.raises(GatedTransformerError) as excinfo:
        with explain_gated_repo(MODEL_NAME):
            with explain_gated_repo(MODEL_NAME):
                raise gated_os_error()
    assert not isinstance(excinfo.value.__cause__, GatedTransformerError)

def test_load_tokenizer_gated(monkeypatch):
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", raise_gated)
    with pytest.raises(GatedTransformerError):
        load_tokenizer(MODEL_NAME)

def test_load_bert_gated(monkeypatch):
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", raise_gated)
    with pytest.raises(GatedTransformerError):
        load_bert(MODEL_NAME)
