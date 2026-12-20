"""
Check that the models downloaded for the tests use torch's zipfile serialization

torch 2.16 and later refuse to load the legacy serialization format
with weights_only=True, which is how Stanza loads every model.  A file
in the zipfile format is a zip archive, so this check works with any
version of torch.
"""

import glob
import os
import zipfile

import pytest

from stanza.tests import TEST_MODELS_DIR

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

# stanza/tests/setup.py downloads the default English models and the
# langid model, so each of these directories holds at least one model
EXPECTED_MODEL_DIRS = [
    "en/tokenize",
    "en/mwt",
    "en/pos",
    "en/lemma",
    "en/depparse",
    "en/ner",
    "en/sentiment",
    "en/constituency",
    "en/pretrain",
    "en/forward_charlm",
    "en/backward_charlm",
    "multilingual/langid",
]

def find_models(subdir=""):
    """
    Returns every .pt file under subdir of the test models directory
    """
    return sorted(glob.glob(os.path.join(TEST_MODELS_DIR, subdir, "**", "*.pt"), recursive=True))

def legacy_models(models):
    """
    Returns the files which are not zip archives, relative to the test models directory
    """
    return [os.path.relpath(model, TEST_MODELS_DIR) for model in models if not zipfile.is_zipfile(model)]

def legacy_message(legacy):
    return ("These models are in torch's legacy serialization format, which torch 2.16 cannot load with weights_only=True:\n  " +
            "\n  ".join(legacy))

@pytest.mark.parametrize("model_dir", EXPECTED_MODEL_DIRS)
def test_expected_models(model_dir):
    """
    Each directory setup.py fills has models, all in the zipfile format
    """
    models = find_models(model_dir)
    assert len(models) > 0, "No models in %s.  Has stanza/tests/setup.py been run?" % os.path.join(TEST_MODELS_DIR, model_dir)
    legacy = legacy_models(models)
    assert not legacy, legacy_message(legacy)

def test_all_models():
    """
    Every model downloaded for the tests is in the zipfile format
    """
    models = find_models()
    assert len(models) > 0, "No models in %s.  Has stanza/tests/setup.py been run?" % TEST_MODELS_DIR
    legacy = legacy_models(models)
    assert not legacy, legacy_message(legacy)
