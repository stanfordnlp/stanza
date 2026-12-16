"""
Tests for turning transformer nicknames back into full names with bert_model_name
"""

from collections import defaultdict

import pytest

from stanza.models import tagger
from stanza.models.common.utils import bert_model_name, embedding_name
from stanza.resources.default_packages import TRANSFORMER_NICKNAMES, TRANSFORMER_RENAMES

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def test_unique_nicknames():
    """
    Each nickname belongs to one transformer, and no nickname is
    another transformer's full name or old name

    bert_model_name relies on this to turn a nickname back into a full
    name, so a new transformer needs a nickname of its own
    """
    full_names = defaultdict(list)
    for full_name, nickname in TRANSFORMER_NICKNAMES.items():
        full_names[nickname].append(full_name)
    shared = {nickname: names for nickname, names in full_names.items() if len(names) > 1}
    assert not shared, "Nicknames used for more than one transformer: %s" % shared

    for nickname, names in full_names.items():
        assert nickname not in TRANSFORMER_NICKNAMES or nickname == names[0], \
            "Nickname %s of %s is the full name of another transformer" % (nickname, names[0])
        if nickname in TRANSFORMER_RENAMES:
            assert TRANSFORMER_RENAMES[nickname] == names[0], \
                "Nickname %s of %s is the old name of %s" % (nickname, names[0], TRANSFORMER_RENAMES[nickname])

def test_every_nickname():
    for full_name, nickname in TRANSFORMER_NICKNAMES.items():
        assert bert_model_name(nickname) == full_name

def test_nickname():
    assert bert_model_name("sztaki-hubert") == "SZTAKI-HLT/hubert-base-cc"

def test_full_name():
    assert bert_model_name("SZTAKI-HLT/hubert-base-cc") == "SZTAKI-HLT/hubert-base-cc"

def test_electra_nicknames():
    """
    The English and Chinese ELECTRA large models have different nicknames
    """
    assert bert_model_name("electra-large") == "google/electra-large-discriminator"
    assert bert_model_name("hfl-chinese-electra-large") == "hfl/chinese-electra-180g-large-discriminator"

def test_renamed_transformer():
    """
    A name HuggingFace has moved under an organization becomes its new name
    """
    assert bert_model_name("xlm-roberta-large") == "FacebookAI/xlm-roberta-large"
    assert bert_model_name("FacebookAI/xlm-roberta-large") == "FacebookAI/xlm-roberta-large"
    assert bert_model_name("bert-base-multilingual-cased") == "google-bert/bert-base-multilingual-cased"
    assert bert_model_name("mbert") == "google-bert/bert-base-multilingual-cased"

def test_unknown_name():
    assert bert_model_name("someone/new-model") == "someone/new-model"
    assert bert_model_name(None) is None

def test_path_on_disk(tmp_path):
    """
    A path which exists is used as given, even if it is also a nickname
    """
    path = tmp_path / "sztaki-hubert"
    path.mkdir()
    assert bert_model_name(str(path)) == str(path)

def test_saved_name_and_file_name():
    """
    The full name is what the tagger saves, and the model file name
    still uses the nickname
    """
    args = tagger.parse_args(["--bert_model", "sztaki-hubert"])
    assert args["bert_model"] == "SZTAKI-HLT/hubert-base-cc"
    assert embedding_name(args) == "sztaki-hubert"

    args = tagger.parse_args(["--bert_model", "xlm-roberta-large"])
    assert args["bert_model"] == "FacebookAI/xlm-roberta-large"
    assert embedding_name(args) == "xlm-roberta-large"
