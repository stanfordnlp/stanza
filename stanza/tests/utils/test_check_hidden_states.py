"""
Test check_hidden_states.py on small randomly initialized transformers built here, without downloading anything
"""

import json

import pytest
import torch
import transformers

from stanza.models.common.bert_embedding import load_bert, load_tokenizer
from stanza.utils.bert.check_hidden_states import SENTENCES, describe_layer, parse_model, report, sentences_for, used_by, word_piece_vectors

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

def write_model(path, config):
    """
    Save a small random model with a BERT tokenizer which knows every word of the English sentences

    The tokenizer is built from a vocab.txt with a BERT config, then
    saved with the model, so that it has a tokenizer.json.  In
    transformers 5, the ModernBERT model type has no tokenizer class
    which reads vocab.txt
    """
    words = sorted({word for sentence in SENTENCES["en"] for word in sentence})
    vocab_dir = path.parent / (path.name + "_vocab")
    vocab_dir.mkdir()
    with open(vocab_dir / "vocab.txt", "w", encoding="utf-8") as fout:
        fout.write("\n".join(SPECIAL_TOKENS + words) + "\n")
    with open(vocab_dir / "config.json", "w", encoding="utf-8") as fout:
        json.dump({"model_type": "bert"}, fout)
    with open(vocab_dir / "tokenizer_config.json", "w", encoding="utf-8") as fout:
        json.dump({"do_lower_case": False}, fout)
    tokenizer = load_tokenizer(str(vocab_dir))

    path.mkdir()
    torch.manual_seed(1234)
    model = transformers.AutoModel.from_config(config)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)

def vocab_size():
    """
    The size of the vocabulary write_model builds
    """
    return len(SPECIAL_TOKENS) + len({word for sentence in SENTENCES["en"] for word in sentence})

def test_parse_model():
    assert parse_model("lv:AiLab-IMCS-UL/lv-roberta-base") == ("lv", "AiLab-IMCS-UL/lv-roberta-base")
    assert parse_model("FacebookAI/roberta-base") == ("en", "FacebookAI/roberta-base")
    assert parse_model("fr:almanach/camembert-large") == ("fr", "almanach/camembert-large")

def test_sentences_for():
    assert sentences_for("uk") is SENTENCES["uk"]
    assert sentences_for("fr") is SENTENCES["en"]

def test_used_by():
    # 13 hidden states: the embeddings and 12 layers
    assert [used_by(idx, 13) for idx in range(8, 13)] == ["", "POS depparse", "POS depparse", "POS depparse", "depparse"]

def test_describe_layer():
    vectors = torch.ones(8, 100)
    vectors[:, 3] = 100.0
    norm, largest, top_share, outliers = describe_layer(vectors)
    assert norm == pytest.approx((100.0 ** 2 + 99) ** 0.5)
    assert largest == 100.0
    assert top_share == pytest.approx(100.0 / norm)
    assert outliers == 1

    norm, largest, top_share, outliers = describe_layer(torch.randn(50, 100))
    assert outliers == 0

def test_bert_last_layer(tmp_path):
    """
    A post-LN model's last hidden state is its output, in either version of transformers
    """
    config = transformers.BertConfig(vocab_size=vocab_size(), hidden_size=32, intermediate_size=64,
                                     num_hidden_layers=4, num_attention_heads=4)
    write_model(tmp_path / "bert", config)
    model, tokenizer = load_bert(str(tmp_path / "bert"))
    model.eval()
    layers, last_is_output = word_piece_vectors(model, tokenizer, SENTENCES["en"])
    assert len(layers) == 5
    assert last_is_output

    lines = report("bert", model, tokenizer, SENTENCES["en"])
    assert lines[1] == "  hidden_states[-1] is last_hidden_state"
    # a title, the last layer line, a header, and one row per hidden state
    assert len(lines) == 3 + 5
    assert lines[-1].strip().startswith("-1 ")
    assert lines[-1].endswith("depparse")

def test_modernbert_last_layer(tmp_path):
    """
    A pre-LN model's last hidden state is its normalized output only in transformers 5

    This documents the change which makes the same ModernBERT give
    different features in the two versions
    """
    config = transformers.ModernBertConfig(vocab_size=vocab_size(), hidden_size=32, intermediate_size=64,
                                           num_hidden_layers=4, num_attention_heads=4, global_attn_every_n_layers=2,
                                           max_position_embeddings=64, pad_token_id=0, cls_token_id=2, sep_token_id=3,
                                           bos_token_id=2, eos_token_id=3)
    write_model(tmp_path / "modernbert", config)
    model, tokenizer = load_bert(str(tmp_path / "modernbert"))
    model.eval()
    layers, last_is_output = word_piece_vectors(model, tokenizer, SENTENCES["en"])
    assert len(layers) == 5
    major = int(transformers.__version__.split(".")[0])
    assert last_is_output == (major >= 5)
