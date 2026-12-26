"""
Tests for the WangchanBERTa tokenization of the transformer embeddings

Uses a small tokenizer built the same way transformers 5 builds the
fast tokenizer of airesearch/wangchanberta-base-att-spm-uncased: a
Unigram model with a lowercase vocabulary, and a ▁ before each word
"""

import pytest

import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import CamembertConfig, CamembertModel, PreTrainedTokenizerFast

from stanza.models.common.bert_embedding import WANGCHANBERTA_MODELS, cloned_feature, extract_bert_embeddings, tokenize_wangchanberta

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

SPECIALS = ["<s>NOTUSED", "<pad>", "</s>NOTUSED", "<unk>", "<s>", "</s>", "<_>"]
PIECES = ["▁", "มี", "▁มี", "คน", "ที่", "▁ที่", "กรุงเทพ", "มหานคร", "bts", "-"]

WANGCHANBERTA = WANGCHANBERTA_MODELS[0]

@pytest.fixture(scope="module")
def tokenizer():
    vocab = [(piece, 0.0) for piece in SPECIALS] + [(piece, -1.0 - 0.01 * idx) for idx, piece in enumerate(PIECES)]
    tk = Tokenizer(models.Unigram(vocab, unk_id=3, byte_fallback=False))
    tk.normalizer = normalizers.NFKC()
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")])
    tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 4), ("</s>", 5)])
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", cls_token="<s>", sep_token="</s>")

@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(1234)
    config = CamembertConfig(vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                             intermediate_size=32, max_position_embeddings=64, pad_token_id=tokenizer.pad_token_id)
    return CamembertModel(config).eval()

SENTENCE = ["ที่", "กรุงเทพมหานคร", "มี", "BTS", "มี", "คน"]

def pieces(tokenizer, tokenized, idx=0):
    ids = [x for x, mask in zip(tokenized['input_ids'][idx], tokenized['attention_mask'][idx]) if mask]
    return tokenizer.convert_ids_to_tokens(ids)

def test_split_words_has_space_markers(tokenizer):
    """
    The usual tokenization has a ▁ at the start of each word and does not know the uppercase word
    """
    split_pieces = tokenizer.convert_ids_to_tokens(tokenizer(SENTENCE, is_split_into_words=True).input_ids)
    assert split_pieces == ["<s>", "▁ที่", "▁", "กรุงเทพ", "มหานคร", "▁มี", "▁", "<unk>", "▁มี", "▁", "คน", "</s>"]

def test_tokenize(tokenizer):
    """
    Only the first word has a space marker, and BTS is lowercased
    """
    tokenized = tokenize_wangchanberta(tokenizer, [SENTENCE, ["มี", "คน"]])
    assert pieces(tokenizer, tokenized) == ["<s>", "▁ที่", "กรุงเทพ", "มหานคร", "มี", "bts", "มี", "คน", "</s>"]
    assert tokenized.word_ids(batch_index=0) == [None, 0, 1, 1, 2, 3, 4, 5, None]

    assert len(tokenized['input_ids'][0]) == len(tokenized['input_ids'][1])
    assert pieces(tokenizer, tokenized, 1) == ["<s>", "▁มี", "คน", "</s>"]
    assert tokenized.word_ids(batch_index=1) == [None, 0, 1] + [None] * 6

def test_unusual_words(tokenizer):
    """
    Whitespace becomes <_>, and a word which is empty after normalizing still has a piece
    """
    tokenized = tokenize_wangchanberta(tokenizer, [["มี", "มี คน", "\xa0", "", "คน"]])
    assert pieces(tokenizer, tokenized) == ["<s>", "▁มี", "มี", "<_>", "คน", "<_>", "-", "คน", "</s>"]
    assert tokenized.word_ids(batch_index=0) == [None, 0, 1, 1, 1, 2, 3, 4, None]

@pytest.mark.parametrize("keep_endpoints", [False, True])
def test_extract(tokenizer, model, keep_endpoints):
    """
    Each word gets the vector of its last piece
    """
    sentences = [SENTENCE, ["มี", "คน"]]
    features = extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, sentences, "cpu", keep_endpoints=keep_endpoints, word_spacing="none")

    tokenized = tokenize_wangchanberta(tokenizer, sentences)
    with torch.no_grad():
        hidden = model(torch.tensor(tokenized['input_ids']), attention_mask=torch.tensor(tokenized['attention_mask']), output_hidden_states=True).hidden_states
    expected = cloned_feature(hidden)
    positions = [[1, 3, 4, 5, 6, 7], [1, 2]]
    if keep_endpoints:
        positions = [[0] + x + [x[-1] + 1] for x in positions]
    for feature, vectors, position in zip(features, expected, positions):
        assert torch.allclose(feature, vectors[position], atol=1e-5)

def test_word_spacing(tokenizer, model):
    """
    The default is a space before each word, and other spacings are only for WangchanBERTa
    """
    default = extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, [SENTENCE], "cpu", keep_endpoints=False)
    always = extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, [SENTENCE], "cpu", keep_endpoints=False, word_spacing="always")
    none = extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, [SENTENCE], "cpu", keep_endpoints=False, word_spacing="none")
    assert torch.equal(default[0], always[0])
    assert not torch.allclose(default[0], none[0])

    with pytest.raises(ValueError, match="is only for"):
        extract_bert_embeddings("fake/thai-roberta", tokenizer, model, [SENTENCE], "cpu", keep_endpoints=False, word_spacing="none")
    with pytest.raises(ValueError, match="Unknown bert_word_spacing"):
        extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, [SENTENCE], "cpu", keep_endpoints=False, word_spacing="sometimes")
