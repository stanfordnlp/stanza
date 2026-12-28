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
from stanza.models.common.real_spaces import SpacedWord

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

def spaced(*words):
    """
    Turn "word " into a SpacedWord with a space after it, and "word" into one without
    """
    return [SpacedWord(word.rstrip(" "), word.endswith(" ")) for word in words]

def test_tokenize(tokenizer):
    """
    Each word is lowercased and has a space marker, and <_> is between words with a space between them

    <_> does not belong to a word, and there is none after the last word
    """
    tokenized = tokenize_wangchanberta(tokenizer, [spaced("มี", "BTS ", "กรุงเทพมหานคร", "ที่ "), spaced("มี ", "คน")])
    assert pieces(tokenizer, tokenized) == ["<s>", "▁มี", "▁", "bts", "<_>", "▁", "กรุงเทพ", "มหานคร", "▁ที่", "</s>"]
    assert tokenized.word_ids(batch_index=0) == [None, 0, 1, 1, None, 2, 2, 2, 3, None]

    assert len(tokenized['input_ids'][0]) == len(tokenized['input_ids'][1])
    assert pieces(tokenizer, tokenized, 1) == ["<s>", "▁มี", "<_>", "▁", "คน", "</s>"]
    assert tokenized.word_ids(batch_index=1) == [None, 0, None, 1, 1] + [None] * 5

def test_removed_word(tokenizer):
    """
    Removing words, such as when training without the final punctuation, keeps the other spaces
    """
    sentence = spaced("มี ", "ที่ ", "มี")
    assert pieces(tokenizer, tokenize_wangchanberta(tokenizer, [sentence[:-1]])) == ["<s>", "▁มี", "<_>", "▁ที่", "</s>"]
    assert pieces(tokenizer, tokenize_wangchanberta(tokenizer, [sentence[1:]])) == ["<s>", "▁ที่", "<_>", "▁มี", "</s>"]

def test_unusual_words(tokenizer):
    """
    Whitespace in a word becomes <_>, and a word which is empty after normalizing still has a piece
    """
    sentence = [SpacedWord(word, False) for word in ["มี", "มี คน", "\xa0", "", "มี"]]
    tokenized = tokenize_wangchanberta(tokenizer, [sentence])
    assert pieces(tokenizer, tokenized) == ["<s>", "▁มี", "▁มี", "<_>", "คน", "▁", "<_>", "▁", "-", "▁มี", "</s>"]
    assert tokenized.word_ids(batch_index=0) == [None, 0, 1, 1, 1, 2, 2, 3, 3, 4, None]

@pytest.mark.parametrize("keep_endpoints", [False, True])
def test_extract(tokenizer, model, keep_endpoints):
    """
    Each word gets the vector of its own last piece, not of the space after it
    """
    sentences = [spaced("มี ", "คน ", "ที่"), spaced("มี")]
    features = extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, sentences, "cpu", keep_endpoints=keep_endpoints)

    tokenized = tokenize_wangchanberta(tokenizer, sentences)
    assert pieces(tokenizer, tokenized) == ["<s>", "▁มี", "<_>", "▁", "คน", "<_>", "▁ที่", "</s>"]
    with torch.no_grad():
        hidden = model(torch.tensor(tokenized['input_ids']), attention_mask=torch.tensor(tokenized['attention_mask']), output_hidden_states=True).hidden_states
    expected = cloned_feature(hidden)
    positions = [[0, 1, 4, 6, 7], [0, 1, 2]] if keep_endpoints else [[1, 4, 6], [1]]
    for feature, vectors, position in zip(features, expected, positions):
        assert torch.allclose(feature, vectors[position], atol=1e-5)

def test_extract_unknown_spaces(tokenizer, model):
    """
    Words which are just a str, such as from other annotators, are the same as words with no spaces
    """
    words = ["มี", "BTS", "ที่"]
    features = extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, [words], "cpu", keep_endpoints=False)
    expected = extract_bert_embeddings(WANGCHANBERTA, tokenizer, model, [spaced(*words)], "cpu", keep_endpoints=False)
    assert torch.equal(features[0], expected[0])

    tokenized = tokenize_wangchanberta(tokenizer, [words])
    assert pieces(tokenizer, tokenized) == ["<s>", "▁มี", "▁", "bts", "▁ที่", "</s>"]

def test_other_transformer(tokenizer, model):
    """
    Other transformers get the usual input
    """
    sentence = ["มี", "BTS", "ที่"]
    features = extract_bert_embeddings("fake/thai-roberta", tokenizer, model, [sentence], "cpu", keep_endpoints=False)
    ids = tokenizer([sentence], is_split_into_words=True, return_tensors="pt").input_ids
    assert tokenizer.convert_ids_to_tokens(ids[0]) == ["<s>", "▁มี", "▁", "<unk>", "▁ที่", "</s>"]
    with torch.no_grad():
        expected = cloned_feature(model(ids, output_hidden_states=True).hidden_states)[0]
    assert torch.allclose(features[0], expected[[1, 3, 4]], atol=1e-5)
