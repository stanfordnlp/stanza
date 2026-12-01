"""
Tests for the rinna tokenization of the transformer embeddings

The fixture is a small SentencePiece-style tokenizer, built the way
the fast tokenizer of rinna/japanese-roberta-base is: a Unigram model
with NFKC normalization, a Metaspace pre-tokenizer which puts ▁ before
each word, and </s> at the end.  As with rinna, its vocabulary has
pieces such as ▁ある which merge the space marker into a word.
"""

import pytest
import torch

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, decoders
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaModel

from stanza.models.common.bert_embedding import PiecePooling, cloned_feature, extract_bert_embeddings, tokenize_rinna

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

SPECIALS = ["[CLS]", "</s>", "<unk>", "<pad>"]
PIECES = ["▁", "英国", "外務", "大臣", "で", "▁ある", "ある", "▁その", "その", "nhs", "N", "H", "S", "。", "の", "議員", "-"]

RINNA = "rinna/japanese-roberta-base"
OTHER = "fake/japanese-roberta"

def build_rinna_like_tokenizer():
    vocab = [(piece, 0.0) for piece in SPECIALS] + [(piece, -1.0 - 0.01 * idx) for idx, piece in enumerate(PIECES)]
    tk = Tokenizer(models.Unigram(vocab, unk_id=2, byte_fallback=False))
    tk.normalizer = normalizers.NFKC()
    tk.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tk.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tk.decoder = decoders.Metaspace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="</s>", pad_token="<pad>", cls_token="[CLS]")

@pytest.fixture(scope="module")
def tokenizer():
    return build_rinna_like_tokenizer()

@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(1234)
    config = RobertaConfig(vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=32, max_position_embeddings=64, pad_token_id=tokenizer.pad_token_id)
    return RobertaModel(config).eval()

SENTENCE = ["英国", "外務", "大臣", "で", "ある", "ＮＨＳ", "その", "。"]

def pieces(tokenizer, tokenized, idx=0):
    ids = [x for x, mask in zip(tokenized['input_ids'][idx], tokenized['attention_mask'][idx]) if mask]
    return tokenizer.convert_ids_to_tokens(ids)

def test_split_words_has_space_markers(tokenizer):
    """
    The fixture reproduces the problem: a bare ▁ before most words, and ▁ merged into others
    """
    tokenized = tokenizer(SENTENCE, is_split_into_words=True)
    split_pieces = tokenizer.convert_ids_to_tokens(tokenized.input_ids)
    assert split_pieces.count("▁") >= 5
    assert "▁ある" in split_pieces

def test_tokenize_rinna(tokenizer):
    """
    No space markers, ▁ある resegmented as ある, NHS lowercased, and [CLS] at the start
    """
    tokenized = tokenize_rinna(tokenizer, [SENTENCE])
    assert pieces(tokenizer, tokenized) == ["[CLS]", "英国", "外務", "大臣", "で", "ある", "nhs", "その", "。", "</s>"]
    assert tokenized.word_ids(batch_index=0) == [None, 0, 1, 2, 3, 4, 5, 6, 7, None]

def test_tokenize_padding(tokenizer):
    tokenized = tokenize_rinna(tokenizer, [SENTENCE, ["英国", "の", "議員"]])
    assert len(tokenized['input_ids'][0]) == len(tokenized['input_ids'][1])
    assert pieces(tokenizer, tokenized, 1) == ["[CLS]", "英国", "の", "議員", "</s>"]
    padding = len(tokenized['input_ids'][1]) - 5
    assert tokenized['input_ids'][1][5:] == [tokenizer.pad_token_id] * padding
    assert tokenized['attention_mask'][1][5:] == [0] * padding
    assert tokenized.word_ids(batch_index=1)[5:] == [None] * padding

def test_word_with_no_pieces(tokenizer):
    """
    A word which is only a space marker gets the pieces of "-", as fix_blank_tokens does, so every word has a piece
    """
    tokenized = tokenize_rinna(tokenizer, [["英国", " ", "議員"]])
    assert pieces(tokenizer, tokenized) == ["[CLS]", "英国", "-", "議員", "</s>"]

def test_extract_word_with_no_pieces(tokenizer, model):
    """
    A word with no pieces of its own still gets a vector, through the rinna tokenization
    """
    features = extract_bert_embeddings(RINNA, tokenizer, model, [["英国", " ", "議員"]], "cpu", keep_endpoints=False)
    assert features[0].shape == (3, 16)

def capture_position_ids(model):
    captured = []
    def hook(module, args, kwargs):
        captured.append(kwargs.get('position_ids'))
    handle = model.embeddings.register_forward_pre_hook(hook, with_kwargs=True)
    return captured, handle

def test_position_ids(tokenizer, model):
    """
    For rinna, the position ids start from 0.  Other models get the transformers default
    """
    captured, handle = capture_position_ids(model)
    try:
        extract_bert_embeddings(RINNA, tokenizer, model, [SENTENCE, ["英国", "の"]], "cpu", keep_endpoints=False)
        assert torch.equal(captured[-1][0], torch.arange(captured[-1].shape[1]))
        assert torch.equal(captured[-1][1], torch.arange(captured[-1].shape[1]))

        extract_bert_embeddings(OTHER, tokenizer, model, [SENTENCE], "cpu", keep_endpoints=False)
        assert captured[-1] is None
    finally:
        handle.remove()

@pytest.mark.parametrize("keep_endpoints", [False, True])
def test_extract_rinna(tokenizer, model, keep_endpoints):
    sentences = [SENTENCE, ["英国", "の", "議員"]]
    features = extract_bert_embeddings(RINNA, tokenizer, model, sentences, "cpu", keep_endpoints=keep_endpoints)
    extra = 2 if keep_endpoints else 0
    assert [f.shape for f in features] == [(len(s) + extra, 16) for s in sentences]

    # each word gets the vector of its last piece.  sentence 0 has one piece per word, after [CLS]
    tokenized = tokenize_rinna(tokenizer, sentences)
    ids = torch.tensor(tokenized['input_ids'])
    mask = torch.tensor(tokenized['attention_mask'])
    with torch.no_grad():
        hidden = model(ids, attention_mask=mask, position_ids=torch.arange(ids.shape[1]).expand(ids.shape[0], -1), output_hidden_states=True).hidden_states
    expected = cloned_feature(hidden)
    start = 0 if keep_endpoints else 1
    end = 10 if keep_endpoints else 9
    assert torch.allclose(features[0], expected[0, start:end], atol=1e-5)

@pytest.mark.parametrize("keep_endpoints", [False, True])
def test_rinna_pooling(tokenizer, model, keep_endpoints):
    """
    Piece pooling works with rinna: last matches the default, and max is the max over a word's pieces
    """
    sentences = [SENTENCE, ["英国外務", "大臣"]]
    default = extract_bert_embeddings(RINNA, tokenizer, model, sentences, "cpu", keep_endpoints=keep_endpoints)
    last = extract_bert_embeddings(RINNA, tokenizer, model, sentences, "cpu", keep_endpoints=keep_endpoints, piece_pooling=PiecePooling('last', 16))
    for x, y in zip(default, last):
        assert torch.allclose(x, y, atol=1e-6)

    pooled = extract_bert_embeddings(RINNA, tokenizer, model, sentences, "cpu", keep_endpoints=keep_endpoints, piece_pooling=PiecePooling('max', 16))
    tokenized = tokenize_rinna(tokenizer, sentences)
    pieces = [pos for pos, word_id in enumerate(tokenized.word_ids(batch_index=1)) if word_id == 0]
    assert len(pieces) == 2
    ids = torch.tensor(tokenized['input_ids'])
    mask = torch.tensor(tokenized['attention_mask'])
    with torch.no_grad():
        hidden = model(ids, attention_mask=mask, position_ids=torch.arange(ids.shape[1]).expand(ids.shape[0], -1), output_hidden_states=True).hidden_states
    expected = cloned_feature(hidden)[1, pieces].max(dim=0).values
    word_idx = 1 if keep_endpoints else 0
    assert torch.allclose(pooled[1][word_idx], expected, atol=1e-5)

def test_other_models_split_words(tokenizer, model):
    """
    Other transformers still get the tokenizer's own is_split_into_words pieces
    """
    tokenized = tokenizer([SENTENCE], is_split_into_words=True, padding="longest", return_attention_mask=True)
    ids = torch.tensor(tokenized['input_ids'])
    mask = torch.tensor(tokenized['attention_mask'])
    with torch.no_grad():
        hidden = model(ids, attention_mask=mask, output_hidden_states=True).hidden_states
    expected = cloned_feature(hidden)
    # last piece of each word
    word_ids = tokenized.word_ids(batch_index=0)
    last = [max(pos for pos, w in enumerate(word_ids) if w == word) for word in range(len(SENTENCE))]
    features = extract_bert_embeddings(OTHER, tokenizer, model, [SENTENCE], "cpu", keep_endpoints=False)
    assert torch.allclose(features[0], expected[0, last], atol=1e-5)
