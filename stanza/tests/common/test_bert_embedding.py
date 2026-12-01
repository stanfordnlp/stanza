import pytest
import torch

from stanza.models.common.bert_embedding import load_bert, extract_bert_embeddings

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

BERT_MODEL = "hf-internal-testing/tiny-bert"

@pytest.fixture(scope="module")
def tiny_bert():
    m, t = load_bert(BERT_MODEL)
    return m, t

def test_load_bert(tiny_bert):
    """
    Empty method that just tests loading the bert
    """
    m, t = tiny_bert

def test_run_bert(tiny_bert):
    m, t = tiny_bert
    device = next(m.parameters()).device
    extract_bert_embeddings(BERT_MODEL, t, m, [["This", "is", "a", "test"]], device, True)

def test_run_bert_empty_word(tiny_bert):
    m, t = tiny_bert
    device = next(m.parameters()).device
    foo = extract_bert_embeddings(BERT_MODEL, t, m, [["This", "is", "-", "a", "test"]], device, True)
    bar = extract_bert_embeddings(BERT_MODEL, t, m, [["This", "is", "", "a", "test"]], device, True)

    assert len(foo) == 1
    assert torch.allclose(foo[0], bar[0])

class TestLoadBert:
    def test_loads_model_and_tokenizer(self):
        model, tokenizer = load_bert(BERT_MODEL)
        assert model is not None
        assert tokenizer is not None

    def test_none_model_name_returns_none(self):
        model, tokenizer = load_bert(None)
        assert model is None
        assert tokenizer is None

    # Note: some decoder-style models (LLaMA, GPT) set use_cache=False
    # automatically when gradient_checkpointing_enable() is called, because
    # their KV cache is incompatible with gradient checkpointing during
    # training.  Encoder-only models like BERT and ELECTRA don't use the KV
    # cache during the forward pass, so transformers leaves use_cache
    # unchanged for them.  There is nothing to test or enforce here on the
    # load_bert side -- the behaviour is entirely within transformers.
    def test_gradient_checkpointing_disabled_by_default(self):
        from stanza.models.common.bert_embedding import load_bert
        model, _ = load_bert(BERT_MODEL)
        assert not model.is_gradient_checkpointing

    def test_gradient_checkpointing_enabled_when_requested(self):
        from stanza.models.common.bert_embedding import load_bert
        model, _ = load_bert(BERT_MODEL, enable_gradient_checkpointing=True)
        assert model.is_gradient_checkpointing

    def test_gradient_checkpointing_false_explicit(self):
        from stanza.models.common.bert_embedding import load_bert
        model, _ = load_bert(BERT_MODEL, enable_gradient_checkpointing=False)
        assert not model.is_gradient_checkpointing

def test_layer_mix_trains_when_detached(tiny_bert):
    """
    With detach=True, the transformer gets no gradient, but the bert_layer_mix still should
    """
    m, t = tiny_bert
    device = next(m.parameters()).device
    num_layers = m.config.num_hidden_layers + 1
    bert_layer_mix = torch.nn.Linear(num_layers, 1, bias=False)
    torch.nn.init.uniform_(bert_layer_mix.weight)

    m.zero_grad(set_to_none=True)
    features = extract_bert_embeddings(BERT_MODEL, t, m, [["This", "is", "a", "test"]], device, False, detach=True, bert_layer_mix=bert_layer_mix)
    sum(x.sum() for x in features).backward()
    assert bert_layer_mix.weight.grad is not None
    assert torch.any(bert_layer_mix.weight.grad != 0.0)
    assert all(p.grad is None for p in m.parameters())

def test_layer_mix_no_grad(tiny_bert):
    """
    Under torch.no_grad, as at inference time, the layer mix should not build a graph
    """
    m, t = tiny_bert
    device = next(m.parameters()).device
    num_layers = m.config.num_hidden_layers + 1
    bert_layer_mix = torch.nn.Linear(num_layers, 1, bias=False)

    with torch.no_grad():
        features = extract_bert_embeddings(BERT_MODEL, t, m, [["This", "is", "a", "test"]], device, False, detach=True, bert_layer_mix=bert_layer_mix)
    assert not features[0].requires_grad

from stanza.models.common.bert_embedding import PiecePooling, build_word_pieces, PIECE_POOLING_METHODS

def test_build_word_pieces():
    word_ids = [None, 0, 1, 1, 1, 2, None, None]
    assert build_word_pieces(["a", "b", "c"], word_ids, False) == [[1], [2, 3, 4], [5]]
    assert build_word_pieces(["a", "b", "c"], word_ids, True) == [[0], [1], [2, 3, 4], [5], [6]]

def build_pooling_features():
    torch.manual_seed(1000)
    features = torch.randn(2, 7, 5)
    word_pieces = [[[1], [2, 3, 4], [5]],
                   [[1, 2], [3]]]
    return features, word_pieces

@pytest.mark.parametrize("method", ["last", "first", "max"])
def test_simple_pooling(method):
    features, word_pieces = build_pooling_features()
    pooled = PiecePooling(method, 5)(features, word_pieces)
    assert [x.shape for x in pooled] == [(3, 5), (2, 5)]
    for sentence_idx, sentence in enumerate(word_pieces):
        for word_idx, pieces in enumerate(sentence):
            vectors = features[sentence_idx, pieces]
            if method == 'last':
                expected = vectors[-1]
            elif method == 'first':
                expected = vectors[0]
            else:
                expected = vectors.max(dim=0).values
            assert torch.equal(pooled[sentence_idx][word_idx], expected)

def test_attn_pooling():
    features, word_pieces = build_pooling_features()
    pooling = PiecePooling('attn', 5)
    pooled = pooling(features, word_pieces)
    # single piece words are unchanged
    assert torch.allclose(pooled[0][0], features[0, 1])
    assert torch.allclose(pooled[1][1], features[1, 3])
    # at the start, a multi piece word is a weighted sum mostly on the last piece
    weights = torch.softmax(torch.tensor([0.0, 0.0, pooling.last_bias.item()]), dim=0)
    assert weights[-1] > 0.9
    assert torch.allclose(pooled[0][1], (weights.unsqueeze(1) * features[0, 2:5]).sum(dim=0), atol=1e-6)

    # the padding of the shorter words is not counted
    with torch.no_grad():
        pooling.query.fill_(1.0)
        pooling.last_bias.fill_(0.0)
    pooled = pooling(features, word_pieces)
    for sentence_idx, sentence in enumerate(word_pieces):
        for word_idx, pieces in enumerate(sentence):
            vectors = features[sentence_idx, pieces]
            weights = torch.softmax(vectors.sum(dim=1), dim=0)
            assert torch.allclose(pooled[sentence_idx][word_idx], (weights.unsqueeze(1) * vectors).sum(dim=0), atol=1e-6)

def test_lstm_pooling():
    features, word_pieces = build_pooling_features()
    pooling = PiecePooling('lstm', 5)
    pooled = pooling(features, word_pieces)
    # starts out exactly as the last piece
    last = PiecePooling('last', 5)(features, word_pieces)
    for x, y in zip(pooled, last):
        assert torch.equal(x, y)
    # each word is the same no matter what other words are in the batch
    with torch.no_grad():
        torch.nn.init.normal_(pooling.output.weight)
    pooled = pooling(features, word_pieces)
    for sentence_idx, sentence in enumerate(word_pieces):
        for word_idx, pieces in enumerate(sentence):
            alone = pooling(features[sentence_idx:sentence_idx+1], [[pieces]])[0][0]
            assert torch.allclose(pooled[sentence_idx][word_idx], alone, atol=1e-6)

@pytest.mark.parametrize("keep_endpoints", [False, True])
def test_last_pooling_matches_default(tiny_bert, keep_endpoints):
    """
    PiecePooling('last') gives the same vectors as the default extraction
    """
    m, t = tiny_bert
    device = next(m.parameters()).device
    data = [["This", "is", "a", "untokenizable", "test"], ["Unremarkable", "sentences", "too"]]
    default = extract_bert_embeddings(BERT_MODEL, t, m, data, device, keep_endpoints)
    pooled = extract_bert_embeddings(BERT_MODEL, t, m, data, device, keep_endpoints, piece_pooling=PiecePooling('last', m.config.hidden_size))
    for x, y in zip(default, pooled):
        assert torch.allclose(x, y)

@pytest.mark.parametrize("method", PIECE_POOLING_METHODS)
def test_pooling_gradients(tiny_bert, method):
    """
    The pooling parameters get a gradient, even when the transformer is detached
    """
    m, t = tiny_bert
    device = next(m.parameters()).device
    data = [["This", "is", "a", "untokenizable", "test"]]
    pooling = PiecePooling(method, m.config.hidden_size).to(device)
    features = extract_bert_embeddings(BERT_MODEL, t, m, data, device, True, detach=True, piece_pooling=pooling)
    assert features[0].shape == (len(data[0]) + 2, m.config.hidden_size)
    if method in ('attn', 'lstm'):
        sum(x.sum() for x in features).backward()
        assert all(p.grad is not None for p in pooling.parameters())
