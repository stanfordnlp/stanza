import pytest
import torch

from stanza.models.common.bert_embedding import load_bert, load_tokenizer, extract_bert_embeddings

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

    def test_hub_kernels_disabled(self):
        """
        load_bert turns off Hub kernels, so train() leaves the model's own layers in place
        """
        model, _ = load_bert(BERT_MODEL)
        model.train()
        assert not getattr(model, "use_kernels", False)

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

def test_robbert_2023_tokenizer():
    """
    The robbert-2023 tokenizer.json splits words at punctuation before
    the ByteLevel step, with each piece getting its own space marker,
    which the RobertaTokenizer named in its tokenizer_config.json leaves
    out.  This checks that the loaded tokenizer splits words that way,
    and that the special tokens and max length come from the model's configs
    """
    tokenizer = load_tokenizer("DTAI-KULeuven/robbert-2023-dutch-large")
    tokenized = tokenizer([["auto's", "d.w.z."]], is_split_into_words=True, add_special_tokens=False)
    pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
    assert pieces == ["\u0120auto", "\u0120", "'", "\u0120s",
                      "\u0120d", "\u0120", ".", "\u0120w", "\u0120", ".", "\u0120z", "\u0120", "."]
    assert tokenizer.cls_token_id == 0
    assert tokenizer.pad_token_id == 1
    assert tokenizer.sep_token_id == 3
    assert tokenizer.model_max_length == 512

def test_indobert_lite_tokenizer():
    """
    The IndoBERT-lite models are ALBERT models with a BERT vocab.txt.
    Loaded as ALBERT tokenizers, every word becomes an unknown token
    (or loading fails, depending on the transformers version), so this
    checks that the words are split into pieces from the vocab.txt
    """
    tokenizer = load_tokenizer("indobenchmark/indobert-lite-base-p1")
    tokenized = tokenizer([["Saya", "makan", "nasi", "."]], is_split_into_words=True, add_special_tokens=False)
    pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
    assert tokenizer.unk_token not in pieces
    assert "saya" in pieces

def test_albert_swedish_tokenizer():
    """
    KBLab/albert-base-swedish-cased-alpha has a SentencePiece BPE model.
    Built as a Unigram model, it splits words into much smaller pieces,
    so this checks that common words stay whole
    """
    tokenizer = load_tokenizer("KBLab/albert-base-swedish-cased-alpha")
    tokenized = tokenizer([["Ett", "av", "de", "viktigaste"]], is_split_into_words=True, add_special_tokens=False)
    pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
    assert pieces == ["\u2581Ett", "\u2581av", "\u2581de", "\u2581viktigaste"]

def test_rinna_unk_id():
    """
    rinna/japanese-roberta-base has <unk> at id 0 and </s> at id 2.
    Words with characters missing from its vocabulary, such as "ED",
    should get <unk> rather than </s>
    """
    tokenizer = load_tokenizer("rinna/japanese-roberta-base")
    ids = tokenizer([["ED"]], is_split_into_words=True, add_special_tokens=False)["input_ids"][0]
    assert tokenizer.unk_token_id in ids
    assert tokenizer.eos_token_id not in ids

def test_muril_vocab_txt():
    """
    google/muril-base-cased has the piece "छ\u202f" on line 38080 of its
    vocab.txt, as well as the piece "छ".  Each keeps its own id
    """
    tokenizer = load_tokenizer("google/muril-base-cased")
    assert tokenizer.convert_tokens_to_ids("छ\u202f") == 38080
    assert tokenizer.convert_tokens_to_ids("छ") not in (38080, tokenizer.unk_token_id)
