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


class TestMaxLengthHandling:
    def test_get_model_max_length_clamps_oversized_tokenizer(self):
        from types import SimpleNamespace
        from stanza.models.common.bert_embedding import get_model_max_length

        bert_model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512, model_type="electra", pad_token_id=0))
        huge_tokenizer = SimpleNamespace(model_max_length=1000000000000000019884624838656)
        assert get_model_max_length(bert_model, huge_tokenizer) == 512

        roberta_model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=514, model_type="roberta", pad_token_id=1))
        assert get_model_max_length(roberta_model, huge_tokenizer) == 512

        short_tokenizer = SimpleNamespace(model_max_length=256)
        assert get_model_max_length(bert_model, short_tokenizer) == 256

    def test_build_cloned_features_chunks_when_tokenizer_max_length_unbounded(self):
        from types import SimpleNamespace
        from stanza.models.common.bert_embedding import build_cloned_features

        class BoundedDummyModel(torch.nn.Module):
            def __init__(self, max_pos=64, hidden_size=8):
                super().__init__()
                self.config = SimpleNamespace(max_position_embeddings=max_pos, model_type="electra", pad_token_id=0)
                self.max_pos = max_pos
                self.hidden_size = hidden_size

            def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
                if input_ids.shape[1] > self.max_pos:
                    raise IndexError(f"Sequence length {input_ids.shape[1]} exceeds max_position_embeddings {self.max_pos}")
                bsz, seq_len = input_ids.shape
                hidden = [torch.ones(bsz, seq_len, self.hidden_size) for _ in range(4)]
                return SimpleNamespace(hidden_states=hidden)

        model = BoundedDummyModel(max_pos=64, hidden_size=8)
        tokenizer = SimpleNamespace(model_max_length=1000000000000000019884624838656)
        seq_len = 150
        attention_tensor = torch.ones((2, seq_len), dtype=torch.long)
        id_tensor = torch.arange(seq_len).unsqueeze(0).expand(2, seq_len)

        out = build_cloned_features(model, tokenizer, attention_tensor, id_tensor, detach=True, bert_layer_mix=None, device="cpu")
        assert out.shape == (2, seq_len, 8)
