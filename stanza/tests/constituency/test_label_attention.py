"""
Tests for the conparser's label attention module
"""

import pytest
import torch

from stanza.models.constituency.label_attention import BatchIndices, LabelAttentionModule

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

D_MODEL = 96
D_POSITIONAL = 32

def build_module(q_as_matrix, combine_as_self, partitioned):
    return LabelAttentionModule(D_MODEL, None, 16, 16, d_l=4, d_proj=16, combine_as_self=combine_as_self,
                                use_resdrop=True, q_as_matrix=q_as_matrix, residual_dropout=0.0, attention_dropout=0.0,
                                d_positional=D_POSITIONAL, d_ff=64, relu_dropout=0.0, lattn_partitioned=partitioned)

@pytest.mark.parametrize("q_as_matrix", [False, True])
@pytest.mark.parametrize("combine_as_self", [False, True])
@pytest.mark.parametrize("partitioned", [False, True])
def test_batch_invariant(q_as_matrix, combine_as_self, partitioned):
    """
    In eval mode, each sentence gets the same output alone or batched with other sentences
    """
    torch.manual_seed(1234)
    module = build_module(q_as_matrix, combine_as_self, partitioned).eval()
    sentences = [torch.randn(n, D_MODEL) for n in (5, 9, 3, 7)]
    with torch.no_grad():
        batched = module(sentences, None)
        for sentence, output in zip(sentences, batched):
            alone = module([sentence], None)[0]
            assert output.shape == (sentence.shape[0], module.output_size)
            assert torch.allclose(alone, output, atol=1e-5)

def test_label_queries():
    """
    With learned query vectors, label l of every sentence in a batch uses query l

    Setting one label's query to 0 makes its attention uniform over the
    words, so that label's value is the mean of the sentence's values,
    whichever position the sentence has in the batch
    """
    torch.manual_seed(1234)
    module = build_module(q_as_matrix=False, combine_as_self=False, partitioned=False).eval()
    attention = module.label_attention
    with torch.no_grad():
        attention.w_qs[2].zero_()
    sentences = [torch.randn(n, D_MODEL) for n in (5, 9, 3, 7)]

    q_s, k_s, v_s = attention.split_qkv_packed(torch.cat(sentences))
    batch_idxs = torch.cat([torch.full((len(s),), i) for i, s in enumerate(sentences)]).numpy()
    q_padded, k_padded, v_padded, attn_mask, output_mask = attention.pad_and_rearrange(q_s, k_s, v_s, BatchIndices(batch_idxs, 'cpu'))
    with torch.no_grad():
        outputs, attns = attention.attention(q_padded, k_padded, v_padded, attn_mask=attn_mask)
    # rows are label-major: label * batch_size + sentence
    for sentence_idx, sentence in enumerate(sentences):
        row = 2 * len(sentences) + sentence_idx
        expected = torch.full((len(sentence),), 1.0 / len(sentence))
        assert torch.allclose(attns[row, 0, :len(sentence)], expected)
