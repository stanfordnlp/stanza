"""
Test that sentences longer than a transformer's positions are split into pieces it can process

Uses small random models, saved with a tokenizer, so that nothing needs to be downloaded
"""

import pytest

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, CamembertConfig, CamembertModel, PreTrainedTokenizerFast

from stanza.models.common.bert_embedding import extract_bert_embeddings, limit_max_length

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def build_model(model_class, config_class, max_position_embeddings):
    config = config_class(vocab_size=10, hidden_size=8, num_hidden_layers=4, num_attention_heads=2, intermediate_size=16,
                          max_position_embeddings=max_position_embeddings, pad_token_id=1)
    return model_class(config).eval()

def build_tokenizer(model_max_length):
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "foo": 4}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    return PreTrainedTokenizerFast(tokenizer_object=tk, model_max_length=model_max_length,
                                   unk_token="<unk>", pad_token="<pad>", cls_token="<s>", sep_token="</s>")

@pytest.mark.parametrize("model_class,config_class,positions,original,expected",
                         [(CamembertModel, CamembertConfig, 32, 32, 30),       # such as WangchanBERTa
                          (CamembertModel, CamembertConfig, 34, 32, 32),       # such as RoBERTa
                          (BertModel, BertConfig, 32, 32, 32),
                          (BertModel, BertConfig, 32, int(1e30), 32),          # no max length in the tokenizer config
                          (BertModel, BertConfig, 32, 20, 20)])
def test_max_length(model_class, config_class, positions, original, expected):
    """
    The max length is what the model can process, and a sentence of any length around that is usable
    """
    model = build_model(model_class, config_class, positions)
    tokenizer = build_tokenizer(original)
    limit_max_length(model, tokenizer)
    assert tokenizer.model_max_length == expected

    # two of the pieces are the endpoints
    for length in list(range(expected - 4, expected + 4)) + [expected * 3]:
        features = extract_bert_embeddings("fake", tokenizer, model, [["foo"] * length, ["foo"]], "cpu", keep_endpoints=False)
        assert [len(x) for x in features] == [length, 1]
