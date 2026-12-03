"""
Test counting the transformer pieces of the words in a treebank
"""

from collections import Counter
import os

import pytest

from stanza.models.common.bert_embedding import load_tokenizer
from stanza.models.constituency import tree_reader
from stanza.tests.constituency import test_trainer
from stanza.utils.constituency import count_word_pieces

pytestmark = [pytest.mark.pipeline, pytest.mark.travis]

MODEL_NAME = 'hf-internal-testing/tiny-bert'

@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer(MODEL_NAME)

@pytest.fixture
def treebank_file(tmp_path):
    filename = str(tmp_path / "en_test_train.mrg")
    with open(filename, "w", encoding="utf-8") as fout:
        fout.write(test_trainer.TREEBANK)
    return filename

def test_count_treebank(treebank_file, tokenizer):
    """
    The counts should match tokenizing each word by itself, as wordpiece doesn't depend on the neighboring words
    """
    result = count_word_pieces.count_treebank(treebank_file, tokenizer)
    words = [word for tree in tree_reader.read_treebank(treebank_file) for word in tree.leaf_labels()]
    expected = Counter(len(count_word_pieces.word_pieces(tokenizer, word)) for word in words)
    assert result['histogram'] == expected
    assert result['sentences'] == len(tree_reader.read_treebank(treebank_file))
    assert result['blank'] == 0
    assert set(result['multi_piece_words']) == set(word for word in words if len(count_word_pieces.word_pieces(tokenizer, word)) > 1)

def test_blank_words(tokenizer):
    """
    A word which the tokenizer turns into nothing is counted, then replaced as in extract_base_embeddings
    """
    counts, blank = count_word_pieces.piece_counts(tokenizer, [["the", "­", "cat"]])
    assert blank == 1
    assert all(x > 0 for x in counts[0])

def test_main(treebank_file, capsys):
    count_word_pieces.main([treebank_file, '--bert_model', MODEL_NAME, '--show', '2'])
    output = capsys.readouterr().out
    lines = output.split("\n")
    assert lines[0].startswith("| treebank | transformer |")
    assert lines[2].startswith("| en_test_train | %s |" % MODEL_NAME)
    assert "en_test_train: most frequent multi-piece words" in output

def test_unsupported_model(treebank_file, capsys):
    count_word_pieces.main([treebank_file, '--bert_model', 'vinai/phobert-base'])
    output = capsys.readouterr().out
    assert "piece pooling is not implemented" in output

def test_language_from_filename():
    assert count_word_pieces.language_from_filename("data/constituency/zh-hans_ctb-51_train.mrg") == "zh-hans"
    assert count_word_pieces.language_from_filename("en_ptb3-revised_dev.mrg") == "en"
