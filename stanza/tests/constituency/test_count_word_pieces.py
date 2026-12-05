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
    count_word_pieces.main([treebank_file, '--bert_model', 'xlnet-base-cased'])
    output = capsys.readouterr().out
    assert "this script does not count pieces" in output

class FakePhobertTokenizer:
    """
    Splits words into pieces of 3 characters, marking each piece but the last with @@, as fastBPE does

    A word containing ! is left with a trailing @@ on its last piece,
    which runs it into the next word
    """
    bos_token_id = 0
    eos_token_id = 2

    def tokenize(self, sentence):
        pieces = []
        for word in sentence.split(" "):
            chunks = [word[i:i+3] for i in range(0, len(word), 3)]
            if "!" in word:
                pieces.extend(chunk + "@@" for chunk in chunks)
            else:
                pieces.extend([chunk + "@@" for chunk in chunks[:-1]] + chunks[-1:])
        return pieces

    def convert_tokens_to_ids(self, tokens):
        return [5] * len(tokens)

def test_phobert_counts():
    tokenizer = FakePhobertTokenizer()
    counts = count_word_pieces.phobert_piece_counts("vinai/phobert-base", tokenizer, [["Hà Nội", "đẹplắm", "quá"], ["ab", "c!", "d"]])
    # spaces become _ before tokenizing: Hà_Nội is 2 pieces, đẹplắm 2, quá 1
    assert counts[0] == [2, 2, 1]
    # c! runs into d, so the pieces split into 2 words for a 3 word sentence
    assert counts[1] is None

def test_phobert_count_treebank(treebank_file):
    tokenizer = FakePhobertTokenizer()
    result = count_word_pieces.count_treebank(treebank_file, tokenizer, "vinai/phobert-base")
    words = [word for tree in tree_reader.read_treebank(treebank_file) for word in tree.leaf_labels()]
    expected = Counter((len(word) + 2) // 3 for word in words)
    assert result['histogram'] == expected
    assert result['sentences'] == len(tree_reader.read_treebank(treebank_file))
    assert count_word_pieces.word_pieces(tokenizer, "đẹplắm", "vinai/phobert-base") == ["đẹp@@", "lắm"]

def test_language_from_filename():
    assert count_word_pieces.language_from_filename("data/constituency/zh-hans_ctb-51_train.mrg") == "zh-hans"
    assert count_word_pieces.language_from_filename("en_ptb3-revised_dev.mrg") == "en"
