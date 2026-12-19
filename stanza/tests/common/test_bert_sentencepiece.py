"""
Test that tokenizers built from a SentencePiece model split words the way SentencePiece does

The models are trained here on a small made up corpus, so the tests do
not need to download anything.  SentencePiece itself is the reference:
the tokenizer from load_tokenizer should give the same pieces as
SentencePieceProcessor for each sentence.
"""

import json
import random
import shutil

import pytest
import sentencepiece as spm
import transformers

from stanza.models.common.bert_embedding import load_tokenizer, sentencepiece_bpe_merges

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

SYLLABLES = ["kib", "butz", "grund", "arna", "ska", "ll", "ly", "da", "fa", "der", "vik", "tig", "aste",
             "le", "den", "gö", "te", "borg", "stock", "holm", "sven", "ett", "av", "de", "din", "hus",
             "båt", "ö", "är", "ning", "ar", "na", "het", "lig"]

def make_sentences(num_sentences, seed):
    generator = random.Random(seed)
    def word():
        return "".join(generator.choice(SYLLABLES) for _ in range(generator.randint(1, 4)))
    sentences = []
    for _ in range(num_sentences):
        words = [word() for _ in range(10)]
        words[0] = words[0].capitalize()
        sentences.append(" ".join(words) + " .")
    return sentences

def write_albert_model(path, model_type, user_defined_symbols=()):
    """
    Train a SentencePiece model of the given type and write it as an ALBERT model which keeps case and accents
    """
    path.mkdir()
    corpus = path / "corpus.txt"
    with open(corpus, "w", encoding="utf-8") as fout:
        fout.write("\n".join(make_sentences(2000, 1)))
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(path / "spiece"), vocab_size=300,
                                   model_type=model_type, minloglevel=2, character_coverage=1.0,
                                   pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
                                   control_symbols=["[CLS]", "[SEP]", "[MASK]"],
                                   user_defined_symbols=list(user_defined_symbols))
    with open(path / "config.json", "w", encoding="utf-8") as fout:
        json.dump({"model_type": "albert", "architectures": ["AlbertModel"]}, fout)
    with open(path / "tokenizer_config.json", "w", encoding="utf-8") as fout:
        json.dump({"tokenizer_class": "AlbertTokenizer", "do_lower_case": False, "keep_accents": True}, fout)
    return str(path)

def check_matches_sentencepiece(model_dir):
    processor = spm.SentencePieceProcessor(model_file=model_dir + "/spiece.model")
    tokenizer = load_tokenizer(model_dir)
    for sentence in make_sentences(50, 2):
        tokenized = tokenizer([sentence.split()], is_split_into_words=True, add_special_tokens=False)
        pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
        assert pieces == processor.encode(sentence, out_type=str)
    return tokenizer

def model_type(tokenizer):
    return json.loads(tokenizer.backend_tokenizer.to_str())["model"]["type"]

def test_bpe_model(tmp_path):
    """
    A SentencePiece BPE model gives a BPE tokenizer which splits words as SentencePiece does
    """
    tokenizer = check_matches_sentencepiece(write_albert_model(tmp_path / "bpe", "bpe"))
    assert model_type(tokenizer) == "BPE"

def test_unigram_model(tmp_path):
    """
    A SentencePiece Unigram model stays a Unigram tokenizer
    """
    tokenizer = check_matches_sentencepiece(write_albert_model(tmp_path / "unigram", "unigram"))
    assert model_type(tokenizer) == "Unigram"

def test_bpe_user_defined_symbols(tmp_path):
    """
    The user defined symbols of a SentencePiece BPE model stay whole

    The sentences end with a word which is only ".", a user defined
    symbol here.  It is the piece "." without a space marker before
    it, which is how SentencePiece splits the sentence when the "." is
    attached to the word before it
    """
    model_dir = write_albert_model(tmp_path / "bpe", "bpe", user_defined_symbols=["."])
    processor = spm.SentencePieceProcessor(model_file=model_dir + "/spiece.model")
    tokenizer = load_tokenizer(model_dir)
    assert model_type(tokenizer) == "BPE"
    for sentence in make_sentences(50, 2):
        tokenized = tokenizer([sentence.split()], is_split_into_words=True, add_special_tokens=False)
        pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
        assert sentence.endswith(" .")
        assert pieces == processor.encode(sentence[:-2] + ".", out_type=str)
        assert pieces[-1] == "."

def write_unk_first_model(path, tokenizer_class):
    """
    Train a SentencePiece Unigram model with <unk> at id 0, as in the rinna models, and write it for tokenizer_class
    """
    path.mkdir()
    corpus = path / "corpus.txt"
    with open(corpus, "w", encoding="utf-8") as fout:
        fout.write("\n".join(make_sentences(2000, 1)))
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(path / "spiece"), vocab_size=300,
                                   model_type="unigram", minloglevel=2, character_coverage=1.0,
                                   unk_id=0, pad_id=1, bos_id=2, eos_id=3)
    # each class looks for its SentencePiece model by its own file name
    vocab_file = getattr(transformers, tokenizer_class).vocab_files_names["vocab_file"]
    if vocab_file != "spiece.model":
        shutil.copy(path / "spiece.model", path / vocab_file)
    with open(path / "tokenizer_config.json", "w", encoding="utf-8") as fout:
        json.dump({"tokenizer_class": tokenizer_class, "unk_token": "<unk>", "pad_token": "<pad>",
                   "bos_token": "<s>", "eos_token": "</s>", "extra_ids": 0}, fout)
    return str(path)

@pytest.mark.parametrize("tokenizer_class", ["T5Tokenizer", "RemBertTokenizer"])
def test_unk_id(tmp_path, tokenizer_class):
    """
    Unknown characters become the unk_token of the vocabulary, wherever it is

    Here <unk> is id 0 and <s> is id 2, the id some tokenizer classes use for unknown pieces
    """
    model_dir = write_unk_first_model(tmp_path / tokenizer_class, tokenizer_class)
    processor = spm.SentencePieceProcessor(model_file=model_dir + "/spiece.model")
    tokenizer = load_tokenizer(model_dir)
    assert tokenizer.unk_token_id == 0
    words = ["Kibbutz", "XYZ", "grundarna"]
    ids = tokenizer([words], is_split_into_words=True, add_special_tokens=False)["input_ids"][0]
    assert 0 in ids
    assert ids == processor.encode(" ".join(words))

def test_tokenizer_json_unk_id(tmp_path):
    """
    A Unigram tokenizer from a tokenizer.json keeps the unknown id written there

    As in almanach/camembert-base, <unk> is at id 4, but the model in
    tokenizer.json sends unknown pieces to id 3
    """
    from tokenizers import Tokenizer
    from tokenizers.models import Unigram
    from tokenizers.pre_tokenizers import Metaspace

    vocab = [("<s>NOTUSED", 0.0), ("<pad>", 0.0), ("</s>NOTUSED", 0.0), ("<unk>NOTUSED", 0.0), ("<unk>", 0.0),
             ("\u2581", -2.0), ("\u2581kib", -3.0), ("butz", -3.0), ("k", -5.0), ("i", -5.0), ("b", -5.0)]
    backend = Tokenizer(Unigram(vocab, unk_id=3))
    backend.pre_tokenizer = Metaspace()
    model_dir = tmp_path / "unk_in_json"
    model_dir.mkdir()
    backend.save(str(model_dir / "tokenizer.json"))
    with open(model_dir / "tokenizer_config.json", "w", encoding="utf-8") as fout:
        json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "pad_token": "<pad>"}, fout)

    tokenizer = load_tokenizer(str(model_dir))
    assert tokenizer.unk_token_id == 4
    ids = tokenizer([["kibbutz", "XYZ"]], is_split_into_words=True, add_special_tokens=False)["input_ids"][0]
    assert ids[-1] == 3
    assert 4 not in ids

def test_bpe_merges():
    """
    Merges are ranked by the score of the piece they build.  A piece
    which can be split more than one way gets a merge for each split,
    with the longer left piece first
    """
    scores = [("a", 0.0), ("b", 0.0), ("c", 0.0), ("ab", -1.0), ("abc", -3.0), ("bc", -2.0)]
    vocab = {piece: idx for idx, (piece, _) in enumerate(scores)}
    assert sentencepiece_bpe_merges(vocab, scores) == [("a", "b"), ("b", "c"), ("ab", "c"), ("a", "bc")]
