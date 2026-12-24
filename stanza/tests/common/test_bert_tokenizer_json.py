"""
Tests for using the pre-tokenizer in tokenizer.json, and for building
tokenizers from tokenizer.json when the named class cannot load it

The tokenizers here are small ones trained on a few sentences and
saved to a temp directory, each mimicking the files of a real model,
so these tests need no downloads
"""

import json
import os

import pytest
import transformers

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import AutoTokenizer

from stanza.models.common import bert_embedding
from stanza.models.common.bert_embedding import load_tokenizer, prefix_space_settings, read_tokenizer_json

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

TEXT = ["De auto's van zo'n man, d.w.z. 1.000,50 euro, gaan naar het café.",
        "Dit is een e-mail over COVID19 en de ruïne van het kasteel.",
        "The quick brown fox jumps over the lazy dog's back."] * 20

GREEK_TEXT = ["καὶ οἱ Πάρθων δὲ βασιλεῖς ἐαρίζουσι μὲν ἐν Ῥάγαις , χειμάζουσι δὲ ἐν Βαβυλῶνι , ... τὸ λεῖπον τοῦ ἐνιαυτοῦ .",
              "χρῆται δὲ αὐταῖς καὶ παλλακίσιν ὁ βασιλεύς ... διὰ τῆς τῶν μηλοφόρων αὐλῆς ."] * 20

ROBERTA_CONFIG = {
    "tokenizer_class": "RobertaTokenizer",
    "add_prefix_space": False,
    "model_max_length": 512,
    "bos_token": "<s>",
    "eos_token": "</s>",
    "cls_token": "<s>",
    "sep_token": "</s>",
    "unk_token": "<unk>",
    "pad_token": "<pad>",
    "mask_token": "<mask>",
}

BERT_SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

def write_model(path, tokenizer, config):
    os.makedirs(path, exist_ok=True)
    tokenizer.save(os.path.join(path, "tokenizer.json"))
    with open(os.path.join(path, "tokenizer_config.json"), "w") as fout:
        json.dump(config, fout)
    return str(path)

def train_bpe(special_tokens, pre_tokenizer):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizer
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=special_tokens,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(TEXT, trainer)
    tokenizer.post_processor = processors.RobertaProcessing(("</s>", tokenizer.token_to_id("</s>")),
                                                            ("<s>", tokenizer.token_to_id("<s>")))
    return tokenizer

def train_wordpiece(normalizer, pre_tokenizer):
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizer
    if pre_tokenizer is not None:
        tokenizer.pre_tokenizer = pre_tokenizer
    tokenizer.train_from_iterator(TEXT, trainers.WordPieceTrainer(vocab_size=300, special_tokens=BERT_SPECIAL_TOKENS))
    tokenizer.post_processor = processors.BertProcessing(("[SEP]", tokenizer.token_to_id("[SEP]")), ("[CLS]", tokenizer.token_to_id("[CLS]")))
    return tokenizer

@pytest.fixture(scope="module")
def model_dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("tokenizers")
    dirs = {}

    # like DTAI-KULeuven/robbert-2023-dutch-large: words are split at
    # punctuation before the ByteLevel step, and the special tokens
    # are in a nonstandard order
    robbert = train_bpe(["<s>", "<pad>", "<unk>", "</s>", "<mask>"],
                        pre_tokenizers.Sequence([pre_tokenizers.Whitespace(),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=True),
                                                 pre_tokenizers.Punctuation(behavior="isolated")]))
    dirs["robbert"] = write_model(base / "robbert", robbert, ROBERTA_CONFIG)

    # like roberta-base: a plain ByteLevel step, which matches RobertaTokenizer
    roberta = train_bpe(["<s>", "<pad>", "</s>", "<unk>", "<mask>"], pre_tokenizers.ByteLevel(add_prefix_space=False))
    dirs["roberta"] = write_model(base / "roberta", roberta, ROBERTA_CONFIG)

    # like the sloberta models: a BPE vocabulary named as a CamembertTokenizer
    dirs["sloberta"] = write_model(base / "sloberta", roberta, dict(ROBERTA_CONFIG, tokenizer_class="CamembertTokenizer"))

    # like camembert/camembert-large: a Unigram vocabulary with a
    # Metaspace step, which CamembertTokenizer writes as WhitespaceSplit
    # then Metaspace
    camembert = Tokenizer(models.Unigram())
    camembert.normalizer = normalizers.NFKC()
    camembert.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    camembert.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    camembert.train_from_iterator(TEXT, trainers.UnigramTrainer(vocab_size=150, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"], unk_token="<unk>"))
    camembert.post_processor = processors.RobertaProcessing(("</s>", camembert.token_to_id("</s>")), ("<s>", camembert.token_to_id("<s>")))
    dirs["camembert"] = write_model(base / "camembert", camembert, dict(ROBERTA_CONFIG, tokenizer_class="CamembertTokenizer"))

    # do_lower_case in tokenizer_config.json turns on lowercasing,
    # which the tokenizer.json normalizer leaves off, and the file's
    # pre-tokenizer does not split words at punctuation, which the
    # BertTokenizer pre-tokenizer does
    bert = train_wordpiece(normalizers.BertNormalizer(lowercase=False, strip_accents=False), pre_tokenizers.WhitespaceSplit())
    dirs["bert"] = write_model(base / "bert", bert, {"tokenizer_class": "BertTokenizer", "do_lower_case": True, "model_max_length": 512})

    # like AiLab-IMCS-UL/lv-deberta-base: Metaspace marks the spaces,
    # and a ByteLevel step at the end only encodes the bytes
    latvian = Tokenizer(models.BPE())
    latvian.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always", split=True),
                                                     pre_tokenizers.Split(Regex("\u2581{0,1}\\d{1}"), behavior="isolated"),
                                                     pre_tokenizers.Split(Regex("\u2581{0,1}[^\\w\u2581]"), behavior="isolated"),
                                                     pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    latvian.decoder = decoders.ByteLevel()
    latvian.train_from_iterator(TEXT, trainers.BpeTrainer(vocab_size=400, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
                                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    latvian.post_processor = processors.BertProcessing(("[SEP]", latvian.token_to_id("[SEP]")), ("[CLS]", latvian.token_to_id("[CLS]")))
    dirs["latvian"] = write_model(base / "latvian", latvian,
                                  {"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 512,
                                   "cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]", "unk_token": "[UNK]", "mask_token": "[MASK]"})

    # like EMBEDDIA/litlat-bert: a BPE vocabulary with a Metaspace
    # step, named as an XLMRobertaTokenizer, which needs a Unigram
    # vocabulary and fails with a TypeError
    litlat = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True))
    litlat.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
    litlat.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")
    litlat.train_from_iterator(TEXT, trainers.BpeTrainer(vocab_size=200, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"]))
    litlat.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
                                                          special_tokens=[("<s>", 0), ("</s>", 2)])
    dirs["litlat"] = write_model(base / "litlat", litlat, dict(ROBERTA_CONFIG, tokenizer_class="XLMRobertaTokenizer"))

    # like lgessler/microbert-ancient-greek-m: NFD and lowercasing which
    # keep the accents, and a Whitespace pre-tokenizer, named as a
    # BertTokenizer, whose BertNormalizer would strip the accents
    greek = Tokenizer(models.WordPiece(unk_token="[UNK]", max_input_chars_per_word=100))
    greek.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase()])
    greek.pre_tokenizer = pre_tokenizers.Whitespace()
    greek.train_from_iterator(GREEK_TEXT, trainers.WordPieceTrainer(vocab_size=300, special_tokens=["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"]))
    greek.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                                         special_tokens=[("[CLS]", greek.token_to_id("[CLS]")), ("[SEP]", greek.token_to_id("[SEP]"))])
    dirs["greek"] = write_model(base / "greek", greek,
                                {"tokenizer_class": "BertTokenizer", "do_lower_case": True, "strip_accents": None, "tokenize_chinese_chars": True,
                                 "unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]", "cls_token": "[CLS]", "mask_token": "[MASK]"})

    # a tokenizer.json with no pre-tokenizer, as with LLaMA 2 models,
    # which mark spaces in the normalizer instead
    no_pre = train_wordpiece(normalizers.BertNormalizer(lowercase=False, strip_accents=False), None)
    dirs["no_pre_tokenizer"] = write_model(base / "no_pre_tokenizer", no_pre, {"tokenizer_class": "BertTokenizer", "do_lower_case": False, "model_max_length": 512})

    return dirs

def state(tokenizer):
    return json.loads(tokenizer.backend_tokenizer.to_str())

def word_pieces(tokenizer, words):
    tokenized = tokenizer([words], is_split_into_words=True, add_special_tokens=False)
    return tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])

def file_pieces(path, words):
    return read_tokenizer_json(path).encode(words, is_pretokenized=True, add_special_tokens=False).tokens

WORDS = ["auto's", "d.w.z.", "café"]

def test_uses_file_pre_tokenizer(model_dirs):
    """
    The pre-tokenizer from tokenizer.json is used, with the named class kept
    """
    path = model_dirs["robbert"]
    tokenizer = load_tokenizer(path)
    assert type(tokenizer).__name__.startswith("RobertaTokenizer")
    assert state(tokenizer)["pre_tokenizer"]["type"] == "Sequence"
    pieces = word_pieces(tokenizer, WORDS)
    assert pieces == file_pieces(path, WORDS)
    assert pieces[:4] == ["Ġauto", "Ġ", "'", "Ġs"]
    assert tokenizer.cls_token_id == 0
    assert tokenizer.pad_token_id == 1
    assert tokenizer.sep_token_id == 3
    assert tokenizer.model_max_length == 512

def test_turns_on_prefix_space(model_dirs):
    """
    A ByteLevel step from tokenizer.json gets the prefix space, so every word starts with a space marker
    """
    path = model_dirs["roberta"]
    tokenizer = load_tokenizer(path)
    assert type(tokenizer).__name__.startswith("RobertaTokenizer")
    assert state(tokenizer)["pre_tokenizer"]["add_prefix_space"] is True
    words = ["the", "dog", "jumps"]
    tokenized = tokenizer([words], is_split_into_words=True, add_special_tokens=False)
    word_ids = tokenized.word_ids(batch_index=0)
    pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
    first_pieces = [piece for idx, piece in enumerate(pieces) if idx == 0 or word_ids[idx] != word_ids[idx-1]]
    assert len(first_pieces) == len(words)
    assert all(piece.startswith("Ġ") for piece in first_pieces)

def test_equivalent_pre_tokenizer(model_dirs):
    """
    A class which writes an equivalent pre-tokenizer differently gets
    the one from tokenizer.json, and splits words the same way
    """
    path = model_dirs["camembert"]
    tokenizer = load_tokenizer(path)
    assert type(tokenizer).__name__.startswith("CamembertTokenizer")
    assert state(tokenizer)["pre_tokenizer"]["type"] == "Metaspace"
    assert word_pieces(tokenizer, WORDS) == file_pieces(path, WORDS)

def test_byte_level_after_metaspace(model_dirs):
    """
    When Metaspace marks the spaces, a ByteLevel step after it is left
    as it is, so no piece is a bare space marker
    """
    path = model_dirs["latvian"]
    tokenizer = load_tokenizer(path)
    words = ["auto's", "zo'n", "1.000,50", "café", "?!"]
    pieces = word_pieces(tokenizer, words)
    assert pieces == file_pieces(path, words)
    assert "\u0120" not in pieces
    pre_tokenizer = state(tokenizer)["pre_tokenizer"]
    assert pre_tokenizer["pretokenizers"][3]["add_prefix_space"] is False

def test_uses_file_normalizer(model_dirs):
    """
    A tokenizer.json normalizer which is not a BertNormalizer is used
    in place of the BertNormalizer the named class builds, so the
    accents are kept, and the Whitespace pre-tokenizer keeps ... together
    """
    path = model_dirs["greek"]
    tokenizer = load_tokenizer(path)
    assert state(tokenizer)["normalizer"]["type"] == "Sequence"
    assert state(tokenizer)["pre_tokenizer"]["type"] == "Whitespace"
    words = ["βασιλεῖς", "Ῥάγαις", "...", "λεῖπον"]
    assert word_pieces(tokenizer, words) == file_pieces(path, words)
    assert "..." in word_pieces(tokenizer, words)

def test_keeps_class_normalizer(model_dirs):
    """
    The normalizer from the named class is kept, as it follows
    tokenizer_config.json settings such as do_lower_case
    """
    path = model_dirs["bert"]
    tokenizer = load_tokenizer(path)
    assert type(tokenizer).__name__.startswith("BertTokenizer")
    assert state(tokenizer)["normalizer"]["lowercase"] is True
    assert state(tokenizer)["pre_tokenizer"]["type"] == "WhitespaceSplit"

def test_no_file_pre_tokenizer(model_dirs):
    """
    If tokenizer.json has no pre-tokenizer, the class's pre-tokenizer is kept

    Which pre-tokenizer the class has here depends on the transformers
    version: BertTokenizer in transformers 5 builds a BertPreTokenizer,
    whereas BertTokenizerFast in transformers 4 keeps the empty one
    from tokenizer.json
    """
    path = model_dirs["no_pre_tokenizer"]
    tokenizer = load_tokenizer(path)
    named = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
    assert state(tokenizer)["pre_tokenizer"] == state(named)["pre_tokenizer"]

def test_rebuilds_mismatched_model_type(model_dirs):
    """
    A BPE tokenizer.json named as a CamembertTokenizer is built from
    tokenizer.json, with a prefix space on every word
    """
    path = model_dirs["sloberta"]
    tokenizer = load_tokenizer(path)
    words = ["the", "dog", "jumps"]
    tokenized = tokenizer([words], is_split_into_words=True, add_special_tokens=False)
    word_ids = tokenized.word_ids(batch_index=0)
    pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
    first_pieces = [piece for idx, piece in enumerate(pieces) if idx == 0 or word_ids[idx] != word_ids[idx-1]]
    assert len(first_pieces) == len(words)
    assert all(piece.startswith("Ġ") for piece in first_pieces)

def test_rebuilds_mismatched_vocab_format(model_dirs):
    """
    A BPE tokenizer.json named as an XLMRobertaTokenizer is built from
    tokenizer.json, with a space marker on every word
    """
    path = model_dirs["litlat"]
    tokenizer = load_tokenizer(path)
    words = ["Labas", "rytas", "Labrīt", "morning"]
    assert word_pieces(tokenizer, words) == file_pieces(path, words)
    tokenized = tokenizer([words], is_split_into_words=True, add_special_tokens=False)
    word_ids = tokenized.word_ids(batch_index=0)
    pieces = tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0])
    first_pieces = [piece for idx, piece in enumerate(pieces) if idx == 0 or word_ids[idx] != word_ids[idx-1]]
    assert len(first_pieces) == len(words)
    assert all(piece.startswith("\u2581") for piece in first_pieces)
    assert tokenizer.cls_token_id == 0
    assert tokenizer.sep_token_id == 2

def test_no_tokenizer_json(tmp_path):
    assert read_tokenizer_json(str(tmp_path)) is None

def test_no_tokenizer_files(tmp_path):
    """
    A model with no tokenizer files, such as altsoph/bert-base-ancientgreek-uncased,
    is an error rather than a tokenizer which turns every word into [UNK]

    transformers 4 fails while loading it, and transformers 5.27.1 builds
    a tokenizer with only the special tokens, which load_tokenizer refuses
    """
    with open(tmp_path / "config.json", "w", encoding="utf-8") as fout:
        json.dump({"model_type": "bert", "architectures": ["BertModel"]}, fout)
    with pytest.raises(Exception) as excinfo:
        load_tokenizer(str(tmp_path))
    if int(transformers.__version__.split(".")[0]) >= 5:
        assert "no vocabulary besides its special tokens" in str(excinfo.value)

def test_prefix_space_settings():
    """
    The prefix space is turned on in the first ByteLevel or Metaspace step only
    """
    pre_tokenizer = {"type": "Sequence",
                     "pretokenizers": [{"type": "Whitespace"},
                                       {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
                                       {"type": "Punctuation", "behavior": "Isolated"}]}
    result = prefix_space_settings(pre_tokenizer)
    assert result["pretokenizers"][0] == {"type": "Whitespace"}
    assert result["pretokenizers"][1]["add_prefix_space"] is True
    assert result["pretokenizers"][2] == {"type": "Punctuation", "behavior": "Isolated"}
    # the original state is not changed
    assert pre_tokenizer["pretokenizers"][1]["add_prefix_space"] is False

    pre_tokenizer = {"type": "Sequence",
                     "pretokenizers": [{"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": True},
                                       {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
    result = prefix_space_settings(pre_tokenizer)
    assert result["pretokenizers"][0]["prepend_scheme"] == "always"
    assert result["pretokenizers"][1]["add_prefix_space"] is False

    pre_tokenizer = {"type": "Sequence",
                     "pretokenizers": [{"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never", "split": True},
                                       {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
    assert prefix_space_settings(pre_tokenizer) == pre_tokenizer

    pre_tokenizer = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    assert prefix_space_settings(pre_tokenizer)["add_prefix_space"] is True

def test_lowercase_input(tmp_path, monkeypatch):
    """
    A transformer in LOWERCASE_MODELS gets the same pieces for a word in any case
    """
    from tokenizers import ByteLevelBPETokenizer

    corpus = tmp_path / "corpus.txt"
    with open(corpus, "w", encoding="utf-8") as fout:
        fout.write("lietuvių kalba yra viena iš seniausių kalbų pasaulyje .\n" * 20)
    model_dir = tmp_path / "uncased_roberta"
    model_dir.mkdir()
    trainer = ByteLevelBPETokenizer()
    trainer.train(files=[str(corpus)], vocab_size=300, min_frequency=1,
                  special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    trainer.save_model(str(model_dir))
    with open(model_dir / "config.json", "w", encoding="utf-8") as fout:
        json.dump({"model_type": "roberta"}, fout)
    with open(model_dir / "tokenizer_config.json", "w", encoding="utf-8") as fout:
        json.dump({"tokenizer_class": "RobertaTokenizer", "add_prefix_space": False}, fout)

    def pieces(tokenizer, words):
        return tokenizer.convert_ids_to_tokens(tokenizer([words], is_split_into_words=True)["input_ids"][0])

    cased = load_tokenizer(str(model_dir))
    assert pieces(cased, ["Lietuvių", "kalba"]) != pieces(cased, ["lietuvių", "kalba"])

    monkeypatch.setattr(bert_embedding, "LOWERCASE_MODELS", (str(model_dir),))
    lowercased = load_tokenizer(str(model_dir))
    assert pieces(lowercased, ["Lietuvių", "KALBA"]) == pieces(lowercased, ["lietuvių", "kalba"])
    assert pieces(lowercased, ["lietuvių", "kalba"]) == pieces(cased, ["lietuvių", "kalba"])
