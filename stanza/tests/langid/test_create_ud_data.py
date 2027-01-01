"""
Tests for building langid data from UD files
"""

import json
from collections import Counter

import pytest

from stanza.models.langid import create_ud_data

pytestmark = [pytest.mark.travis]

WORDS = ["river", "stone", "garden", "window", "letter", "orange", "silver", "market", "winter", "candle"]


def fake_sentence(index):
    # digits are removed from the text when it is cleaned, so each index is spelled out in words
    return " ".join(WORDS[int(digit)] for digit in f"{index:03d}")


def write_conllu(path, sentences):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"# text = {sentence}\n1\t{sentence.split()[0]}\n\n" for sentence in sentences), encoding="utf-8")


def write_fake_ud(ud_path):
    """
    60 English sentences over two treebanks, one of them test only, and 40 French sentences in a test only treebank
    """
    write_conllu(ud_path / "UD_English-Alpha" / "en_alpha-ud-train.conllu", [fake_sentence(index) for index in range(0, 30)])
    write_conllu(ud_path / "UD_English-Alpha" / "en_alpha-ud-test.conllu", [fake_sentence(index) for index in range(30, 40)])
    write_conllu(ud_path / "UD_English-Beta" / "en_beta-ud-test.conllu", [fake_sentence(index) for index in range(40, 60)])
    write_conllu(ud_path / "UD_French-Gamma" / "fr_gamma-ud-test.conllu", [fake_sentence(index) for index in range(60, 100)])
    return ud_path


def build(ud_path, save_path, *extra_args):
    save_path.mkdir()
    create_ud_data.main(["--ud-path", str(ud_path), "--save-path", str(save_path), "--languages", "all", *extra_args])
    return {split: (save_path / f"{split}.jsonl").read_text(encoding="utf-8") for split in ("train", "dev", "test")}


def label_counts(built_data):
    return Counter(json.loads(line)["label"] for split_text in built_data.values() for line in split_text.splitlines())


def test_text_line_without_space(tmp_path):
    conllu_path = tmp_path / "vi_vtb-ud-test.conllu"
    conllu_path.write_text("# text = Tôi đi học\n1\tTôi\n\n# text =Tôi đi làm\n1\tTôi\n", encoding="utf-8")
    assert create_ud_data.sentences_from_file(conllu_path) == ["Tôi đi học", "Tôi đi làm"]


def test_same_seed_same_data(tmp_path):
    ud_path = write_fake_ud(tmp_path / "ud")
    first_build = build(ud_path, tmp_path / "first", "--seed", "5")
    second_build = build(ud_path, tmp_path / "second", "--seed", "5")
    other_seed_build = build(ud_path, tmp_path / "other_seed", "--seed", "6")
    assert first_build == second_build
    assert first_build != other_seed_build
    assert label_counts(first_build) == {"en": 60, "fr": 40}


def test_max_examples(tmp_path):
    ud_path = write_fake_ud(tmp_path / "ud")
    capped_build = build(ud_path, tmp_path / "capped", "--max-examples", "20")
    assert label_counts(capped_build) == {"en": 20, "fr": 20}
    assert [len(capped_build[split].splitlines()) for split in ("train", "dev", "test")] == [32, 4, 4]
