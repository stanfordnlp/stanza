"""
Tests for which splits build_postprocess retags for each of the tag methods
"""

import argparse

import pytest

from stanza.tests import TEST_WORKING_DIR
from stanza.utils.conll import CoNLL
from stanza.utils.datasets import dataset_retagging
from stanza.utils.datasets.dataset_retagging import Tags, add_retagging_args, build_postprocess

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

SHORT_NAME = "en_test"

@pytest.fixture(scope="module")
def wordvec_pretrain_file():
    return f'{TEST_WORKING_DIR}/in/tiny_emb.pt'

SENTENCE = """
# text = Cats sleep
# sent_id = 1
1	Cats	cat	NOUN	NNS	Number=Plur	2	nsubj	_	_
2	sleep	sleep	VERB	VBP	_	0	root	_	_
""".lstrip()

def fake_retagger(treebank, paths, args):
    """
    Stands in for the tagger: writes every word with the tag X
    """
    def retag_dataset(tokenizer_dir, tokenizer_file, dest_dir, dest_file, short_name):
        doc = CoNLL.conll2doc(input_file=f"{tokenizer_dir}/{short_name}.{tokenizer_file}.conllu")
        for sentence in doc.sentences:
            for word in sentence.words:
                word.upos = "X"
        CoNLL.write_doc2conll(doc, f"{dest_dir}/{short_name}.{dest_file}.conllu")
    return retag_dataset

def parse_tag_method(flags, default_tag_method=Tags.PREDICTED):
    parser = argparse.ArgumentParser()
    add_retagging_args(parser, default_tag_method)
    return parser.parse_args(flags)

def test_tag_method_args():
    assert parse_tag_method([]).tag_method is Tags.PREDICTED
    assert parse_tag_method([], Tags.GOLD_TRAIN).tag_method is Tags.GOLD_TRAIN
    assert parse_tag_method(["--predicted"], Tags.GOLD_TRAIN).tag_method is Tags.PREDICTED
    assert parse_tag_method(["--predicted"]).tag_method is Tags.PREDICTED
    assert parse_tag_method(["--gold"]).tag_method is Tags.GOLD
    assert parse_tag_method(["--gold_train"]).tag_method is Tags.GOLD_TRAIN

def run_postprocess(postprocess, tmp_path):
    """
    Run postprocess on each split the same way copy_conllu_treebank does

    Returns a map from split to the UPOS of the words written for it
    """
    tokenizer_dir = tmp_path / "tokenize"
    dest_dir = tmp_path / "dest"
    tokenizer_dir.mkdir()
    dest_dir.mkdir()
    upos = {}
    for split in ("train", "dev", "test"):
        (tokenizer_dir / f"{SHORT_NAME}.{split}.gold.conllu").write_text(SENTENCE, encoding="utf-8")
        postprocess(str(tokenizer_dir), f"{split}.gold", str(dest_dir), f"{split}.in", SHORT_NAME)
        doc = CoNLL.conll2doc(input_file=str(dest_dir / f"{SHORT_NAME}.{split}.in.conllu"))
        upos[split] = [word.upos for sentence in doc.sentences for word in sentence.words]
    return upos

def test_gold_builds_no_tagger(monkeypatch):
    def no_tagger(treebank, paths, args):
        raise AssertionError("--gold should not look for a tagger")
    monkeypatch.setattr(dataset_retagging, "build_retagger", no_tagger)
    assert build_postprocess("UD_English-Test", {}, parse_tag_method(["--gold"])) is None

def test_predicted_retags_all(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset_retagging, "build_retagger", fake_retagger)
    postprocess = build_postprocess("UD_English-Test", {}, parse_tag_method(["--predicted"]))
    upos = run_postprocess(postprocess, tmp_path)
    assert upos == {"train": ["X", "X"], "dev": ["X", "X"], "test": ["X", "X"]}

def test_gold_train_retags_dev_test(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset_retagging, "build_retagger", fake_retagger)
    postprocess = build_postprocess("UD_English-Test", {}, parse_tag_method(["--gold_train"]))
    upos = run_postprocess(postprocess, tmp_path)
    assert upos == {"train": ["NOUN", "VERB"], "dev": ["X", "X"], "test": ["X", "X"]}

def test_script_defaults():
    """
    The lemma data retags only dev and test by default, and the depparse data retags all three
    """
    from stanza.utils.datasets import prepare_depparse_treebank, prepare_lemma_treebank
    for module, expected in ((prepare_lemma_treebank, Tags.GOLD_TRAIN),
                             (prepare_depparse_treebank, Tags.PREDICTED)):
        parser = argparse.ArgumentParser()
        module.add_specific_args(parser)
        assert parser.parse_args([]).tag_method is expected

def test_resources_tagger_names():
    # ta has a default transformer, muril-large-cased
    assert dataset_retagging.resources_tagger_names("ta", "ttb") == ["ttb_muril-large-cased", "ttb_charlm", "ttb_nocharlm", "ttb_nopretrain", "ttb"]
    # a language with no default transformer doesn't look for a transformer tagger
    assert dataset_retagging.resources_tagger_names("xyz", "test") == ["test_charlm", "test_nocharlm", "test_nopretrain", "test"]

def write_resources_tagger(model_dir, lang, name):
    pos_dir = model_dir / lang / "pos"
    pos_dir.mkdir(parents=True, exist_ok=True)
    (pos_dir / (name + ".pt")).write_text("", encoding="utf-8")

def test_choose_resources_tagger_downloaded(tmp_path):
    """
    A transformer tagger which is already downloaded is chosen over the default nocharlm tagger
    """
    write_resources_tagger(tmp_path, "ta", "ttb_nocharlm")
    write_resources_tagger(tmp_path, "ta", "ttb_muril-large-cased")
    assert dataset_retagging.choose_resources_tagger("ta", "ttb", {}, str(tmp_path)) == "ttb_muril-large-cased"

def test_choose_resources_tagger_available(tmp_path):
    """
    A tagger listed in the resources is chosen over a less accurate one already downloaded
    """
    write_resources_tagger(tmp_path, "ta", "ttb_nocharlm")
    resources = {"ta": {"pos": {"ttb_nocharlm": {}, "ttb_muril-large-cased": {}}}}
    assert dataset_retagging.choose_resources_tagger("ta", "ttb", resources, str(tmp_path)) == "ttb_muril-large-cased"

    resources = {"fi": {"pos": {"tdt_charlm": {}, "tdt_nocharlm": {}}}}
    assert dataset_retagging.choose_resources_tagger("fi", "tdt", resources, str(tmp_path)) == "tdt_charlm"

def test_choose_resources_tagger_no_charlm(tmp_path):
    """
    Without a transformer or charlm tagger, the nocharlm tagger is chosen, then the nopretrain tagger
    """
    resources = {"ta": {"pos": {"ttb_nocharlm": {}, "ttb_nopretrain": {}}}}
    assert dataset_retagging.choose_resources_tagger("ta", "ttb", resources, str(tmp_path)) == "ttb_nocharlm"

    # a dataset with only a nopretrain tagger, and no package of its own in the resources
    resources = {"orv": {"pos": {"torot_nopretrain": {}}}}
    assert dataset_retagging.choose_resources_tagger("orv", "torot", resources, str(tmp_path)) == "torot_nopretrain"

def test_choose_resources_tagger_default(tmp_path):
    """
    With no tagger found by name, the dataset name is used so the resources can pick the default
    """
    resources = {"ta": {"pos": {"ttb_other": {}}}}
    assert dataset_retagging.choose_resources_tagger("ta", "ttb", resources, str(tmp_path)) == "ttb"

def test_retagger_loads_tagger_once(monkeypatch, tmp_path, wordvec_pretrain_file):
    """
    Retag train, dev, and test with a real (tiny) tagger, loading it only once

    The retagged files should match running the tagger separately on each split
    """
    from stanza.models import tagger
    from stanza.tests.pos.test_tagger import TRAIN_DATA, DEV_DATA

    train_file = tmp_path / "train.conllu"
    dev_file = tmp_path / "dev.conllu"
    train_file.write_text(TRAIN_DATA, encoding="utf-8")
    dev_file.write_text(DEV_DATA, encoding="utf-8")
    model_dir = tmp_path / "models"
    tagger.main(["--wordvec_pretrain_file", wordvec_pretrain_file,
                 "--train_file", str(train_file), "--eval_file", str(dev_file),
                 "--output_file", str(tmp_path / "pred.conllu"),
                 "--max_steps", "20", "--eval_interval", "10", "--augment_nopunct", "0.0",
                 "--shorthand", "en_test", "--lang", "en",
                 "--save_dir", str(model_dir), "--save_name", "test_tagger.pt"])
    tagger_model = str(model_dir / "test_tagger.pt")

    load_count = [0]
    original_load = tagger.load_evaluation_trainer
    def counting_load(args):
        load_count[0] += 1
        return original_load(args)
    monkeypatch.setattr(tagger, "load_evaluation_trainer", counting_load)

    args = parse_tag_method(["--predicted", "--tagger_model", tagger_model,
                             "--wordvec_pretrain_file", wordvec_pretrain_file, "--no_charlm"])
    args.save_dir = str(tmp_path / "unused")
    retag_dataset = dataset_retagging.build_retagger("UD_English-Test", {}, args)

    tokenizer_dir = tmp_path / "tokenize"
    dest_dir = tmp_path / "dest"
    expected_dir = tmp_path / "expected"
    for directory in (tokenizer_dir, dest_dir, expected_dir):
        directory.mkdir()
    for split in ("train", "dev", "test"):
        text = TRAIN_DATA if split == "train" else DEV_DATA
        (tokenizer_dir / f"{SHORT_NAME}.{split}.gold.conllu").write_text(text, encoding="utf-8")
        retag_dataset(str(tokenizer_dir), f"{split}.gold", str(dest_dir), f"{split}.in", SHORT_NAME)
    assert load_count[0] == 1

    for split in ("train", "dev", "test"):
        expected = expected_dir / f"{split}.conllu"
        tagger.main(["--mode", "predict", "--lang", "en", "--shorthand", SHORT_NAME, "--no_tag_breakdown",
                     "--save_dir", str(model_dir), "--save_name", "test_tagger.pt",
                     "--wordvec_pretrain_file", wordvec_pretrain_file,
                     "--eval_file", str(tokenizer_dir / f"{SHORT_NAME}.{split}.gold.conllu"),
                     "--output_file", str(expected)])
        retagged = (dest_dir / f"{SHORT_NAME}.{split}.in.conllu").read_text(encoding="utf-8")
        assert retagged == expected.read_text(encoding="utf-8")
