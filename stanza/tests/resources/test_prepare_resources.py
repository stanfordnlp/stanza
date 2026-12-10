"""
Tests for prepare_resources, which turns a directory of per-processor models into per-language models plus resources.json

Most of these tests replace the default_packages settings with a small
fake configuration, so that they don't depend on which languages and
models the real default_packages currently lists.  The fake
configuration has three languages:
  en: uses a charlm, with a default NER model
  fr: no charlm, has an MWT model
  multilingual: just the langid model
"""

import hashlib
import json
import os
import sys
import zipfile

import pytest

import stanza
import stanza.resources.prepare_resources as prepare_resources
import stanza.resources.common as resources_common
from stanza.utils.datasets.prepare_lemma_classifier import default_lemma_charlm, uses_lemma_classifier

from stanza.tests import *

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

# processor directory -> model filenames in the fake input directory
FAKE_MODELS = {
    "tokenize":        ["en_ewt_tokenizer.pt", "fr_gsd_tokenizer.pt"],
    "mwt":             ["fr_gsd_mwt_expander.pt"],
    "lemma":           ["en_ewt_nocharlm_lemmatizer.pt", "en_ewt_charlm_lemmatizer.pt", "fr_gsd_nocharlm_lemmatizer.pt"],
    "pos":             ["en_ewt_nocharlm_tagger.pt", "en_ewt_charlm_tagger.pt", "fr_gsd_nocharlm_tagger.pt"],
    "depparse":        ["en_ewt_nocharlm_parser.pt", "en_ewt_charlm_parser.pt", "fr_gsd_nocharlm_parser.pt"],
    "pretrain":        ["en_conll17_pretrain.pt", "fr_conll17_pretrain.pt"],
    "forward_charlm":  ["en_1billion_forward_charlm.pt"],
    "backward_charlm": ["en_1billion_backward_charlm.pt"],
    "ner":             ["en_ontonotes_charlm_nertagger.pt"],
    "langid":          ["multilingual_ud_langid.pt"],
}

FAKE_CONFIG = {
    "default_treebanks":     {"en": "ewt", "fr": "gsd", "multilingual": "ud"},
    "default_pretrains":     {"en": "conll17", "fr": "conll17"},
    "default_charlms":       {"en": "1billion"},
    "no_pretrain_languages": {"multilingual"},
    "default_ners":          {"en": "ontonotes_charlm"},
    "allowed_empty_languages": [],
}

# settings which are empty in the fake configuration
EMPTY_CONFIG = ["pos_pretrains", "depparse_pretrains", "ner_pretrains",
                "pos_charlms", "depparse_charlms", "lemma_charlms", "tokenizer_charlms", "ner_charlms",
                "default_tokenizer", "default_sentiment", "default_constituency",
                "optional_constituency", "optional_coref",
                "TRANSFORMERS", "TRANSFORMER_NICKNAMES", "LEMMA_CLASSIFIER_DATASETS"]

@pytest.fixture
def fake_config(monkeypatch):
    for name, value in FAKE_CONFIG.items():
        # copy so that a test which modifies the config doesn't affect other tests
        monkeypatch.setattr(prepare_resources, name, type(value)(value))
    for name in EMPTY_CONFIG:
        monkeypatch.setattr(prepare_resources, name, {})
    monkeypatch.setattr(prepare_resources, "known_nicknames", lambda: ["transformer"])
    # nothing published, unless a test says otherwise, so no test reads stanza-resources from the network
    monkeypatch.setattr(prepare_resources, "default_published_resources", lambda resources_version: "none")

def model_contents(model):
    """
    Distinct, deterministic contents for each fake model file
    """
    return ("fake model %s\n" % model).encode() * 50

def write_model(input_dir, processor, model, contents=None):
    path = input_dir / processor / model
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model_contents(model) if contents is None else contents)
    return path

@pytest.fixture
def input_dir(tmp_path):
    input_dir = tmp_path / "input"
    for processor, models in FAKE_MODELS.items():
        for model in models:
            write_model(input_dir, processor, model)
    return input_dir

@pytest.fixture
def output_dir(tmp_path):
    return tmp_path / "output"

def run_prepare(monkeypatch, input_dir, output_dir, *extra_args):
    monkeypatch.setattr(sys, "argv", ["prepare_resources", "--input_dir", str(input_dir), "--output_dir", str(output_dir), "--num_workers", "2"] + list(extra_args))
    prepare_resources.main()
    return read_resources(output_dir)

def read_resources(output_dir):
    with open(output_dir / "resources.json") as fin:
        return json.load(fin)

def md5_of(path):
    with open(path, "rb") as fin:
        return hashlib.md5(fin.read()).hexdigest()

class CopyCounter:
    """
    Wraps copy_file_with_md5 to record which models actually get copied
    """
    def __init__(self, monkeypatch):
        self.copied = []
        original = prepare_resources.copy_file_with_md5
        def counting_copy(src, dst):
            self.copied.append(os.path.basename(src))
            return original(src, dst)
        monkeypatch.setattr(prepare_resources, "copy_file_with_md5", counting_copy)

def assert_fails_with(monkeypatch, capsys, input_dir, output_dir, expected_messages, *extra_args):
    """
    Run prepare_resources, check that it exits, and that each of the expected messages is in the output
    """
    with pytest.raises(SystemExit):
        run_prepare(monkeypatch, input_dir, output_dir, *extra_args)
    out = capsys.readouterr().out
    for message in expected_messages:
        assert message in out
    return out


def test_split_model_name():
    # Basic test
    lang, package, processor = prepare_resources.split_model_name('ro_nonstandard_tagger.pt')
    assert lang == 'ro'
    assert package == 'nonstandard'
    assert processor == 'pos'

    # Check that nertagger is found even though it also ends with tagger
    # Check that ncbi_disease is correctly partitioned despite the extra _
    lang, package, processor = prepare_resources.split_model_name('en_ncbi_disease_nertagger.pt')
    assert lang == 'en'
    assert package == 'ncbi_disease'
    assert processor == 'ner'

    # assert that processors with _ in them are also okay
    lang, package, processor = prepare_resources.split_model_name('en_pubmed_forward_charlm.pt')
    assert lang == 'en'
    assert package == 'pubmed'
    assert processor == 'forward_charlm'

    # the language code can have a - in it
    lang, package, processor = prepare_resources.split_model_name('zh-hans_gsdsimp_nocharlm_parser.pt')
    assert lang == 'zh-hans'
    assert package == 'gsdsimp_nocharlm'
    assert processor == 'depparse'

def test_split_model_name_unknown_processor():
    with pytest.raises(AssertionError):
        prepare_resources.split_model_name('en_ewt_frobnicator.pt')

@pytest.mark.parametrize("package, expected", [
    ("ewt_nopretrain",           ("ewt", False, False)),
    ("ewt_nocharlm",             ("ewt", True, False)),
    ("ewt_charlm",               ("ewt", True, True)),
    ("ewt_charlm_finetuned",     ("ewt", True, True)),
    ("ewt_transformer",          ("ewt", True, True)),
    ("ewt",                      ("ewt", True, True)),
])
def test_split_package(package, expected):
    assert prepare_resources.split_package(package) == expected

def test_split_package_default_charlm():
    # tokenizers without a pretrain type in the name default to no charlm
    assert prepare_resources.split_package("ewt", default_use_charlm=False) == ("ewt", True, False)

def test_get_dependencies(fake_config):
    charlm_deps = [{'model': 'forward_charlm', 'package': '1billion'}, {'model': 'backward_charlm', 'package': '1billion'}]
    pretrain_deps = [{'model': 'pretrain', 'package': 'conll17'}]

    assert prepare_resources.get_dependencies("pos", "en", "ewt_charlm") == pretrain_deps + charlm_deps
    assert prepare_resources.get_dependencies("pos", "en", "ewt_nocharlm") == pretrain_deps
    assert prepare_resources.get_dependencies("depparse", "en", "ewt_charlm") == pretrain_deps + charlm_deps
    assert prepare_resources.get_dependencies("pos", "fr", "gsd_nocharlm") == pretrain_deps
    # fr has no charlm, so even a model named _charlm doesn't get one
    assert prepare_resources.get_dependencies("pos", "fr", "gsd_charlm") == pretrain_deps
    assert prepare_resources.get_dependencies("pos", "en", "ewt_nopretrain") == []

    # tokenizers only use the forward charlm, and only when the name says so
    assert prepare_resources.get_dependencies("tokenize", "en", "ewt") == []
    assert prepare_resources.get_dependencies("tokenize", "en", "ewt_charlm") == charlm_deps[:1]

    # the lemmatizer only uses a pretrain for the contextual lemma classifier datasets
    assert prepare_resources.get_dependencies("lemma", "en", "ewt_charlm") == charlm_deps
    assert prepare_resources.get_dependencies("lemma", "en", "ewt_nocharlm") == []

    assert not prepare_resources.get_dependencies("mwt", "fr", "gsd")

def test_missing_pretrain(fake_config):
    with pytest.raises(RuntimeError):
        prepare_resources.get_dependencies("pos", "de", "gsd_nocharlm")

def test_copy_file_with_md5(tmp_path):
    src = tmp_path / "src.pt"
    src.write_bytes(b"some model data" * 1000)
    os.utime(src, (1700000000, 1700000000))
    dst = tmp_path / "a" / "b" / "dst.pt"

    md5 = prepare_resources.copy_file_with_md5(str(src), str(dst))
    assert md5 == md5_of(src)
    assert md5 == prepare_resources.get_md5(str(dst))
    assert dst.read_bytes() == src.read_bytes()
    assert os.stat(dst).st_mtime == 1700000000
    assert os.listdir(dst.parent) == ["dst.pt"]

def test_run_in_threads_order():
    jobs = [(x,) for x in range(50)]
    assert prepare_resources.run_in_threads(lambda x: x * x, jobs, 4, "squares") == [x * x for x in range(50)]
    assert prepare_resources.run_in_threads(lambda x: x, [], 4, "nothing") == []

def test_run_in_threads_error():
    def fail_on_three(x):
        if x == 3:
            raise ValueError("three")
        return x
    with pytest.raises(ValueError, match="three"):
        prepare_resources.run_in_threads(fail_on_three, [(x,) for x in range(10)], 2, "failing")

def test_output_cache(tmp_path):
    output_dir = tmp_path / "output"
    src = tmp_path / "src.pt"
    src.write_bytes(b"model")
    dst = output_dir / "en" / "models" / "pos" / "ewt.pt"
    md5 = prepare_resources.copy_file_with_md5(str(src), str(dst))

    cache = prepare_resources.OutputCache(str(output_dir))
    assert cache.lookup_model(str(src), str(dst)) is None
    cache.store_model(str(src), str(dst), md5)
    cache.save()

    # a fresh cache reads back what was saved
    cache = prepare_resources.OutputCache(str(output_dir))
    assert cache.lookup_model(str(src), str(dst)) == md5
    # the entry belongs to that particular source file
    assert cache.lookup_model(str(tmp_path / "other.pt"), str(dst)) is None
    # use_existing=False ignores the saved entries, as with --force
    assert prepare_resources.OutputCache(str(output_dir), use_existing=False).lookup_model(str(src), str(dst)) is None

    # changing the source invalidates the entry
    src.write_bytes(b"new model")
    assert cache.lookup_model(str(src), str(dst)) is None

    # so does changing the destination, in either its size or its mtime
    # the mtimes are set explicitly, since on a filesystem with coarse
    # timestamps, a quick rewrite can otherwise keep the same mtime
    md5 = prepare_resources.copy_file_with_md5(str(src), str(dst))
    cache.store_model(str(src), str(dst), md5)
    assert cache.lookup_model(str(src), str(dst)) == md5
    dst_stat = os.stat(dst)

    # same size, different mtime
    dst.write_bytes(b"corrupted")
    assert len(b"corrupted") == dst_stat.st_size
    os.utime(dst, ns=(dst_stat.st_atime_ns, dst_stat.st_mtime_ns + 10**9))
    assert cache.lookup_model(str(src), str(dst)) is None

    # different size, same mtime
    dst.write_bytes(b"corrupted, and longer")
    os.utime(dst, ns=(dst_stat.st_atime_ns, dst_stat.st_mtime_ns))
    assert cache.lookup_model(str(src), str(dst)) is None

def test_output_cache_zip(tmp_path):
    zip_path = tmp_path / "default.zip"
    zip_path.write_bytes(b"zip data")
    members = [["pos/ewt.pt", "abc"], ["pretrain/conll17.pt", "def"]]

    cache = prepare_resources.OutputCache(str(tmp_path))
    cache.store_zip(str(zip_path), members, "zipmd5")
    assert cache.lookup_zip(str(zip_path), members) == "zipmd5"
    assert cache.lookup_zip(str(zip_path), [["pos/ewt.pt", "abc"], ["pretrain/conll17.pt", "xyz"]]) is None
    assert cache.lookup_zip(str(zip_path), members[:1]) is None
    zip_path.write_bytes(b"different zip data")
    assert cache.lookup_zip(str(zip_path), members) is None

def test_output_cache_corrupt(tmp_path, capsys):
    (tmp_path / prepare_resources.OutputCache.CACHE_NAME).write_text("{ not json")
    cache = prepare_resources.OutputCache(str(tmp_path))
    assert cache.entries == {}
    assert "WARNING" in capsys.readouterr().out


def test_full_build(monkeypatch, fake_config, input_dir, output_dir):
    resources = run_prepare(monkeypatch, input_dir, output_dir)

    # every model is copied into the per-language directories with the right md5
    for processor, models in FAKE_MODELS.items():
        for model in models:
            lang, package, _ = prepare_resources.split_model_name(model)
            output_path = output_dir / lang / "models" / processor / (package + ".pt")
            assert output_path.read_bytes() == model_contents(model)
            assert resources[lang][processor][package]['md5'] == md5_of(output_path)

    en = resources["en"]
    assert en["pos"]["ewt_charlm"]["dependencies"] == [{'model': 'pretrain', 'package': 'conll17'},
                                                        {'model': 'forward_charlm', 'package': '1billion'},
                                                        {'model': 'backward_charlm', 'package': '1billion'}]
    assert "dependencies" not in en["tokenize"]["ewt"]

    assert en["packages"]["default"] == {"tokenize": "ewt", "lemma": "ewt_nocharlm", "pos": "ewt_charlm",
                                         "depparse": "ewt_charlm", "ner": "ontonotes_charlm"}
    assert en["default_processors"] == en["packages"]["default"]
    assert en["packages"]["default_fast"] == {"tokenize": "ewt", "lemma": "ewt_nocharlm", "pos": "ewt_nocharlm",
                                              "depparse": "ewt_nocharlm", "ner": "ontonotes_charlm"}
    assert en["packages"]["default_accurate"]["lemma"] == "ewt_charlm"
    assert en["packages"]["ewt"] == {"tokenize": "ewt", "pos": "ewt_charlm", "lemma": "ewt_nocharlm", "depparse": "ewt_charlm"}

    fr = resources["fr"]
    assert fr["packages"]["default"] == {"tokenize": "gsd", "mwt": "gsd", "lemma": "gsd_nocharlm",
                                         "pos": "gsd_nocharlm", "depparse": "gsd_nocharlm"}

    assert resources["multilingual"]["packages"]["default"] == {"langid": "ud"}

    # the default.zip has the default models and their dependencies, in PROCESSORS order
    en_zip = output_dir / "en" / "models" / "default.zip"
    with zipfile.ZipFile(en_zip) as zin:
        assert zin.namelist() == ["tokenize/ewt.pt", "lemma/ewt_nocharlm.pt", "pos/ewt_charlm.pt", "depparse/ewt_charlm.pt",
                                  "pretrain/conll17.pt", "ner/ontonotes_charlm.pt",
                                  "forward_charlm/1billion.pt", "backward_charlm/1billion.pt"]
        assert zin.read("pos/ewt_charlm.pt") == model_contents("en_ewt_charlm_tagger.pt")
    assert en["default_md5"] == md5_of(en_zip)
    with zipfile.ZipFile(output_dir / "fr" / "models" / "default.zip") as zin:
        assert "mwt/gsd.pt" in zin.namelist()

    # language names and codes become aliases
    assert en["lang_name"] == "English"
    assert resources["english"] == {"alias": "en"}
    assert resources["french"] == {"alias": "fr"}
    assert resources["no"] == {"alias": "nb"}
    assert "{lang}" in resources["url"]

    assert (output_dir / prepare_resources.OutputCache.CACHE_NAME).exists()
    leftovers = [name for _, _, names in os.walk(output_dir) for name in names if name.endswith(".partial")]
    assert leftovers == []

def test_rerun_uses_cache(monkeypatch, fake_config, input_dir, output_dir):
    run_prepare(monkeypatch, input_dir, output_dir)
    first_json = (output_dir / "resources.json").read_text()

    counter = CopyCounter(monkeypatch)
    run_prepare(monkeypatch, input_dir, output_dir)
    assert counter.copied == []
    assert (output_dir / "resources.json").read_text() == first_json

def test_rerun_after_change(monkeypatch, fake_config, input_dir, output_dir):
    first = run_prepare(monkeypatch, input_dir, output_dir)
    fr_zip = output_dir / "fr" / "models" / "default.zip"
    fr_zip_stat = os.stat(fr_zip)

    changed = write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    counter = CopyCounter(monkeypatch)
    second = run_prepare(monkeypatch, input_dir, output_dir)

    assert counter.copied == ["en_ewt_charlm_tagger.pt"]
    assert second["en"]["pos"]["ewt_charlm"]["md5"] == md5_of(changed)
    assert second["en"]["pos"]["ewt_charlm"]["md5"] != first["en"]["pos"]["ewt_charlm"]["md5"]

    # the en zip is rebuilt with the new model, the fr zip is left alone
    with zipfile.ZipFile(output_dir / "en" / "models" / "default.zip") as zin:
        assert zin.read("pos/ewt_charlm.pt") == b"retrained en pos model"
    assert second["en"]["default_md5"] != first["en"]["default_md5"]
    assert second["fr"]["default_md5"] == first["fr"]["default_md5"]
    assert os.stat(fr_zip).st_mtime_ns == fr_zip_stat.st_mtime_ns

def test_rerun_after_output_damaged(monkeypatch, fake_config, input_dir, output_dir):
    first = run_prepare(monkeypatch, input_dir, output_dir)
    (output_dir / "fr" / "models" / "pos" / "gsd_nocharlm.pt").write_bytes(b"oops")

    counter = CopyCounter(monkeypatch)
    second = run_prepare(monkeypatch, input_dir, output_dir)
    assert counter.copied == ["fr_gsd_nocharlm_tagger.pt"]
    assert second == first

def test_force(monkeypatch, fake_config, input_dir, output_dir):
    first = run_prepare(monkeypatch, input_dir, output_dir)
    counter = CopyCounter(monkeypatch)
    second = run_prepare(monkeypatch, input_dir, output_dir, "--force")
    assert len(counter.copied) == sum(len(models) for models in FAKE_MODELS.values())
    assert second == first

def test_check_only(monkeypatch, fake_config, input_dir, output_dir, capsys):
    monkeypatch.setattr(sys, "argv", ["prepare_resources", "--input_dir", str(input_dir), "--output_dir", str(output_dir), "--check_only"])
    prepare_resources.main()
    assert "No problems found" in capsys.readouterr().out
    assert not output_dir.exists()

def test_lang(monkeypatch, fake_config, input_dir, output_dir):
    first = run_prepare(monkeypatch, input_dir, output_dir)

    # changes to en are ignored when only rebuilding fr
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    changed = write_model(input_dir, "pos", "fr_gsd_nocharlm_tagger.pt", b"retrained fr pos model")
    counter = CopyCounter(monkeypatch)
    second = run_prepare(monkeypatch, input_dir, output_dir, "--lang", "fr")

    assert counter.copied == ["fr_gsd_nocharlm_tagger.pt"]
    assert second["en"] == first["en"]
    assert second["fr"]["pos"]["gsd_nocharlm"]["md5"] == md5_of(changed)
    assert second["fr"]["default_md5"] != first["fr"]["default_md5"]
    assert second["french"] == {"alias": "fr"}

def test_lang_removes_deleted_models(monkeypatch, fake_config, input_dir, output_dir, capsys):
    write_model(input_dir, "pos", "fr_extra_nocharlm_tagger.pt")
    first = run_prepare(monkeypatch, input_dir, output_dir)
    assert "extra_nocharlm" in first["fr"]["pos"]

    os.remove(input_dir / "pos" / "fr_extra_nocharlm_tagger.pt")
    capsys.readouterr()
    second = run_prepare(monkeypatch, input_dir, output_dir, "--lang", "fr")
    assert "extra_nocharlm" not in second["fr"]["pos"]

    # the old file is left in place, but reported
    out = capsys.readouterr().out
    assert "1 .pt file(s)" in out
    assert os.path.join("fr", "models", "pos", "extra_nocharlm.pt") in out
    assert (output_dir / "fr" / "models" / "pos" / "extra_nocharlm.pt").exists()

def test_no_unexpected_models(monkeypatch, fake_config, input_dir, output_dir, capsys):
    run_prepare(monkeypatch, input_dir, output_dir)
    run_prepare(monkeypatch, input_dir, output_dir)
    assert "not in resources.json" not in capsys.readouterr().out

def test_unexpected_models_reported(monkeypatch, fake_config, input_dir, output_dir, capsys):
    run_prepare(monkeypatch, input_dir, output_dir)
    stray = output_dir / "en" / "models" / "pos" / "old_model.pt"
    stray.write_bytes(b"leftover from some earlier release")
    os.remove(input_dir / "lemma" / "en_ewt_charlm_lemmatizer.pt")
    capsys.readouterr()

    unexpected = [os.path.join("en", "models", "lemma", "ewt_charlm.pt"),
                  os.path.join("en", "models", "pos", "old_model.pt")]

    # check_only lists them, as does a full run
    for extra_args in (["--check_only"], []):
        monkeypatch.setattr(sys, "argv", ["prepare_resources", "--input_dir", str(input_dir), "--output_dir", str(output_dir)] + extra_args)
        prepare_resources.main()
        out = capsys.readouterr().out
        assert "2 .pt file(s)" in out
        for path in unexpected:
            assert path in out
        assert stray.exists()
        assert (output_dir / unexpected[0]).exists()

def test_partial_files_removed(monkeypatch, fake_config, input_dir, output_dir, capsys):
    first = run_prepare(monkeypatch, input_dir, output_dir)
    partials = [output_dir / "en" / "models" / "pos" / "ewt_charlm.pt.partial",
                output_dir / "fr" / "models" / "default.zip.partial",
                output_dir / (prepare_resources.OutputCache.CACHE_NAME + ".partial")]
    for path in partials:
        path.write_bytes(b"interrupted")
    capsys.readouterr()

    # check_only reports them without removing anything
    monkeypatch.setattr(sys, "argv", ["prepare_resources", "--input_dir", str(input_dir), "--output_dir", str(output_dir), "--check_only"])
    prepare_resources.main()
    out = capsys.readouterr().out
    assert "Would remove 3 leftover partial file(s)" in out
    assert all(path.exists() for path in partials)

    # a real run removes them, and the cached models are still up to date
    counter = CopyCounter(monkeypatch)
    second = run_prepare(monkeypatch, input_dir, output_dir)
    out = capsys.readouterr().out
    assert "Removing 3 leftover partial file(s)" in out
    assert os.path.join("en", "models", "pos", "ewt_charlm.pt.partial") in out
    assert not any(path.exists() for path in partials)
    assert counter.copied == []
    assert second == first

def test_partial_symlink_outside(monkeypatch, fake_config, input_dir, output_dir, tmp_path, capsys):
    """
    A .partial symlink pointing outside the output directory is reported, not removed
    """
    first = run_prepare(monkeypatch, input_dir, output_dir)
    target = tmp_path / "precious.partial"
    target.write_bytes(b"do not delete")
    link = output_dir / "en" / "models" / "pos" / "ewt_charlm.pt.partial"
    os.symlink(target, link)
    capsys.readouterr()

    second = run_prepare(monkeypatch, input_dir, output_dir)
    out = capsys.readouterr().out
    assert "not removing 1 partial file(s)" in out
    assert str(target) in out
    assert "Removing" not in out
    assert os.path.islink(link)
    assert target.read_bytes() == b"do not delete"
    assert second == first

def test_partial_symlink_inside(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    A .partial symlink pointing inside the output directory is removed, and only the link goes away
    """
    first = run_prepare(monkeypatch, input_dir, output_dir)
    target = output_dir / "en" / "models" / "pos" / "ewt_charlm.pt"
    link = output_dir / "fr" / "models" / "pos" / "gsd_nocharlm.pt.partial"
    os.symlink(target, link)

    counter = CopyCounter(monkeypatch)
    second = run_prepare(monkeypatch, input_dir, output_dir)
    assert not os.path.lexists(link)
    assert target.read_bytes() == model_contents("en_ewt_charlm_tagger.pt")
    assert counter.copied == []
    assert second == first

def test_symlinked_dir_not_walked(monkeypatch, fake_config, input_dir, output_dir, tmp_path, capsys):
    """
    A symlinked directory inside the output directory is not searched at all
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "something.partial").write_bytes(b"not ours")
    (elsewhere / "something.pt").write_bytes(b"not ours either")
    os.symlink(elsewhere, output_dir / "en" / "linked_dir")
    capsys.readouterr()

    run_prepare(monkeypatch, input_dir, output_dir)
    out = capsys.readouterr().out
    assert "partial file" not in out
    assert "not in resources.json" not in out
    assert (elsewhere / "something.partial").exists()

def test_output_dir_is_symlink(monkeypatch, fake_config, input_dir, tmp_path, capsys):
    """
    When the output directory is a symlink, partial files in the directory it points to are still removed
    """
    real_output = tmp_path / "real_output"
    real_output.mkdir()
    linked_output = tmp_path / "linked_output"
    os.symlink(real_output, linked_output)

    first = run_prepare(monkeypatch, input_dir, linked_output)
    assert (real_output / "resources.json").exists()
    partial = real_output / "en" / "models" / "pos" / "ewt_charlm.pt.partial"
    partial.write_bytes(b"interrupted")
    capsys.readouterr()

    second = run_prepare(monkeypatch, input_dir, linked_output)
    assert "Removing 1 leftover partial file(s)" in capsys.readouterr().out
    assert not partial.exists()
    assert second == first

def test_partial_files_kept_on_error(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    A run which fails its checks doesn't touch the output directory at all
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    partial = output_dir / "en" / "models" / "pos" / "ewt_charlm.pt.partial"
    partial.write_bytes(b"interrupted")
    write_model(input_dir, "tokenize", "de_gsd_tokenizer.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["de not in default treebanks"])
    assert partial.exists()

def test_packages_only(monkeypatch, fake_config, input_dir, output_dir):
    first = run_prepare(monkeypatch, input_dir, output_dir)

    # packages_only rebuilds the packages from the existing resources.json
    # add an MWT model to en in the resources to check that it shows up in the packages
    resources = read_resources(output_dir)
    resources["en"]["mwt"] = {"ewt": {"md5": "12345"}}
    prepare_resources.write_resources(resources, str(output_dir))

    counter = CopyCounter(monkeypatch)
    second = run_prepare(monkeypatch, input_dir, output_dir, "--packages_only")
    assert counter.copied == []
    assert second["en"]["packages"]["default"]["mwt"] == "ewt"
    assert second["en"]["default_md5"] == first["en"]["default_md5"]


def test_error_not_in_default_treebanks(monkeypatch, fake_config, input_dir, output_dir, capsys):
    write_model(input_dir, "tokenize", "de_gsd_tokenizer.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["de not in default treebanks"])
    assert not output_dir.exists()

def test_error_missing_dependency(monkeypatch, fake_config, input_dir, output_dir, capsys):
    os.remove(input_dir / "forward_charlm" / "en_1billion_forward_charlm.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["en pos ewt_charlm depends on forward_charlm 1billion, which does not exist",
                       "Processor forward_charlm package 1billion needed for en default.zip"])
    assert not output_dir.exists()

def test_error_missing_default_model(monkeypatch, fake_config, input_dir, output_dir, capsys):
    os.remove(input_dir / "ner" / "en_ontonotes_charlm_nertagger.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["en package default uses ner ontonotes_charlm, but there is no such model"])
    assert not output_dir.exists()

def test_error_missing_tokenizer(monkeypatch, fake_config, input_dir, output_dir, capsys):
    os.remove(input_dir / "tokenize" / "fr_gsd_tokenizer.pt")
    out = assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["No tokenizer models found for fr"])
    assert "Traceback" not in out
    assert not output_dir.exists()

def test_error_missing_langid(monkeypatch, fake_config, input_dir, output_dir, capsys):
    os.remove(input_dir / "langid" / "multilingual_ud_langid.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["No multilingual models found"])
    assert not output_dir.exists()

def test_error_bad_filename(monkeypatch, fake_config, input_dir, output_dir, capsys):
    write_model(input_dir, "pos", "garbage.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["pos/garbage.pt: cannot parse model name"])
    assert not output_dir.exists()

def test_error_wrong_directory(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    A file whose name says it is a different processor than its directory is an error

    Here a tagger is in the depparse directory.  Without the check, it
    would be copied to the same place as the real tagger, and the two
    copies would race over the same temp file.
    """
    write_model(input_dir, "depparse", "en_ewt_charlm_tagger.pt")
    out = assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                            ["depparse/en_ewt_charlm_tagger.pt: the name ends in _tagger.pt, which is a pos model, but it is in the depparse directory.  Expected a name ending in _parser.pt"])
    # one problem, reported once, not also as a duplicate
    assert "Found 1 problem(s)" in out
    assert not output_dir.exists()

def test_error_wrong_directory_charlm(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    forward_charlm and backward_charlm are told apart, even though both names end in charlm
    """
    write_model(input_dir, "forward_charlm", "en_newswiki_backward_charlm.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["forward_charlm/en_newswiki_backward_charlm.pt: the name ends in _backward_charlm.pt, which is a backward_charlm model, but it is in the forward_charlm directory"])
    assert not output_dir.exists()

def test_error_unknown_directory(monkeypatch, fake_config, input_dir, output_dir, capsys):
    write_model(input_dir, "tagger", "en_ewt_nocharlm_tagger.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["tagger: directory is not named after a processor"])
    assert not output_dir.exists()

def test_error_wrong_directory_other_lang(monkeypatch, fake_config, input_dir, output_dir):
    """
    With --lang, a misplaced model for some other language doesn't stop the run
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    write_model(input_dir, "depparse", "en_ewt_charlm_tagger.pt")
    run_prepare(monkeypatch, input_dir, output_dir, "--lang", "fr")

def test_error_duplicate_output(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    Two input files which would be copied to the same output are an error

    split_model_name turns . into _, so these two names give the same package
    """
    write_model(input_dir, "pos", "en_ewt.nocharlm_tagger.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["pos/en_ewt.nocharlm_tagger.pt and pos/en_ewt_nocharlm_tagger.pt would both be copied to " + os.path.join("en", "models", "pos", "ewt_nocharlm.pt")])
    assert not output_dir.exists()

def test_error_unsafe_model_name(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    A model whose name stanza would refuse to download is an error before anything is copied
    """
    write_model(input_dir, "ner", "en_onto+notes_nertagger.pt")
    out = assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                            ["ner/en_onto+notes_nertagger.pt: Refusing to use package 'onto+notes'"])
    assert "Found 1 problem(s)" in out
    assert not output_dir.exists()

def test_error_unsafe_default_package(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    Names from default_packages go through the same check as the names in resources.json downloaded by stanza
    """
    prepare_resources.default_ners["en"] = "../ontonotes_charlm"
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["Refusing to use ner package in en ", "'../ontonotes_charlm' in the resources being built"])
    assert not output_dir.exists()

def test_error_unknown_language_code(monkeypatch, fake_config, input_dir, output_dir, capsys):
    # a language in default_treebanks but not in lcode2lang would be dropped by process_lcode
    assert "qqq" not in prepare_resources.lcode2lang
    prepare_resources.default_treebanks["qqq"] = "fake"
    prepare_resources.no_pretrain_languages.add("qqq")
    write_model(input_dir, "tokenize", "qqq_fake_tokenizer.pt")
    write_model(input_dir, "pos", "qqq_fake_nopretrain_tagger.pt")
    write_model(input_dir, "depparse", "qqq_fake_nopretrain_parser.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["qqq not found in lcode2lang"])
    assert not output_dir.exists()

def test_errors_reported_together(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    Several unrelated problems are all reported in one run
    """
    write_model(input_dir, "tokenize", "de_gsd_tokenizer.pt")
    os.remove(input_dir / "ner" / "en_ontonotes_charlm_nertagger.pt")
    os.remove(input_dir / "langid" / "multilingual_ud_langid.pt")
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["de not in default treebanks",
                       "en package default uses ner ontonotes_charlm",
                       "No multilingual models found"])
    assert not output_dir.exists()

def test_error_keeps_existing_output(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    A failed check leaves a previous build alone
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    before = (output_dir / "resources.json").read_text()

    write_model(input_dir, "tokenize", "de_gsd_tokenizer.pt")
    counter = CopyCounter(monkeypatch)
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir, ["de not in default treebanks"])
    assert counter.copied == []
    assert (output_dir / "resources.json").read_text() == before


RV = prepare_resources.__resources_version__

def fallbacks_in(resources):
    """
    All the fallbacks in a resources dict, as {(lang, processor, package): value}

    processor is "default.zip" for alternate_default_md5 and "version" for alternate_model_version
    """
    found = {}
    for lang, lang_resources in resources.items():
        if not isinstance(lang_resources, dict) or 'alias' in lang_resources:
            continue
        if 'alternate_model_version' in lang_resources:
            found[(lang, "version", None)] = lang_resources['alternate_model_version']
        if 'alternate_default_md5' in lang_resources:
            found[(lang, "default.zip", None)] = lang_resources['alternate_default_md5']
        for processor in prepare_resources.PROCESSORS:
            for package, entry in lang_resources.get(processor, {}).items():
                if 'alternate_md5' in entry:
                    found[(lang, processor, package)] = entry['alternate_md5']
    return found

def versions_of(resources):
    return {lang: resources[lang]["model_version"] for lang in ("en", "fr", "multilingual")}

@pytest.fixture
def published_path(tmp_path):
    return tmp_path / "published" / ("resources_%s.json" % RV)

def publish(output_dir, published_path):
    """
    Copy the output resources.json to where the published one lives, as pushing it to stanza-resources would
    """
    published_path.parent.mkdir(parents=True, exist_ok=True)
    published_path.write_text((output_dir / "resources.json").read_text())

def run_published(monkeypatch, input_dir, output_dir, published_path, *extra_args):
    return run_prepare(monkeypatch, input_dir, output_dir, "--published_resources", str(published_path), *extra_args)

def read_tags(output_dir):
    with open(output_dir / prepare_resources.TAGS_FILE) as fin:
        return [tuple(line.split()) for line in fin]

def test_model_version_helpers():
    assert prepare_resources.is_model_version_of("1.16.0", "1.16.0")
    assert prepare_resources.is_model_version_of("1.16.0.12", "1.16.0")
    assert not prepare_resources.is_model_version_of("1.16.0.0", "1.16.0")
    assert not prepare_resources.is_model_version_of("1.16.1", "1.16.0")
    assert not prepare_resources.is_model_version_of("1.16.0.x", "1.16.0")
    assert not prepare_resources.is_model_version_of("1.16.01", "1.16.0")
    assert prepare_resources.next_model_version("1.16.0", "1.16.0") == "1.16.0.1"
    assert prepare_resources.next_model_version("1.16.0.9", "1.16.0") == "1.16.0.10"

def test_versions_first_build(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    With nothing published, every language gets the release version and needs a tag
    """
    resources = run_prepare(monkeypatch, input_dir, output_dir)
    assert versions_of(resources) == {"en": RV, "fr": RV, "multilingual": RV}
    assert fallbacks_in(resources) == {}
    assert read_tags(output_dir) == [("en", "v" + RV), ("fr", "v" + RV), ("multilingual", "v" + RV)]
    assert "3 language(s) need a new tag" in capsys.readouterr().out

def test_versions_rebuild_before_release(monkeypatch, fake_config, input_dir, output_dir):
    """
    Changes before anything is published don't bump the version
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    resources = run_prepare(monkeypatch, input_dir, output_dir)
    assert versions_of(resources) == {"en": RV, "fr": RV, "multilingual": RV}
    assert fallbacks_in(resources) == {}

def test_versions_published_without_model_version(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    A resources.json published before model versions existed has no tags to fall back to

    so even languages whose files changed get the release version, with no fallbacks
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    resources = read_resources(output_dir)
    for lang in ("en", "fr", "multilingual"):
        del resources[lang]["model_version"]
    published_path.parent.mkdir(parents=True)
    published_path.write_text(json.dumps(resources))

    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    resources = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert versions_of(resources) == {"en": RV, "fr": RV, "multilingual": RV}
    assert fallbacks_in(resources) == {}
    assert len(read_tags(output_dir)) == 3

def test_versions_unchanged_after_publish(monkeypatch, fake_config, input_dir, output_dir, published_path, capsys):
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    capsys.readouterr()

    resources = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert versions_of(resources) == {"en": RV, "fr": RV, "multilingual": RV}
    assert fallbacks_in(resources) == {}
    assert read_tags(output_dir) == []
    out = capsys.readouterr().out
    assert "Nothing new to tag" in out
    assert "new model version" not in out

def test_versions_update(monkeypatch, fake_config, input_dir, output_dir, published_path, capsys):
    first = run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    capsys.readouterr()

    second = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert versions_of(second) == {"en": RV + ".1", "fr": RV, "multilingual": RV}
    assert fallbacks_in(second) == {
        ("en", "version", None): RV,
        ("en", "pos", "ewt_charlm"): first["en"]["pos"]["ewt_charlm"]["md5"],
        ("en", "default.zip", None): first["en"]["default_md5"],
    }
    assert read_tags(output_dir) == [("en", "v%s.1" % RV)]
    out = capsys.readouterr().out
    assert "en: %s -> %s.1  (2 file(s) added, removed or changed)" % (RV, RV) in out
    assert "create_tag('stanfordnlp/stanza-en', tag='v%s.1')" % RV in out

def test_versions_rebuild_before_publishing_update(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    Rebuilding before the update is published neither bumps again nor points the fallback at the unpublished build
    """
    first = run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained once")
    run_published(monkeypatch, input_dir, output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained twice")
    third = run_published(monkeypatch, input_dir, output_dir, published_path)

    assert third["en"]["model_version"] == RV + ".1"
    assert third["en"]["alternate_model_version"] == RV
    assert third["en"]["pos"]["ewt_charlm"]["alternate_md5"] == first["en"]["pos"]["ewt_charlm"]["md5"]
    assert third["en"]["alternate_default_md5"] == first["en"]["default_md5"]

def test_versions_second_update(monkeypatch, fake_config, input_dir, output_dir, published_path):
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained once")
    second = run_published(monkeypatch, input_dir, output_dir, published_path)
    publish(output_dir, published_path)

    write_model(input_dir, "depparse", "en_ewt_charlm_parser.pt", b"retrained parser")
    third = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert third["en"]["model_version"] == RV + ".2"
    # the fallbacks are relative to the published RV.1: the tagger is the same there, so it has none
    assert {key: value for key, value in fallbacks_in(third).items() if key[0] == "en"} == {
        ("en", "version", None): RV + ".1",
        ("en", "depparse", "ewt_charlm"): second["en"]["depparse"]["ewt_charlm"]["md5"],
        ("en", "default.zip", None): second["en"]["default_md5"],
    }

def model_entry(lang_resources, processor, package):
    """
    A model's entry as it appears in a revision, without its fallback md5
    """
    return {key: value for key, value in lang_resources[processor][package].items() if key != "alternate_md5"}

def test_revisions_recorded(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    Each new version records only the models and fields which changed, and every earlier version can be rebuilt
    """
    first = run_prepare(monkeypatch, input_dir, output_dir)
    assert all("revisions" not in first[lang] for lang in ("en", "fr", "multilingual"))
    publish(output_dir, published_path)

    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained tagger")
    second = run_published(monkeypatch, input_dir, output_dir, published_path)
    # only the tagger, and the default.zip it is part of
    assert second["en"]["revisions"] == {
        RV: {"models": {"pos": {"ewt_charlm": model_entry(first["en"], "pos", "ewt_charlm")}},
             "fields": {"default_md5": first["en"]["default_md5"]}},
    }
    assert "revisions" not in second["fr"]
    publish(output_dir, published_path)

    write_model(input_dir, "depparse", "en_ewt_charlm_parser.pt", b"retrained parser")
    third = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert third["en"]["model_version"] == RV + ".2"
    # the parser hadn't changed since RV, so it only appears in the revision of the version before it changed
    assert third["en"]["revisions"] == {
        RV: second["en"]["revisions"][RV],
        RV + ".1": {"models": {"depparse": {"ewt_charlm": model_entry(second["en"], "depparse", "ewt_charlm")}},
                    "fields": {"default_md5": second["en"]["default_md5"]}},
    }

    # stanza accepts the result, and rebuilds each version exactly
    resources = resources_common.load_resources_json(str(output_dir))
    assert resources_common.available_model_versions(resources["en"]) == [RV, RV + ".1", RV + ".2"]
    for version, built in ((RV, first), (RV + ".1", second), (RV + ".2", third)):
        selected = resources_common.select_model_version(resources, "en", version)["en"]
        assert selected["model_version"] == version
        assert resources_common.version_entry(selected) == resources_common.version_entry(built["en"])

def test_revisions_added_and_removed_models(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    A model added in a version is None in the revision before it, and a removed model keeps its entry there
    """
    first = run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "fr_extra_nocharlm_tagger.pt")
    os.remove(input_dir / "lemma" / "en_ewt_charlm_lemmatizer.pt")
    second = run_published(monkeypatch, input_dir, output_dir, published_path)

    assert second["fr"]["revisions"][RV]["models"] == {"pos": {"extra_nocharlm": None}}
    assert second["en"]["revisions"][RV]["models"] == {"lemma": {"ewt_charlm": model_entry(first["en"], "lemma", "ewt_charlm")}}
    # without the charlm lemmatizer, default_accurate changed, so the packages are kept too
    assert second["en"]["revisions"][RV]["fields"]["packages"] == first["en"]["packages"]

    resources = resources_common.load_resources_json(str(output_dir))
    for lang in ("en", "fr"):
        selected = resources_common.select_model_version(resources, lang, RV)[lang]
        assert resources_common.version_entry(selected) == resources_common.version_entry(first[lang])

def test_revisions_kept(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    Revisions are carried along by rebuilds which change nothing, and by clearing the fallbacks
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    second = run_published(monkeypatch, input_dir, output_dir, published_path)
    publish(output_dir, published_path)

    third = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert third["en"]["revisions"] == second["en"]["revisions"]
    fourth = run_published(monkeypatch, input_dir, output_dir, published_path, "--clear_alternate_md5")
    assert fourth["en"]["revisions"] == second["en"]["revisions"]
    fifth = run_prepare(monkeypatch, input_dir, output_dir, "--packages_only", "--clear_alternate_md5")
    assert fifth["en"]["revisions"] == second["en"]["revisions"]

def test_versions_unchanged_keeps_published_fallbacks(monkeypatch, fake_config, input_dir, output_dir, published_path):
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    second = run_published(monkeypatch, input_dir, output_dir, published_path)
    publish(output_dir, published_path)

    counter = CopyCounter(monkeypatch)
    third = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert counter.copied == []
    assert third == second
    assert read_tags(output_dir) == []

@pytest.mark.parametrize("change", ["add", "remove"])
def test_versions_added_or_removed_model(monkeypatch, fake_config, input_dir, output_dir, published_path, change):
    """
    Adding or removing a model is a new version too.  Neither change has a file to fall back to
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    if change == "add":
        write_model(input_dir, "pos", "fr_extra_nocharlm_tagger.pt")
    else:
        os.remove(input_dir / "lemma" / "en_ewt_charlm_lemmatizer.pt")
    lang = "fr" if change == "add" else "en"

    resources = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert resources[lang]["model_version"] == RV + ".1"
    assert fallbacks_in(resources) == {(lang, "version", None): RV}
    assert read_tags(output_dir) == [(lang, "v%s.1" % RV)]

def test_versions_lang(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    With --lang, the tags to create still include earlier unpublished updates of other languages
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    second = run_published(monkeypatch, input_dir, output_dir, published_path)

    write_model(input_dir, "pos", "fr_gsd_nocharlm_tagger.pt", b"retrained fr pos model")
    third = run_published(monkeypatch, input_dir, output_dir, published_path, "--lang", "fr")
    assert third["en"] == second["en"]
    assert versions_of(third) == {"en": RV + ".1", "fr": RV + ".1", "multilingual": RV}
    assert third["fr"]["alternate_model_version"] == RV
    assert read_tags(output_dir) == [("en", "v%s.1" % RV), ("fr", "v%s.1" % RV)]

def test_versions_after_interrupted_zips(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    A run interrupted while zipping doesn't change what the next run assigns
    """
    first = run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()
    with monkeypatch.context() as m:
        m.setattr(prepare_resources, "build_default_zips", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run_published(monkeypatch, input_dir, output_dir, published_path)

    second = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert second["en"]["model_version"] == RV + ".1"
    assert second["en"]["alternate_default_md5"] == first["en"]["default_md5"]
    assert second["en"]["default_md5"] != first["en"]["default_md5"]

def test_clear_fallbacks_packages_only(monkeypatch, fake_config, input_dir, output_dir, published_path, capsys):
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    write_model(input_dir, "pos", "fr_gsd_nocharlm_tagger.pt", b"retrained fr pos model")
    second = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert len(fallbacks_in(second)) == 6

    # --lang only clears that language
    counter = CopyCounter(monkeypatch)
    third = run_prepare(monkeypatch, input_dir, output_dir, "--packages_only", "--clear_alternate_md5", "--lang", "fr")
    assert {key[0] for key in fallbacks_in(third)} == {"en"}

    capsys.readouterr()
    fourth = run_prepare(monkeypatch, input_dir, output_dir, "--packages_only", "--clear_alternate_md5")
    assert "Removed 3 fallback field(s)" in capsys.readouterr().out
    assert fallbacks_in(fourth) == {}
    assert counter.copied == []
    # the versions stay, and everything other than the fallbacks is unchanged
    assert versions_of(fourth) == {"en": RV + ".1", "fr": RV + ".1", "multilingual": RV}
    prepare_resources.clear_alternate_md5s(second)
    assert fourth == second

def test_clear_fallbacks_with_build(monkeypatch, fake_config, input_dir, output_dir, published_path):
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    resources = run_published(monkeypatch, input_dir, output_dir, published_path, "--clear_alternate_md5")
    assert resources["en"]["model_version"] == RV + ".1"
    assert fallbacks_in(resources) == {}

def test_check_only_keeps_fallbacks(monkeypatch, fake_config, input_dir, output_dir, published_path):
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    run_published(monkeypatch, input_dir, output_dir, published_path)
    before = (output_dir / "resources.json").read_text()
    monkeypatch.setattr(sys, "argv", ["prepare_resources", "--input_dir", str(input_dir), "--output_dir", str(output_dir), "--packages_only", "--clear_alternate_md5", "--check_only"])
    prepare_resources.main()
    assert (output_dir / "resources.json").read_text() == before

def test_error_published_wrong_version(monkeypatch, fake_config, input_dir, output_dir, published_path, capsys):
    run_prepare(monkeypatch, input_dir, output_dir)
    resources = read_resources(output_dir)
    resources["fr"]["model_version"] = "1.2.3.4"
    published_path.parent.mkdir(parents=True)
    published_path.write_text(json.dumps(resources))
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    counter = CopyCounter(monkeypatch)
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["The published resources have model_version 1.2.3.4 for fr, which is not a version of %s" % RV],
                      "--published_resources", str(published_path))
    assert counter.copied == []

def test_error_published_missing(monkeypatch, fake_config, input_dir, output_dir, published_path, capsys):
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["Published resources file %s does not exist" % published_path],
                      "--published_resources", str(published_path))
    assert not output_dir.exists()

class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self.body = body
    def json(self):
        return self.body

def test_published_url(monkeypatch, fake_config, input_dir, output_dir, capsys):
    """
    The published resources can be a URL.  404 means nothing is published, any other failure is an error
    """
    urls = []
    responses = []
    def fake_get(url, timeout=None):
        urls.append(url)
        return responses.pop(0)
    monkeypatch.setattr(prepare_resources.requests, "get", fake_get)
    url = "https://example.com/resources_%s.json" % RV

    responses.append(FakeResponse(404))
    first = run_prepare(monkeypatch, input_dir, output_dir, "--published_resources", url)
    assert urls == [url]
    assert "Nothing published at %s" % url in capsys.readouterr().out
    assert versions_of(first) == {"en": RV, "fr": RV, "multilingual": RV}

    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    responses.append(FakeResponse(200, first))
    second = run_prepare(monkeypatch, input_dir, output_dir, "--published_resources", url)
    assert second["en"]["model_version"] == RV + ".1"

    responses.append(FakeResponse(503))
    counter = CopyCounter(monkeypatch)
    assert_fails_with(monkeypatch, capsys, input_dir, output_dir,
                      ["Could not read the published resources from %s: HTTP status 503" % url],
                      "--published_resources", url)
    assert counter.copied == []

def test_default_published_resources():
    url = prepare_resources.default_published_resources("1.16.0")
    assert url == "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.16.0.json"


def test_uses_lemma_classifier():
    datasets = {"en_ewt": None, "fr_gsd": None}
    language_charlms = {"en": "1billion"}

    def uses(short_name, charlm, dataset_charlms=None):
        return uses_lemma_classifier(short_name, charlm,
                                     classifier_datasets=datasets,
                                     language_charlms=language_charlms,
                                     dataset_charlms={} if dataset_charlms is None else dataset_charlms)

    # no classifier for this treebank, with or without a charlm
    assert not uses("en_gum", "1billion")
    assert not uses("en_gum", None)

    # en has a charlm, so only the charlm lemmatizer gets the classifier
    assert uses("en_ewt", "1billion")
    assert not uses("en_ewt", None)

    # fr has no charlm, so the nocharlm lemmatizer gets the classifier
    assert uses("fr_gsd", None)

    # a dataset-specific "no charlm" overrides the language default
    assert uses("en_ewt", None, {"en": {"ewt": None}})
    assert uses("en_ewt", None, {"en": {"ewt": ""}})

def test_default_lemma_charlm():
    language_charlms = {"en": "1billion"}
    assert default_lemma_charlm("en_ewt", language_charlms, {}) == "1billion"
    assert default_lemma_charlm("en_ewt", language_charlms, {"en": {"ewt": "pubmed"}}) == "pubmed"
    assert default_lemma_charlm("en_ewt", language_charlms, {"en": {"ewt": None}}) is None
    assert default_lemma_charlm("fr_gsd", language_charlms, {}) is None

def test_lemma_classifier_dependencies(monkeypatch, fake_config):
    """
    The lemmatizer with the contextual classifier attached needs a pretrain, and the others don't
    """
    monkeypatch.setattr(prepare_resources, "LEMMA_CLASSIFIER_DATASETS", {"en_ewt": None, "fr_gsd": None})
    charlm_deps = [{'model': 'forward_charlm', 'package': '1billion'}, {'model': 'backward_charlm', 'package': '1billion'}]
    pretrain_deps = [{'model': 'pretrain', 'package': 'conll17'}]

    assert prepare_resources.get_dependencies("lemma", "en", "ewt_charlm") == pretrain_deps + charlm_deps
    assert prepare_resources.get_dependencies("lemma", "en", "ewt_nocharlm") == []
    # fr has no charlm, so its nocharlm lemmatizer is the one with the classifier
    assert prepare_resources.get_dependencies("lemma", "fr", "gsd_nocharlm") == pretrain_deps

def test_lemma_classifier_no_charlm_resources(monkeypatch, fake_config, input_dir, output_dir):
    """
    A language with no charlm still packages the pretrain its contextual lemma classifier needs
    """
    monkeypatch.setattr(prepare_resources, "LEMMA_CLASSIFIER_DATASETS", {"fr_gsd": None})
    resources = run_prepare(monkeypatch, input_dir, output_dir)
    assert resources["fr"]["lemma"]["gsd_nocharlm"]["dependencies"] == [{'model': 'pretrain', 'package': 'conll17'}]
    assert "dependencies" not in resources["en"]["lemma"]["ewt_nocharlm"]

def test_revisions_models_from_different_versions(monkeypatch, fake_config, input_dir, output_dir, published_path):
    """
    An earlier version gets each model as it was at that version, even when the models last changed in different versions

    The parser changes in RV.1, and the tagger in RV.2 and RV.3.
    Asking for RV.2 gets the RV.2 tagger, not the newer RV.3 one, and
    the RV.1 parser, which is still the current one.
    """
    run_prepare(monkeypatch, input_dir, output_dir)
    publish(output_dir, published_path)
    write_model(input_dir, "depparse", "en_ewt_charlm_parser.pt", b"parser from 1")
    v1 = run_published(monkeypatch, input_dir, output_dir, published_path)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"tagger from 2")
    v2 = run_published(monkeypatch, input_dir, output_dir, published_path)
    publish(output_dir, published_path)
    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"tagger from 3")
    v3 = run_published(monkeypatch, input_dir, output_dir, published_path)
    assert v3["en"]["model_version"] == RV + ".3"

    resources = resources_common.load_resources_json(str(output_dir))
    selected = resources_common.select_model_version(resources, "en", RV + ".2")["en"]
    assert selected["pos"]["ewt_charlm"]["md5"] == v2["en"]["pos"]["ewt_charlm"]["md5"]
    assert selected["pos"]["ewt_charlm"]["md5"] != v3["en"]["pos"]["ewt_charlm"]["md5"]
    assert selected["depparse"]["ewt_charlm"]["md5"] == v1["en"]["depparse"]["ewt_charlm"]["md5"]
    assert selected["depparse"]["ewt_charlm"]["md5"] == v3["en"]["depparse"]["ewt_charlm"]["md5"]
    assert selected["default_md5"] == v2["en"]["default_md5"]
    # the parser changed once, so its earlier entry is in exactly one revision
    assert [version for version, revision in v3["en"]["revisions"].items() if "depparse" in revision.get("models", {})] == [RV]

def test_languages_with_only_pretrain_and_charlm(monkeypatch, fake_config, input_dir, output_dir):
    """
    A language with only pretrains and charlms gets no packages or default.zip, and isn't required in default_treebanks

    That holds for a --lang or --packages_only run too, where the
    language is read back from resources.json along with its model_version
    """
    write_model(input_dir, "forward_charlm", "bn_oscar_forward_charlm.pt")
    write_model(input_dir, "backward_charlm", "bn_oscar_backward_charlm.pt")
    write_model(input_dir, "pretrain", "ps_fasttext157_pretrain.pt")
    first = run_prepare(monkeypatch, input_dir, output_dir)
    for lang in ("bn", "ps"):
        assert first[lang]["model_version"] == RV
        assert "packages" not in first[lang]
        assert "default_md5" not in first[lang]
        assert not (output_dir / lang / "models" / "default.zip").exists()
    assert sorted(first["bn"]) == ["backward_charlm", "forward_charlm", "lang_name", "model_version"]

    write_model(input_dir, "pos", "en_ewt_charlm_tagger.pt", b"retrained en pos model")
    second = run_prepare(monkeypatch, input_dir, output_dir, "--lang", "en")
    assert second["bn"] == first["bn"]
    assert second["ps"] == first["ps"]

    third = run_prepare(monkeypatch, input_dir, output_dir, "--packages_only")
    assert third["bn"] == first["bn"]
