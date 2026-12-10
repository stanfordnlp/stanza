"""
Tests that names from resources.json can't put downloads or extracted files outside the model directory

resources.json is downloaded, and its language aliases, processor and
package names, and dependency names all become part of paths under the
model directory.  These tests use the attacks from a report of a path
traversal through those names, such as an alias of ../../site-packages
which put an extracted default.zip into the user's site-packages.
"""

import hashlib
import json
import os
from unittest.mock import patch
import zipfile

import pytest

import stanza
from stanza.resources import common

pytestmark = [pytest.mark.travis, pytest.mark.client]

@pytest.mark.parametrize("name", ["en", "zh-hans", "ontonotes-ww-multi_charlm", "1billion", "forward_charlm", "_x", "A9"])
def test_check_resource_name_accepts(name):
    common.check_resource_name(name, "test")

@pytest.mark.parametrize("name", ["", ".", "..", "../x", "x/..", "/tmp/x", "a/b", "a\\b", "C:x", "C:", "-rf",
                                  "a.b", "a b", "a\nb", "en\n", "a\x00b", "~", "$HOME", "ü", None, 3, ["en"]])
def test_check_resource_name_rejects(name):
    with pytest.raises(common.UnsafeResourceNameError):
        common.check_resource_name(name, "test")

def _poc_zip(tmp_path):
    """
    A default.zip with a .pth file in it, as in the reported attack.  It is only harmful if extracted into site-packages
    """
    zip_path = tmp_path / "poc.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("stanza_poc.pth", "import os; os.system('echo pwned')\n")
    return zip_path.read_bytes()

def _write_resources(model_dir, resources):
    with open(os.path.join(model_dir, "resources.json"), "w", encoding="utf-8") as fout:
        json.dump(resources, fout)

def _files_under(path):
    return sorted(os.path.relpath(os.path.join(root, name), path) for root, _, names in os.walk(path) for name in names)

def test_download_rejects_alias_traversal(tmp_path):
    """
    An alias which climbs out of the model directory must not decide where default.zip is downloaded or extracted
    """
    poc_zip = _poc_zip(tmp_path)
    model_dir = tmp_path / "home" / "stanza_resources"
    model_dir.mkdir(parents=True)
    escape = "../../site-packages"
    _write_resources(str(model_dir), {
        "english": {"alias": escape},
        escape: {"default_md5": hashlib.md5(poc_zip).hexdigest(), "lang_name": "English"},
        "url": "https://example.com/stanza-{lang}/v{resources_version}/{filename}",
    })

    requested = []
    def fake_download_file(url, path, proxies, raise_for_status=False):
        requested.append(path)
        with open(path, "wb") as fout:
            fout.write(poc_zip)
        return 200

    with patch("stanza.resources.common.download_file", side_effect=fake_download_file):
        with pytest.raises(common.UnsafeResourceNameError, match="alias of english"):
            common.download("english", model_dir=str(model_dir), download_json=False, verbose=False)
    assert requested == []
    assert not (tmp_path / "site-packages").exists()
    assert _files_under(tmp_path) == ["home/stanza_resources/resources.json", "poc.zip"]

def test_download_models_rejects_absolute_package(tmp_path):
    """
    An absolute package name would make os.path.join discard the model directory entirely
    """
    target = tmp_path / "written_by_pipeline"
    resources = {"en": {"ner": {str(target): {"md5": "0" * 32}}},
                 "url": "https://example.com/stanza-{lang}/v{resources_version}/{filename}"}
    with patch("stanza.resources.common.download_file") as fake_download_file:
        with pytest.raises(common.UnsafeResourceNameError, match="ner package"):
            common.download_models([["ner", str(target)]], resources, "en", model_dir=str(tmp_path / "models"), log_info=False)
        fake_download_file.assert_not_called()
    assert not os.path.exists(str(target) + ".pt")

@pytest.mark.parametrize("lang, key, value", [("../x", "ner", "ontonotes"), ("en", "/abs", "ontonotes"), ("en", "pretrain", "../../conll17")])
def test_download_models_rejects_unsafe_names(tmp_path, lang, key, value):
    with patch("stanza.resources.common.download_file") as fake_download_file:
        with pytest.raises(common.UnsafeResourceNameError):
            common.download_models([[key, value]], {lang: {}}, lang, model_dir=str(tmp_path), log_info=False)
        fake_download_file.assert_not_called()

def test_load_resources_json_rejects_unsafe_dependency(tmp_path):
    """
    Dependencies are downloaded along with the models which need them, so their names are checked too
    """
    _write_resources(str(tmp_path), {
        "en": {"pos": {"ewt_charlm": {"md5": "0" * 32, "dependencies": [{"model": "pretrain", "package": "../../../evil"}]}}},
    })
    with pytest.raises(common.UnsafeResourceNameError, match="dependency package of en pos ewt_charlm"):
        common.load_resources_json(str(tmp_path))

def test_load_resources_json_rejects_unsafe_package_mapping(tmp_path):
    _write_resources(str(tmp_path), {
        "en": {"ner": {"ontonotes": {"md5": "0" * 32}},
               "packages": {"default": {"ner": "ontonotes", "optional": {"coref": "../../x"}}}},
    })
    with pytest.raises(common.UnsafeResourceNameError, match="coref package in optional processors in en package default"):
        common.load_resources_json(str(tmp_path))

def test_load_resources_json_accepts_normal(tmp_path):
    resources = {
        "english": {"alias": "en"},
        "en": {"lang_name": "English", "default_md5": "0" * 32, "model_version": "1.16.0.1",
               "pos": {"ewt_charlm": {"md5": "0" * 32, "dependencies": [{"model": "pretrain", "package": "conll17"},
                                                                         {"model": "forward_charlm", "package": "1billion"}]}},
               "pretrain": {"conll17": {"md5": "0" * 32}},
               "packages": {"default": {"tokenize": "combined", "pos": "ewt_charlm", "lemma": "identity",
                                        "ner": ["ontonotes-ww-multi_charlm", "ncbi_disease"],
                                        "optional": {"coref": "udcoref_xlm-roberta-lora"}}},
               "default_processors": {"tokenize": "combined"}},
        "url": "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}",
    }
    _write_resources(str(tmp_path), resources)
    assert common.load_resources_json(str(tmp_path)) == resources

def test_pipeline_rejects_unsafe_resources(tmp_path):
    """
    Pipeline reads resources.json through the same loader, so it refuses the same names
    """
    _write_resources(str(tmp_path), {"english": {"alias": "../../site-packages"}})
    with pytest.raises(common.UnsafeResourceNameError, match="alias of english"):
        stanza.Pipeline("english", dir=str(tmp_path), download_method=None)

@pytest.mark.parametrize("version", ["1.16.0", "1.16.0.12", "2"])
def test_check_model_version_accepts(version):
    common.check_model_version(version, "test")

@pytest.mark.parametrize("version", ["", "1.16.0.", ".1", "1..2", "v1.16.0", "1.16.0/../x", "../1", "1.16.0\n", None, 1.16])
def test_check_model_version_rejects(version):
    with pytest.raises(common.UnsafeResourceNameError, match="model versions must be numbers separated by dots"):
        common.check_model_version(version, "test")

def _revision_resources(revision):
    return {"en": {"model_version": "1.16.0.1", "default_md5": "0" * 32,
                   "ner": {"ontonotes": {"md5": "0" * 32}},
                   "revisions": revision}}

def test_load_resources_json_accepts_revisions(tmp_path):
    resources = _revision_resources({"1.16.0": {"models": {"ner": {"ontonotes": {"md5": "1" * 32}, "added_later": None}},
                                                "fields": {"default_md5": "1" * 32,
                                                           "packages": {"default": {"ner": "ontonotes"}},
                                                           "removed_field": None}}})
    _write_resources(str(tmp_path), resources)
    assert common.load_resources_json(str(tmp_path)) == resources

@pytest.mark.parametrize("revision, message", [
    # an earlier version's models and fields become the language's entry when selected, so their names are checked the same way
    ({"1.16.0": {"models": {"ner": {"../../evil": {"md5": "0" * 32}}}}}, "en revision 1.16.0 ner package"),
    ({"1.16.0": {"models": {"pos": {"ewt": {"md5": "0" * 32, "dependencies": [{"model": "pretrain", "package": "/tmp/x"}]}}}}},
     "dependency package of en revision 1.16.0 pos ewt"),
    ({"1.16.0": {"models": {"../pos": {}}}}, "processor of en revision 1.16.0"),
    ({"1.16.0": {"models": {"ner": "not models"}}}, "en revision 1.16.0 ner"),
    ({"1.16.0": {"fields": {"packages": {"default": {"ner": "../x"}}}}}, "ner package in en revision 1.16.0 package default"),
    ({"1.16.0": {"fields": {"ner": {"../x": {"md5": "0" * 32}}}}}, "en revision 1.16.0 ner package"),
    ({"../x": {}}, "revision of en"),
    ({"1.16.0": "not a revision"}, "en revision 1.16.0"),
    ({"1.16.0": {"something_else": {}}}, "en revision 1.16.0"),
    # revisions are only one level deep
    ({"1.16.0": {"fields": {"revisions": {"1.15.0": {}}}}}, "en revision 1.16.0 revisions package"),
])
def test_load_resources_json_rejects_unsafe_revision(tmp_path, revision, message):
    _write_resources(str(tmp_path), _revision_resources(revision))
    with pytest.raises(common.UnsafeResourceNameError, match=message):
        common.load_resources_json(str(tmp_path))

def test_load_resources_json_rejects_unsafe_model_version(tmp_path):
    resources = _revision_resources({})
    resources["en"]["alternate_model_version"] = "1.16.0/../../x"
    _write_resources(str(tmp_path), resources)
    with pytest.raises(common.UnsafeResourceNameError, match="alternate_model_version of en"):
        common.load_resources_json(str(tmp_path))
