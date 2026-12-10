"""
Test various resource downloading functions from resources/common.py
"""

import hashlib
import json
import logging
import os
import pytest
import requests
import tempfile
from unittest.mock import patch
import zipfile

import stanza
from stanza.resources import common
from stanza.tests import TEST_MODELS_DIR, TEST_WORKING_DIR

pytestmark = [pytest.mark.travis, pytest.mark.client]

def test_assert_file_exists():
    with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
        filename = os.path.join(test_dir, "test.txt")
        with pytest.raises(FileNotFoundError):
            common.assert_file_exists(filename)

        with open(filename, "w", encoding="utf-8") as fout:
            fout.write("Unban mox opal!")
        # MD5 of the fake model file, not any real model files in the system
        EXPECTED_MD5 = "44dbf21b4e89cea5184615a72a825a36"
        common.assert_file_exists(filename)
        common.assert_file_exists(filename, md5=EXPECTED_MD5)

        with pytest.raises(ValueError):
            common.assert_file_exists(filename, md5="12345")

        with pytest.raises(ValueError):
            common.assert_file_exists(filename, md5="12345", alternate_md5="12345")

        common.assert_file_exists(filename, md5="12345", alternate_md5=EXPECTED_MD5)


FILE_CONTENT = b"Unban mox opal!"
# MD5 of FILE_CONTENT, verified independently
FILE_CONTENT_MD5 = hashlib.md5(FILE_CONTENT).hexdigest()

NON_HF_URL = "http://nlp.stanford.edu/software/stanza/fake_model.pt"
HF_URL = "https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.13.0/models/ner/fake_model.pt"


class FakeResponse:
    """
    Minimal mock of a requests.Response sufficient for download_file.
    """
    def __init__(self, content=FILE_CONTENT, status_code=200):
        self.status_code = status_code
        self._content = content
        self.headers = {"content-length": str(len(content))}

    def iter_content(self, chunk_size=131072):
        yield self._content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(
                f"{self.status_code} Client Error", response=self
            )


def test_parse_hf_url():
    """
    Test that _parse_hf_url correctly identifies HF URLs and extracts components,
    and returns None for non-HF URLs.
    """
    result = common._parse_hf_url(HF_URL)
    assert result == ("stanfordnlp/stanza-en", "v1.13.0", "models/ner/fake_model.pt")

    assert common._parse_hf_url(NON_HF_URL) is None
    assert common._parse_hf_url("https://github.com/stanfordnlp/stanza") is None
    assert common._parse_hf_url("") is None


def test_download_file_non_hf():
    """
    Test the raw requests path in download_file using a non-HF URL.

    requests.get is mocked so no network traffic is generated.
    Verifies that chunked content is written correctly to the destination.
    """
    with patch("stanza.resources.common.requests.get", return_value=FakeResponse()):
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
            dest = os.path.join(test_dir, "fake_model.pt")
            status = common.download_file(NON_HF_URL, dest, proxies=None)
            assert status == 200
            assert os.path.exists(dest)
            assert common.get_md5(dest) == FILE_CONTENT_MD5


def test_download_file_non_hf_404():
    """
    Test that download_file raises on a 404 when raise_for_status=True,
    and does not raise when raise_for_status=False (default).
    """
    with patch("stanza.resources.common.requests.get", return_value=FakeResponse(content=b"", status_code=404)):
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
            dest = os.path.join(test_dir, "fake_model.pt")

            # default: no exception, but status code reflects the failure
            status = common.download_file(NON_HF_URL, dest, proxies=None)
            assert status == 404

            with pytest.raises(requests.exceptions.HTTPError):
                common.download_file(NON_HF_URL, dest, proxies=None, raise_for_status=True)


def test_download_file_hf_url_with_proxies():
    """
    Test that a HF URL with proxies set falls back to the raw requests path
    rather than going through hf_hub_download.
    """
    with patch("stanza.resources.common.requests.get", return_value=FakeResponse()) as mock_get:
        with patch("stanza.resources.common.huggingface_hub.hf_hub_download") as mock_hf:
            with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
                dest = os.path.join(test_dir, "fake_model.pt")
                proxies = {"https": "http://proxy.example.com:8080"}
                status = common.download_file(HF_URL, dest, proxies=proxies)
                assert status == 200
                mock_get.assert_called_once()
                mock_hf.assert_not_called()
                assert common.get_md5(dest) == FILE_CONTENT_MD5


def test_download_tokenize_mwt():
    with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
        stanza.download("en", model_dir=test_dir, processors="tokenize", package="ewt", verbose=False)
        pipeline = stanza.Pipeline("en", model_dir=test_dir, processors="tokenize", package="ewt")
        assert isinstance(pipeline, stanza.Pipeline)
        # mwt should be added to the list
        assert len(pipeline.loaded_processors) == 2


def _fake_request_file(url, path, *args, **kwargs):
    """
    Stand-in for request_file: creates the destination file without hitting
    the network.  resources.json is handled by writing the real resources dict
    (already loaded from TEST_MODELS_DIR) into the temp dir before download()
    is called, so this mock only needs to stub out model .pt file downloads.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").close()

def test_download_non_default():
    """
    Test the download path for a single file rather than the default zip.
 
    The expectation is that an NER model will also download two charlm models
    and a pretrain.  If that layout changes on purpose, this test will fail
    and will need to be updated.
 
    The real resources.json is loaded from TEST_MODELS_DIR so the dependency
    resolution reflects the actual package structure.  request_file is mocked
    so no network traffic is generated.
    """
    resources = common.load_resources_json(TEST_MODELS_DIR)
 
    with patch("stanza.resources.common.request_file", side_effect=_fake_request_file):
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
            # Write the real resources.json into the temp dir so download()
            # can load it without fetching from the network.
            resources_path = os.path.join(test_dir, "resources.json")
            with open(resources_path, "w", encoding="utf-8") as fh:
                json.dump(resources, fh)

            stanza.download(
                "en",
                model_dir=test_dir,
                processors="ner",
                package="ontonotes_charlm",
                verbose=False,
                download_json=False,
            )

            assert sorted(os.listdir(test_dir)) == ["en", "resources.json"]
            en_dir = os.path.join(test_dir, "en")
            en_dir_listing = sorted(os.listdir(en_dir))
            assert en_dir_listing == ["backward_charlm", "forward_charlm", "ner", "pretrain"]
            assert os.listdir(os.path.join(en_dir, "ner")) == ["ontonotes_charlm.pt"]
            for i in en_dir_listing:
                assert len(os.listdir(os.path.join(en_dir, i))) == 1


def test_download_two_models():
    """
    Test the download path for two NER models

    The package system should now allow for multiple NER models to be
    specified, and a consequence of that is it should be possible to
    download two models at once

    The expectation is that the two different NER models both download
    a different forward & backward charlm.  If that changes, the test
    will fail.  Best way to update it will be two different models
    which download two different charlms
    """
    resources = common.load_resources_json(TEST_MODELS_DIR)

    with patch("stanza.resources.common.request_file", side_effect=_fake_request_file):
        with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
            resources_path = os.path.join(test_dir, "resources.json")
            with open(resources_path, "w", encoding="utf-8") as fh:
                json.dump(resources, fh)

            stanza.download("en", model_dir=test_dir, processors="ner", package={"ner": ["ontonotes_charlm", "anatem"]}, verbose=False, download_json=False)
            assert sorted(os.listdir(test_dir)) == ['en', 'resources.json']
            en_dir = os.path.join(test_dir, 'en')
            en_dir_listing = sorted(os.listdir(en_dir))
            assert en_dir_listing == ['backward_charlm', 'forward_charlm', 'ner', 'pretrain']
            assert sorted(os.listdir(os.path.join(en_dir, 'ner'))) == ['anatem.pt', 'ontonotes_charlm.pt']
            for i in en_dir_listing:
                assert len(os.listdir(os.path.join(en_dir, i))) == 2


def test_process_pipeline_parameters():
    """
    Test a few options for specifying which processors to load
    """
    with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
        lang, model_dir, package, processors = common.process_pipeline_parameters("en", test_dir, None, "tokenize,pos")
        assert processors == {"tokenize": "default", "pos": "default"}
        assert package == None

        lang, model_dir, package, processors = common.process_pipeline_parameters("en", test_dir, {"tokenize": "spacy"}, "tokenize,pos")
        assert processors == {"tokenize": "spacy", "pos": "default"}
        assert package == None

        lang, model_dir, package, processors = common.process_pipeline_parameters("en", test_dir, {"pos": "ewt"}, "tokenize,pos")
        assert processors == {"tokenize": "default", "pos": "ewt"}
        assert package == None

        lang, model_dir, package, processors = common.process_pipeline_parameters("en", test_dir, "ewt", "tokenize,pos")
        assert processors == {"tokenize": "ewt", "pos": "ewt"}
        assert package == None

def test_language_resources():
    resources = common.load_resources_json(TEST_MODELS_DIR)

    # check that an unknown language comes back as None
    bad_lang = 'z'
    while bad_lang in resources and len(bad_lang) < 100:
        bad_lang = bad_lang + 'z'
    assert bad_lang not in resources
    assert common.get_language_resources(resources, bad_lang) == None

    # check the parameters of the test make sense
    # there should be 'zh' which is an alias of 'zh-hans'
    assert "zh" in resources
    assert "alias" in resources["zh"]
    assert resources["zh"]["alias"] == "zh-hans"

    # check that getting the resources for either 'zh' or 'zh-hans'
    # return the simplified Chinese resources
    zh_resources = common.get_language_resources(resources, "zh")
    assert "tokenize" in zh_resources
    assert "alias" not in zh_resources
    assert "Chinese" in zh_resources["lang_name"]

    zh_hans_resources = common.get_language_resources(resources, "zh-hans")
    assert zh_resources == zh_hans_resources


def test_download_restores_logging_level(tmp_path, monkeypatch, caplog):
    """download() must temporarily change the logger level, then restore it."""
    # caplog puts the level back after the test
    caplog.set_level(logging.WARNING, logger='stanza')
    observed_level_during = []

    original_load = common.load_resources_json
    def capturing_load(model_dir):
        observed_level_during.append(stanza.logger.level)
        return original_load(model_dir)

    monkeypatch.setattr(common, 'load_resources_json', capturing_load)

    common.download('en', model_dir=TEST_MODELS_DIR, logging_level='DEBUG', processors=['tokenize'], download_json=False)

    # Level was actually changed to DEBUG during the call
    assert observed_level_during == [logging.DEBUG], (
        f"Expected DEBUG ({logging.DEBUG}) during download, got {observed_level_during}"
    )
    # And restored to WARNING afterwards
    assert stanza.logger.level == logging.WARNING, (
        f"Expected WARNING ({logging.WARNING}) after download, got {stanza.logger.level}"
    )


def _make_malicious_zip(zip_path, member_name, content=b"pwned"):
    """
    Build a zip file containing a single entry whose name is `member_name`.

    zipfile.ZipFile.write() would normalize a path like this, so we use
    writestr() with an explicit ZipInfo, which does not sanitize the name -
    this mirrors what a maliciously crafted zip looks like on disk.
    """
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(zipfile.ZipInfo(member_name), content)


def test_unzip_blocks_relative_traversal():
    """
    A zip entry like "../../evil.txt" should not be extracted outside
    the target directory.
    """
    with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
        target_dir = os.path.join(test_dir, "target")
        os.makedirs(target_dir)
        zip_path = os.path.join(target_dir, "evil.zip")
        _make_malicious_zip(zip_path, "../../evil.txt")

        with pytest.raises(ValueError):
            common.unzip(target_dir, "evil.zip")

        # nothing should have escaped onto disk outside test_dir
        assert not os.path.exists(os.path.join(test_dir, "..", "evil.txt"))
        escaped_path = os.path.normpath(os.path.join(target_dir, "..", "..", "evil.txt"))
        assert not os.path.exists(escaped_path)


def test_unzip_blocks_nested_traversal():
    """
    Traversal hidden a few directories deep, e.g. "subdir/../../../evil.txt",
    should also be rejected.
    """
    with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
        target_dir = os.path.join(test_dir, "target")
        os.makedirs(target_dir)
        zip_path = os.path.join(target_dir, "evil.zip")
        _make_malicious_zip(zip_path, "subdir/../../../evil.txt")

        with pytest.raises(ValueError):
            common.unzip(target_dir, "evil.zip")


def test_unzip_blocks_absolute_path():
    """
    A zip entry with an absolute path should not be written to that
    absolute location.
    """
    with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
        target_dir = os.path.join(test_dir, "target")
        os.makedirs(target_dir)
        zip_path = os.path.join(target_dir, "evil.zip")

        # a path well outside any plausible target dir
        absolute_evil = os.path.join(tempfile.gettempdir(), "stanza_test_evil_absolute.txt")
        _make_malicious_zip(zip_path, absolute_evil)

        with pytest.raises(ValueError):
            common.unzip(target_dir, "evil.zip")

        assert not os.path.exists(absolute_evil)


def test_unzip_allows_well_formed_zip():
    """
    Sanity check: a normal zip with safe relative paths should still
    extract correctly after the path-safety check is added.
    """
    with tempfile.TemporaryDirectory(dir=TEST_WORKING_DIR) as test_dir:
        target_dir = os.path.join(test_dir, "target")
        os.makedirs(target_dir)
        zip_path = os.path.join(target_dir, "good.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("models/default.pt", b"fake model data")
            zf.writestr("readme.txt", b"safe content")

        common.unzip(target_dir, "good.zip")

        assert os.path.exists(os.path.join(target_dir, "models", "default.pt"))
        assert os.path.exists(os.path.join(target_dir, "readme.txt"))


def _write_default_resources(model_dir, default_md5, alternate_default_md5=None):
    """
    Write a minimal resources.json with just a default.zip for English
    """
    en = {"lang_name": "English", "default_md5": default_md5}
    if alternate_default_md5 is not None:
        en["alternate_default_md5"] = alternate_default_md5
    resources = {"en": en, "url": "https://example.com/stanza-{lang}/v{resources_version}/{filename}"}
    with open(os.path.join(model_dir, "resources.json"), "w", encoding="utf-8") as fout:
        json.dump(resources, fout)

def _zip_bytes(tmp_path, name, contents):
    """
    The bytes of a default.zip with a single pos model in it
    """
    zip_path = tmp_path / name
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("pos/ewt.pt", contents)
    return zip_path.read_bytes()

def test_download_default_alternate_md5(tmp_path):
    """
    A default.zip matching alternate_default_md5 is accepted

    This happens when resources.json has been updated but the new
    default.zip hasn't been uploaded yet, so the old one is downloaded
    """
    old_zip = _zip_bytes(tmp_path, "old.zip", b"old model")
    new_zip = _zip_bytes(tmp_path, "new.zip", b"new model")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _write_default_resources(str(model_dir), hashlib.md5(new_zip).hexdigest(), hashlib.md5(old_zip).hexdigest())

    def fake_download_file(url, path, proxies, raise_for_status=False):
        with open(path, "wb") as fout:
            fout.write(old_zip)
        return 200

    with patch("stanza.resources.common.download_file", side_effect=fake_download_file):
        common.download("en", model_dir=str(model_dir), download_json=False, verbose=False)
    with open(model_dir / "en" / "pos" / "ewt.pt", "rb") as fin:
        assert fin.read() == b"old model"

def test_download_default_wrong_md5(tmp_path):
    """
    Without an alternate_default_md5, an out of date default.zip is still rejected
    """
    old_zip = _zip_bytes(tmp_path, "old.zip", b"old model")
    new_zip = _zip_bytes(tmp_path, "new.zip", b"new model")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _write_default_resources(str(model_dir), hashlib.md5(new_zip).hexdigest())

    def fake_download_file(url, path, proxies, raise_for_status=False):
        with open(path, "wb") as fout:
            fout.write(old_zip)
        return 200

    with patch("stanza.resources.common.download_file", side_effect=fake_download_file):
        with pytest.raises(ValueError):
            common.download("en", model_dir=str(model_dir), download_json=False, verbose=False)


def _write_versioned_resources(model_dir, en):
    """
    Write a resources.json with the given English entry and a url template which shows the version
    """
    en = dict(en, lang_name="English")
    resources = {"en": en, "url": "https://example.com/stanza-{lang}/v{resources_version}/{filename}"}
    with open(os.path.join(model_dir, "resources.json"), "w", encoding="utf-8") as fout:
        json.dump(resources, fout)

class _FakeHub:
    """
    Serves files by url, with a 404 for any url it doesn't have, and records each url requested
    """
    def __init__(self, files):
        self.files = files
        self.requested = []

    def __call__(self, url, path, proxies, raise_for_status=False):
        self.requested.append(url)
        if url not in self.files:
            raise requests.HTTPError("404 Client Error: Not Found for url: %s" % url)
        with open(path, "wb") as fout:
            fout.write(self.files[url])
        return 200

def test_download_default_model_version(tmp_path):
    """
    default.zip comes from the language's model_version, not the resources version
    """
    new_zip = _zip_bytes(tmp_path, "new.zip", b"new model")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _write_versioned_resources(str(model_dir), {"default_md5": hashlib.md5(new_zip).hexdigest(), "model_version": "1.16.0.2"})

    hub = _FakeHub({"https://example.com/stanza-en/v1.16.0.2/default.zip": new_zip})
    with patch("stanza.resources.common.download_file", side_effect=hub):
        common.download("en", model_dir=str(model_dir), download_json=False, verbose=False, resources_version="1.16.0")
    assert hub.requested == ["https://example.com/stanza-en/v1.16.0.2/default.zip"]
    with open(model_dir / "en" / "pos" / "ewt.pt", "rb") as fin:
        assert fin.read() == b"new model"

def test_download_default_no_model_version(tmp_path):
    """
    A resources.json without model_version uses the resources version, as before model versions existed
    """
    new_zip = _zip_bytes(tmp_path, "new.zip", b"new model")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _write_versioned_resources(str(model_dir), {"default_md5": hashlib.md5(new_zip).hexdigest()})

    hub = _FakeHub({"https://example.com/stanza-en/v1.15.0/default.zip": new_zip})
    with patch("stanza.resources.common.download_file", side_effect=hub):
        common.download("en", model_dir=str(model_dir), download_json=False, verbose=False, resources_version="1.15.0")
    assert hub.requested == ["https://example.com/stanza-en/v1.15.0/default.zip"]

def test_download_default_falls_back(tmp_path):
    """
    If the new model_version isn't tagged yet, default.zip comes from alternate_model_version
    """
    old_zip = _zip_bytes(tmp_path, "old.zip", b"old model")
    new_zip = _zip_bytes(tmp_path, "new.zip", b"new model")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _write_versioned_resources(str(model_dir), {"default_md5": hashlib.md5(new_zip).hexdigest(),
                                                "alternate_default_md5": hashlib.md5(old_zip).hexdigest(),
                                                "model_version": "1.16.0.2",
                                                "alternate_model_version": "1.16.0.1"})

    hub = _FakeHub({"https://example.com/stanza-en/v1.16.0.1/default.zip": old_zip})
    with patch("stanza.resources.common.download_file", side_effect=hub):
        common.download("en", model_dir=str(model_dir), download_json=False, verbose=False, resources_version="1.16.0")
    assert hub.requested == ["https://example.com/stanza-en/v1.16.0.2/default.zip",
                             "https://example.com/stanza-en/v1.16.0.1/default.zip"]
    with open(model_dir / "en" / "pos" / "ewt.pt", "rb") as fin:
        assert fin.read() == b"old model"

def test_download_default_no_fallback(tmp_path):
    """
    Without alternate_model_version, a missing model_version is an error
    """
    new_zip = _zip_bytes(tmp_path, "new.zip", b"new model")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _write_versioned_resources(str(model_dir), {"default_md5": hashlib.md5(new_zip).hexdigest(), "model_version": "1.16.0.2"})

    hub = _FakeHub({})
    with patch("stanza.resources.common.download_file", side_effect=hub):
        with pytest.raises(requests.HTTPError):
            common.download("en", model_dir=str(model_dir), download_json=False, verbose=False, resources_version="1.16.0")
    assert hub.requested == ["https://example.com/stanza-en/v1.16.0.2/default.zip"]

def test_download_models_falls_back(tmp_path):
    """
    Individual models fall back the same way, accepting the alternate md5 of a changed model
    """
    old_pos, new_pos = b"old pos model", b"new pos model"
    pretrain = b"unchanged pretrain"
    resources = {
        "en": {"model_version": "1.16.0.2", "alternate_model_version": "1.16.0.1",
               "pos": {"ewt_charlm": {"md5": hashlib.md5(new_pos).hexdigest(),
                                      "alternate_md5": hashlib.md5(old_pos).hexdigest()}},
               "pretrain": {"conll17": {"md5": hashlib.md5(pretrain).hexdigest()}}},
        "url": "https://example.com/stanza-{lang}/v{resources_version}/{filename}",
    }
    hub = _FakeHub({"https://example.com/stanza-en/v1.16.0.1/pos/ewt_charlm.pt": old_pos,
                    "https://example.com/stanza-en/v1.16.0.1/pretrain/conll17.pt": pretrain})
    with patch("stanza.resources.common.download_file", side_effect=hub):
        common.download_models([["pos", "ewt_charlm"], ["pretrain", "conll17"]], resources, "en",
                               model_dir=str(tmp_path), resources_version="1.16.0", log_info=False)
    assert hub.requested == ["https://example.com/stanza-en/v1.16.0.2/pos/ewt_charlm.pt",
                             "https://example.com/stanza-en/v1.16.0.1/pos/ewt_charlm.pt",
                             "https://example.com/stanza-en/v1.16.0.2/pretrain/conll17.pt",
                             "https://example.com/stanza-en/v1.16.0.1/pretrain/conll17.pt"]
    with open(tmp_path / "en" / "pos" / "ewt_charlm.pt", "rb") as fin:
        assert fin.read() == old_pos

def test_download_models_unknown_model(tmp_path):
    resources = {"en": {"model_version": "1.16.0", "pos": {}}, "url": "https://example.com/{lang}/v{resources_version}/{filename}"}
    with pytest.raises(ValueError, match="Cannot find the following processor and model name combination: pos, ewt_charlm"):
        common.download_models([["pos", "ewt_charlm"]], resources, "en", model_dir=str(tmp_path), log_info=False)


def _english_version(tokenizer, tokenizer_md5, default_md5):
    return {"lang_name": "English", "default_md5": default_md5,
            "tokenize": {tokenizer: {"md5": tokenizer_md5}},
            "pretrain": {"conll17": {"md5": "9" * 32}},
            "packages": {"default": {"tokenize": tokenizer}}}

def _versioned_resources(old_md5, new_md5):
    """
    English at model version 1.16.0.2, with revisions back to 1.16.0

    Each version has its own tokenizer and default.zip.  The pretrain
    never changes, so it is in no revision.
    """
    old = _english_version("old_tok", "1" * 32, old_md5)
    mid = _english_version("mid_tok", "3" * 32, "3" * 32)
    new = _english_version("new_tok", "2" * 32, new_md5)
    en = dict(new, model_version="1.16.0.2",
              revisions={"1.16.0.1": common.revision_changes(mid, new),
                         "1.16.0": common.revision_changes(old, mid)})
    return {"english": {"alias": "en"}, "en": en,
            "url": "https://example.com/stanza-{lang}/v{resources_version}/{filename}"}

def test_revision_changes():
    """
    A revision has only what changed, with None for anything the earlier version didn't have
    """
    old = _english_version("old_tok", "1" * 32, "a" * 32)
    new = _english_version("new_tok", "2" * 32, "b" * 32)
    new["ner"] = {"ontonotes": {"md5": "4" * 32}}
    revision = common.revision_changes(old, new)
    assert revision == {"models": {"tokenize": {"old_tok": {"md5": "1" * 32}, "new_tok": None},
                                   "ner": {"ontonotes": None}},
                        "fields": {"default_md5": "a" * 32,
                                   "packages": {"default": {"tokenize": "old_tok"}}}}
    assert common.apply_revision(new, revision) == old
    assert common.revision_changes(new, new) == {}
    # the language's name belongs to no version
    assert common.revision_changes(dict(old, lang_name="Old English"), old) == {}

def test_select_model_version():
    resources = _versioned_resources("a" * 32, "b" * 32)
    assert common.select_model_version(resources, "en", None) is resources
    assert common.select_model_version(resources, "en", "1.16.0.2") is resources

    for version, tokenizer, default_md5 in (("1.16.0", "old_tok", "a" * 32), ("1.16.0.1", "mid_tok", "3" * 32)):
        selected = common.select_model_version(resources, "en", version)
        assert selected["en"]["model_version"] == version
        assert selected["en"]["default_md5"] == default_md5
        assert list(selected["en"]["tokenize"]) == [tokenizer]
        assert selected["en"]["packages"]["default"] == {"tokenize": tokenizer}
        assert selected["en"]["pretrain"] == {"conll17": {"md5": "9" * 32}}
        assert selected["en"]["lang_name"] == "English"
        assert "revisions" not in selected["en"]
        assert selected["english"] == {"alias": "en"}
    # the original resources are unchanged
    assert resources["en"]["model_version"] == "1.16.0.2"
    assert list(resources["en"]["tokenize"]) == ["new_tok"]

    assert common.available_model_versions(resources["en"]) == ["1.16.0", "1.16.0.1", "1.16.0.2"]
    with pytest.raises(common.UnknownModelVersionError, match="Available versions: 1.16.0, 1.16.0.1, 1.16.0.2"):
        common.select_model_version(resources, "en", "1.16.0.7")
    with pytest.raises(common.UnknownModelVersionError, match="no model versions in this resources.json"):
        common.select_model_version({"en": {"default_md5": "a" * 32}}, "en", "1.16.0")

def test_download_earlier_model_version(tmp_path):
    """
    download(model_version=...) gets that version's default.zip, from that version's tag, checked against its md5
    """
    old_zip = _zip_bytes(tmp_path, "old.zip", b"old model")
    new_zip = _zip_bytes(tmp_path, "new.zip", b"new model")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    with open(model_dir / "resources.json", "w") as fout:
        json.dump(_versioned_resources(hashlib.md5(old_zip).hexdigest(), hashlib.md5(new_zip).hexdigest()), fout)

    hub = _FakeHub({"https://example.com/stanza-en/v1.16.0/default.zip": old_zip,
                    "https://example.com/stanza-en/v1.16.0.2/default.zip": new_zip})
    with patch("stanza.resources.common.download_file", side_effect=hub):
        # through the alias, as stanza.download("english", ...) would be
        common.download("english", model_dir=str(model_dir), download_json=False, verbose=False, model_version="1.16.0")
        with open(model_dir / "en" / "pos" / "ewt.pt", "rb") as fin:
            assert fin.read() == b"old model"

        common.download("en", model_dir=str(model_dir), download_json=False, verbose=False)
        with open(model_dir / "en" / "pos" / "ewt.pt", "rb") as fin:
            assert fin.read() == b"new model"
    assert hub.requested == ["https://example.com/stanza-en/v1.16.0/default.zip",
                             "https://example.com/stanza-en/v1.16.0.2/default.zip"]

def test_download_unknown_model_version(tmp_path):
    with open(tmp_path / "resources.json", "w") as fout:
        json.dump(_versioned_resources("a" * 32, "b" * 32), fout)
    with patch("stanza.resources.common.download_file") as fake_download_file:
        with pytest.raises(common.UnknownModelVersionError):
            common.download("en", model_dir=str(tmp_path), download_json=False, verbose=False, model_version="1.15.0")
        fake_download_file.assert_not_called()

class _StopPipeline(Exception):
    pass

def test_pipeline_earlier_model_version(tmp_path):
    """
    Pipeline(model_version=...) chooses and downloads its models from that version's entry
    """
    with open(tmp_path / "resources.json", "w") as fout:
        json.dump(_versioned_resources("a" * 32, "b" * 32), fout)
    calls = []
    def fake_download_models(download_list, resources, lang, **kwargs):
        calls.append((download_list, resources[lang]["model_version"]))
        raise _StopPipeline()

    for model_version, expected in ((None, (["tokenize", "new_tok"], "1.16.0.2")), ("1.16.0", (["tokenize", "old_tok"], "1.16.0"))):
        calls.clear()
        with patch("stanza.pipeline.core.download_models", side_effect=fake_download_models):
            with pytest.raises(_StopPipeline):
                stanza.Pipeline("english", dir=str(tmp_path), processors="tokenize",
                                download_method=stanza.DownloadMethod.REUSE_RESOURCES, model_version=model_version)
        assert calls == [([expected[0]], expected[1])]

    with pytest.raises(common.UnknownModelVersionError):
        stanza.Pipeline("en", dir=str(tmp_path), processors="tokenize", download_method=None, model_version="9.9.9")
    with pytest.raises(common.UnknownModelVersionError):
        stanza.Pipeline("qqq", dir=str(tmp_path), processors="tokenize", download_method=None, model_version="1.16.0",
                        allow_unknown_language=True)

def _offline_resources(tmp_path, old_tok_contents):
    """
    _versioned_resources with a real md5 for the 1.16.0 tokenizer, written to tmp_path/resources.json
    """
    resources = _versioned_resources("a" * 32, "b" * 32)
    resources["en"]["revisions"]["1.16.0"]["models"]["tokenize"]["old_tok"]["md5"] = hashlib.md5(old_tok_contents).hexdigest()
    with open(tmp_path / "resources.json", "w") as fout:
        json.dump(resources, fout)
    return resources

def test_check_model_files(tmp_path):
    old_tok = b"old tokenizer"
    resources = common.select_model_version(_offline_resources(tmp_path, old_tok), "en", "1.16.0")
    download_list = [["tokenize", "old_tok"]]

    with pytest.raises(common.ModelVersionMismatchError, match="en/tokenize/old_tok.pt: missing"):
        common.check_model_files(download_list, resources, "en", str(tmp_path), "1.16.0")

    (tmp_path / "en" / "tokenize").mkdir(parents=True)
    (tmp_path / "en" / "tokenize" / "old_tok.pt").write_bytes(b"some other version")
    with pytest.raises(common.ModelVersionMismatchError, match="en/tokenize/old_tok.pt: md5 .*, but version 1.16.0 has"):
        common.check_model_files(download_list, resources, "en", str(tmp_path), "1.16.0")

    (tmp_path / "en" / "tokenize" / "old_tok.pt").write_bytes(old_tok)
    common.check_model_files(download_list, resources, "en", str(tmp_path), "1.16.0")

    with pytest.raises(common.ModelVersionMismatchError, match="en/tokenize/new_tok.pt: not a model of version 1.16.0"):
        common.check_model_files([["tokenize", "new_tok"]], resources, "en", str(tmp_path), "1.16.0")

def test_check_model_files_alternate_md5(tmp_path):
    """
    A file which only matches a model's alternate_md5 is from a different version, so it doesn't count
    """
    previous = b"previous tokenizer"
    resources = {"en": {"model_version": "1.16.0.1",
                        "tokenize": {"tok": {"md5": "2" * 32, "alternate_md5": hashlib.md5(previous).hexdigest()}}}}
    (tmp_path / "en" / "tokenize").mkdir(parents=True)
    (tmp_path / "en" / "tokenize" / "tok.pt").write_bytes(previous)
    with pytest.raises(common.ModelVersionMismatchError):
        common.check_model_files([["tokenize", "tok"]], resources, "en", str(tmp_path), "1.16.0.1")

def test_pipeline_model_version_without_downloads(tmp_path):
    """
    With download_method=None, a requested model_version is checked against the models on disk, and nothing is downloaded
    """
    old_tok = b"old tokenizer"
    _offline_resources(tmp_path, old_tok)
    def no_downloads(*args, **kwargs):
        raise AssertionError("download_models should not be called with download_method=None")

    with patch("stanza.pipeline.core.download_models", side_effect=no_downloads):
        # the wrong tokenizer on disk: a clear error, not a silent run with other models
        (tmp_path / "en" / "tokenize").mkdir(parents=True)
        (tmp_path / "en" / "tokenize" / "old_tok.pt").write_bytes(b"some other version")
        with pytest.raises(common.ModelVersionMismatchError, match="not model_version 1.16.0 of en"):
            stanza.Pipeline("english", dir=str(tmp_path), processors="tokenize", download_method=None, model_version="1.16.0")

        # the right tokenizer: the check passes, and the Pipeline goes on to load it
        # loading these fake models fails, but not because of the version
        (tmp_path / "en" / "tokenize" / "old_tok.pt").write_bytes(old_tok)
        with pytest.raises(Exception) as excinfo:
            stanza.Pipeline("english", dir=str(tmp_path), processors="tokenize", download_method=None, model_version="1.16.0")
        assert not isinstance(excinfo.value, (common.ModelVersionMismatchError, AssertionError))

        # without a model_version, download_method=None checks nothing
        (tmp_path / "en" / "tokenize" / "old_tok.pt").write_bytes(b"some other version")
        with pytest.raises(Exception) as excinfo:
            stanza.Pipeline("english", dir=str(tmp_path), processors="tokenize", download_method=None)
        assert not isinstance(excinfo.value, (common.ModelVersionMismatchError, AssertionError))

def test_download_models_from_different_versions(tmp_path):
    """
    An earlier version downloads each model as it was at that version, all from that version's tag

    The parser changes in 1.16.0.1, and the tagger in 1.16.0.2 and
    1.16.0.3.  The tag of 1.16.0.2 has every file as it was then,
    including the parser from 1.16.0.1.
    """
    files = {name: name.encode() for name in ("tagger-0", "tagger-2", "tagger-3", "parser-0", "parser-1")}
    md5 = {name: hashlib.md5(contents).hexdigest() for name, contents in files.items()}
    def version(tagger, parser):
        return {"pos": {"ewt": {"md5": md5[tagger]}}, "depparse": {"ewt": {"md5": md5[parser]}}}
    entries = {"1.16.0": version("tagger-0", "parser-0"), "1.16.0.1": version("tagger-0", "parser-1"),
               "1.16.0.2": version("tagger-2", "parser-1"), "1.16.0.3": version("tagger-3", "parser-1")}
    versions = list(entries)
    resources = {"en": dict(entries["1.16.0.3"], model_version="1.16.0.3",
                            revisions={v: common.revision_changes(entries[v], entries[next_v]) for v, next_v in zip(versions, versions[1:])}),
                 "url": "https://example.com/stanza-{lang}/v{resources_version}/{filename}"}

    hub = _FakeHub({"https://example.com/stanza-en/v1.16.0.2/pos/ewt.pt": files["tagger-2"],
                    "https://example.com/stanza-en/v1.16.0.2/depparse/ewt.pt": files["parser-1"]})
    selected = common.select_model_version(resources, "en", "1.16.0.2")
    with patch("stanza.resources.common.download_file", side_effect=hub):
        common.download_models([["pos", "ewt"], ["depparse", "ewt"]], selected, "en", model_dir=str(tmp_path), log_info=False)
    assert hub.requested == ["https://example.com/stanza-en/v1.16.0.2/pos/ewt.pt",
                             "https://example.com/stanza-en/v1.16.0.2/depparse/ewt.pt"]
    assert (tmp_path / "en" / "pos" / "ewt.pt").read_bytes() == files["tagger-2"]
    assert (tmp_path / "en" / "depparse" / "ewt.pt").read_bytes() == files["parser-1"]
