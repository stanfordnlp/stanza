import lzma
import os
import tempfile

import pytest

import stanza
import stanza.models.common.utils as utils

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def test_sort_with_indices():
    data = [[1, 2, 3], [4, 5], [6]]
    ordered, orig_idx = utils.sort_with_indices(data, key=len)
    assert ordered == ([6], [4, 5], [1, 2, 3])
    assert orig_idx == (2, 1, 0)

    unsorted = utils.unsort(ordered, orig_idx)
    assert data == unsorted

def test_empty_sort_with_indices():
    ordered, orig_idx = utils.sort_with_indices([])
    assert len(ordered) == 0
    assert len(orig_idx) == 0

    unsorted = utils.unsort(ordered, orig_idx)
    assert [] == unsorted


def test_split_into_batches():
    data = []
    for i in range(5):
        data.append(["Unban", "mox", "opal", str(i)])

    data.append(["Do", "n't", "ban", "Urza", "'s", "Saga", "that", "card", "is", "great"])
    data.append(["Ban", "Ragavan"])

    # small batches will put one element in each interval
    batches = utils.split_into_batches(data, 5)
    assert batches == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]

    # this one has a batch interrupted in the middle by a large element
    batches = utils.split_into_batches(data, 8)
    assert batches == [(0, 2), (2, 4), (4, 5), (5, 6), (6, 7)]

    # this one has the large element at the start of its own batch
    batches = utils.split_into_batches(data[1:], 8)
    assert batches == [(0, 2), (2, 4), (4, 5), (5, 6)]

    # overloading the test!  assert that the key & reverse is working
    ordered, orig_idx = utils.sort_with_indices(data, key=len, reverse=True)
    assert [len(x) for x in ordered] == [10, 4, 4, 4, 4, 4, 2]

    # this has the large element at the start
    batches = utils.split_into_batches(ordered, 8)
    assert batches == [(0, 1), (1, 3), (3, 5), (5, 7)]

    # double check that unsort is working as expected
    assert data == utils.unsort(ordered, orig_idx)


def test_find_missing_tags():
    assert utils.find_missing_tags(["O", "PER", "LOC"], ["O", "PER", "LOC"]) == []
    assert utils.find_missing_tags(["O", "PER", "LOC"], ["O", "PER", "LOC", "ORG"]) == ['ORG']
    assert utils.find_missing_tags([["O", "PER"], ["O", "LOC"]], [["O", "PER"], ["LOC", "ORG"]]) == ['ORG']


def test_open_read_text():
    """
    test that we can read either .xz or regular txt
    """
    TEXT = "this is a test"
    with tempfile.TemporaryDirectory() as tempdir:
        # test text file
        filename = os.path.join(tempdir, "foo.txt")
        with open(filename, "w") as fout:
            fout.write(TEXT)
        with utils.open_read_text(filename) as fin:
            in_text = fin.read()
            assert TEXT == in_text

        assert fin.closed

        # the context should close the file when we throw an exception!
        try:
            with utils.open_read_text(filename) as finex:
                assert not finex.closed
                raise ValueError("unban mox opal!")
        except ValueError:
            pass
        assert finex.closed

        # test xz file
        filename = os.path.join(tempdir, "foo.txt.xz")
        with lzma.open(filename, "wt") as fout:
            fout.write(TEXT)
        with utils.open_read_text(filename) as finxz:
            in_text = finxz.read()
            assert TEXT == in_text

        assert finxz.closed

        # the context should close the file when we throw an exception!
        try:
            with utils.open_read_text(filename) as finexxz:
                assert not finexxz.closed
                raise ValueError("unban mox opal!")
        except ValueError:
            pass
        assert finexxz.closed


def test_checkpoint_name():
    """
    Test some expected results for the checkpoint names
    """
    # use os.path.split so that the test is agnostic of file separator on Linux or Windows
    checkpoint = utils.checkpoint_name("saved_models", "kk_oscar_forward_charlm.pt", None)
    assert os.path.split(checkpoint) == ("saved_models", "kk_oscar_forward_charlm_checkpoint.pt")

    checkpoint = utils.checkpoint_name("saved_models", "kk_oscar_forward_charlm", None)
    assert os.path.split(checkpoint) == ("saved_models", "kk_oscar_forward_charlm_checkpoint")

    checkpoint = utils.checkpoint_name("saved_models", "kk_oscar_forward_charlm", "othername.pt")
    assert os.path.split(checkpoint) == ("saved_models", "othername.pt")

def test_punct_simplification():
    """
    Test a punctuation simplification that should make it so unexpected
    question/exclamation marks types are processed into ? and !
    """
    test = [[["!!!!"],
             ["‼‼‼‼"],
             ["????"],
             ["?!?!"],
             ["?？︖"],
             ["?foo"],
             ["bar!"]]]
    test = utils.simplify_punct(test)
    expected = [[['!'], ['!'], ['?'], ['?'], ['?'], ['?foo'], ['bar!']]]
    assert test == expected


def test_output_stream(tmp_path, capsys):
    """
    output_stream writes to the given file, or to stdout if no file is given
    """
    filename = tmp_path / "out.txt"
    with utils.output_stream(str(filename)) as fout:
        fout.write("to a file\n")
    assert filename.read_text() == "to a file\n"

    with utils.output_stream(None) as fout:
        fout.write("to stdout\n")
    assert capsys.readouterr().out == "to stdout\n"

def test_save_torch_file(tmp_path):
    """
    save_torch_file writes a file which torch.load can read, and leaves no .tmp file
    """
    import torch
    filename = tmp_path / "saved.pt"
    utils.save_torch_file({'x': torch.arange(3)}, filename)
    assert torch.equal(torch.load(filename, weights_only=True)['x'], torch.arange(3))
    assert not os.path.exists(str(filename) + ".tmp")

class UnlistedObject:
    """
    A class which torch.load(weights_only=True) has no reason to allow
    """

def test_torch_version_at_least(monkeypatch):
    import torch
    monkeypatch.setattr(torch, "__version__", "2.16.0+cu132")
    assert utils.torch_version_at_least(2, 16)
    assert utils.torch_version_at_least(2, 15)
    assert not utils.torch_version_at_least(2, 17)
    monkeypatch.setattr(torch, "__version__", "2.9.1")
    assert not utils.torch_version_at_least(2, 16)
    monkeypatch.setattr(torch, "__version__", "3.0.0")
    assert utils.torch_version_at_least(2, 16)
    monkeypatch.setattr(torch, "__version__", "unknown")
    assert not utils.torch_version_at_least(2, 16)

def test_load_torch_file(tmp_path):
    """
    load_torch_file reads what save_torch_file writes
    """
    import torch
    filename = tmp_path / "saved.pt"
    utils.save_torch_file({'x': torch.arange(3)}, filename)
    assert torch.equal(utils.load_torch_file(filename)['x'], torch.arange(3))

def test_load_torch_file_legacy_format(tmp_path):
    """
    A file in the legacy serialization format is explained as such where torch refuses it
    """
    import torch
    filename = tmp_path / "legacy.pt"
    torch.save({'x': torch.arange(3)}, filename, _use_new_zipfile_serialization=False)
    if utils.torch_version_at_least(2, 16):
        with pytest.raises(utils.LegacyTorchFormatError, match="legacy serialization format"):
            utils.load_torch_file(filename)
    else:
        assert torch.equal(utils.load_torch_file(filename)['x'], torch.arange(3))

def test_load_torch_file_unlisted_object(tmp_path):
    """
    A zip file with an object weights_only refuses gets the explanation about older Stanza models
    """
    import torch
    filename = tmp_path / "unlisted.pt"
    torch.save({'x': UnlistedObject()}, filename)
    with pytest.raises(utils.pickle.UnpicklingError, match="1.12.1") as exc_info:
        utils.load_torch_file(filename)
    assert not isinstance(exc_info.value, utils.LegacyTorchFormatError)

def test_load_torch_file_unlisted_object_older_torch(tmp_path, monkeypatch):
    """
    With torch before 2.16, a legacy file which fails to load is not blamed on its format
    """
    import torch
    filename = tmp_path / "legacy_unlisted.pt"
    torch.save({'x': UnlistedObject()}, filename, _use_new_zipfile_serialization=False)
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    with pytest.raises(utils.pickle.UnpicklingError, match="1.12.1") as exc_info:
        utils.load_torch_file(filename)
    assert not isinstance(exc_info.value, utils.LegacyTorchFormatError)

def test_clean_model_file_name():
    # runs of _ become one _
    assert utils.clean_model_file_name("en_ewt_charlm__parser.pt") == "en_ewt_charlm_parser.pt"
    assert utils.clean_model_file_name("en_ewt___parser.pt") == "en_ewt_parser.pt"
    # an empty field before the extension
    assert utils.clean_model_file_name("en_ewt_charlm_.pt") == "en_ewt_charlm.pt"
    assert utils.clean_model_file_name("en_ewt_charlm__.pt") == "en_ewt_charlm.pt"
    # an empty field after a .
    assert utils.clean_model_file_name("en_ewt._parser.pt") == "en_ewt.parser.pt"
    assert utils.clean_model_file_name("en_ewt..pt") == "en_ewt.pt"
    assert utils.clean_model_file_name("en_ewt_._.pt") == "en_ewt.pt"
    # names with nothing to clean are unchanged, including numbers in the name
    assert utils.clean_model_file_name("id_icon_wpd0.2_constituency.pt") == "id_icon_wpd0.2_constituency.pt"
    assert utils.clean_model_file_name("model.tar.gz") == "model.tar.gz"
    # directories keep their ..
    assert utils.clean_model_file_name(os.path.join("..", "saved_models", "en_ewt_.pt")) == os.path.join("..", "saved_models", "en_ewt.pt")
    assert utils.clean_model_file_name(os.path.join("saved_models", "en_ewt__parser.pt")) == os.path.join("saved_models", "en_ewt_parser.pt")

def test_standard_model_file_name_extension():
    """
    An empty field right before the extension does not leave a _ behind
    """
    args = {'save_name': "{shorthand}_{embedding}_{finetune}.pt",
            'save_dir': "saved_models",
            'shorthand': "en_ewt",
            'batch_size': 10,
            'wordvec_pretrain_file': None,
            'charlm': False}
    model_file = utils.standard_model_file_name(args, "tagger")
    assert model_file == os.path.join("saved_models", "en_ewt_nopretrain.pt")
