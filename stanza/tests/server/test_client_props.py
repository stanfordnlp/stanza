"""
Tests for how CoreNLPClient handles the properties argument when
building the server start command.  These do not start a server.
"""

from unittest.mock import MagicMock, patch

import pytest
import requests

from stanza.server.client import (
    AnnotationException,
    CoreNLPClient,
    StartServer,
    find_missing_annotator_requirements,
)

pytestmark = [pytest.mark.travis, pytest.mark.client]

@pytest.mark.parametrize("language, expected", [
    ("en", "english"),
    ("EN", "english"),
    ("Zh", "chinese"),
    ("english", "english"),
    ("French", "french"),
])
def test_language_properties_case_insensitive(language, expected):
    client = CoreNLPClient(start_server=StartServer.FORCE_START,
                           properties=language,
                           classpath="unused",
                           be_quiet=True)
    assert client.server_props_path == expected
    assert "-serverProperties" in client.start_cmd
    assert client.start_cmd[client.start_cmd.index("-serverProperties") + 1] == expected


def test_find_missing_annotator_requirements():
    assert find_missing_annotator_requirements(["coref"]) == {
        "coref": ["tokenize", "ssplit", "pos", "lemma", "ner", "depparse"]
    }
    assert find_missing_annotator_requirements("tokenize,ssplit,pos,lemma,ner,parse,coref") == {}
    assert find_missing_annotator_requirements("tokenize,ssplit,depparse") == {
        "depparse": ["pos"]
    }


def test_annotate_npe_mentions_missing_annotators():
    client = CoreNLPClient(start_server=StartServer.DONT_START, annotators=["coref"])
    response = MagicMock()
    response.text = "java.util.concurrent.ExecutionException: java.lang.NullPointerException"
    response.raise_for_status.side_effect = requests.exceptions.HTTPError("500 Server Error", response=response)

    with patch("stanza.server.client.requests.post", return_value=response):
        with pytest.raises(AnnotationException) as exc_info:
            client.annotate("Chris wrote a sentence.")

    msg = str(exc_info.value)
    assert "coref" in msg
    assert "tokenize" in msg
    assert "depparse" in msg
    assert "NullPointerException" in msg


def test_update_serialized_does_not_add_missing_annotator_hint():
    client = CoreNLPClient(start_server=StartServer.DONT_START)
    response = MagicMock()
    response.text = "java.lang.NullPointerException"
    response.raise_for_status.side_effect = requests.exceptions.HTTPError("500 Server Error", response=response)

    with patch("stanza.server.client.requests.post", return_value=response):
        with pytest.raises(AnnotationException) as exc_info:
            client._request(b"", {"inputFormat": "serialized", "annotators": "coref"})

    assert str(exc_info.value) == "java.lang.NullPointerException"
