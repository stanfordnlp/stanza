"""
Tests for the demo server.  The pipeline is a stub, so no models are needed.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("flask")

from stanza.pipeline.demo import demo_server

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

MARKUP = "http://a.co/<svg/onload=alert(1)>"

def fake_pipeline(text):
    """
    Return a document with one sentence, with the entire text as its only word
    """
    word = SimpleNamespace(id=1, text=text, lemma=text, xpos="ADD", upos="X", feats=None,
                           head=0, deprel="root", parent=SimpleNamespace(ner="O"))
    return SimpleNamespace(sentences=[SimpleNamespace(words=[word])])

def test_annotate_is_json(monkeypatch):
    """
    Text from the request is in the response, so the response must not be served as HTML
    """
    monkeypatch.setitem(demo_server.pipelineCache, "en", fake_pipeline)
    client = demo_server.create_app().test_client()
    response = client.post("/?pipelineLanguage=en", data={MARKUP: ""})
    assert response.status_code == 200
    assert response.mimetype == "application/json"
    assert response.get_json()["sentences"][0]["tokens"][0]["word"] == MARKUP
