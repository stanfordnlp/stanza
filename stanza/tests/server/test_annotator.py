"""
Test the Annotator server which CoreNLP calls for custom annotators

The Annotator runs in a child process, so it is started with each
start method multiprocessing offers on this platform.  The default is
fork on Linux before python 3.14, forkserver from 3.14, and spawn on
macOS and Windows.

No CoreNLP is needed: the tests send the same requests CoreNLP would.
"""

import http.client
import io
import multiprocessing
import socket
import time

import pytest

from stanza.protobuf import Document, parseFromDelimitedString, writeToDelimitedString
from stanza.server import Annotator

pytestmark = [pytest.mark.travis]

START_METHODS = [method for method in ("fork", "forkserver", "spawn") if method in multiprocessing.get_all_start_methods()]

class UpperAnnotator(Annotator):
    """
    Uppercases the text of a document

    This is at the top level of the module so spawn and forkserver can import it in the child
    """
    name = "upper"
    requires = []
    provides = []

    def annotate(self, ann):
        ann.text = ann.text.upper()

class LowerAnnotator(Annotator):
    """
    Lowercases the text of a document
    """
    name = "lower"
    requires = []
    provides = []

    def annotate(self, ann):
        ann.text = ann.text.lower()

def free_port():
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]

def request(port, method, path, body=None):
    conn = http.client.HTTPConnection("localhost", port, timeout=10)
    try:
        conn.request(method, path, body=body)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()

def wait_for_ping(port, timeout=60):
    """
    Wait for the annotator to answer a ping, as starting with spawn can take a while
    """
    deadline = time.time() + timeout
    while True:
        try:
            status, body = request(port, "GET", "/ping/")
            if status == 200 and body == b"pong":
                return
        except OSError:
            pass
        if time.time() > deadline:
            raise TimeoutError("Annotator on port %d did not answer a ping within %d seconds" % (port, timeout))
        time.sleep(0.2)

def annotate(port, text):
    with io.BytesIO() as stream:
        writeToDelimitedString(Document(text=text), stream)
        body = stream.getvalue()
    status, response = request(port, "POST", "/annotate/", body)
    assert status == 200
    doc = Document()
    parseFromDelimitedString(doc, response)
    return doc.text

@pytest.fixture(params=START_METHODS)
def start_method(request):
    """
    Use each available start method as the default, putting the original default back afterwards
    """
    original = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(request.param, force=True)
    yield request.param
    multiprocessing.set_start_method(original, force=True)

def test_annotate(start_method):
    """
    The annotator answers a ping and annotates a document
    """
    port = free_port()
    annotator = UpperAnnotator(port=port)
    annotator.start()
    try:
        wait_for_ping(port)
        assert annotate(port, "hello world") == "HELLO WORLD"
    finally:
        annotator.terminate()
        annotator.join()

def test_two_annotators(start_method):
    """
    Two annotators created before either starts each answer with their own annotate
    """
    upper_port = free_port()
    lower_port = free_port()
    upper = UpperAnnotator(port=upper_port)
    lower = LowerAnnotator(port=lower_port)
    upper.start()
    lower.start()
    try:
        wait_for_ping(upper_port)
        wait_for_ping(lower_port)
        assert annotate(upper_port, "Hello World") == "HELLO WORLD"
        assert annotate(lower_port, "Hello World") == "hello world"
    finally:
        for annotator in (upper, lower):
            annotator.terminate()
            annotator.join()
