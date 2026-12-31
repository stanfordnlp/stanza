"""
Tests for how the client decides whether the CoreNLP port is in use.  These do not need CoreNLP.
"""

import contextlib
import shlex
import socket
import sys

import pytest

from stanza.server.client import PermanentlyFailedException, RobustService

pytestmark = [pytest.mark.travis, pytest.mark.client]

def listen(address, family=socket.AF_INET, port=0):
    """
    Listen in the same manner as the Java server, which sets SO_REUSEADDR everywhere except Windows
    """
    sock = socket.socket(family, socket.SOCK_STREAM)
    if sys.platform != 'win32':
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    sock.bind((address, port))
    sock.listen(1)
    return sock

def build_service(port, ignore_binding_error):
    # any command which exits by itself will do in place of the server
    return RobustService(start_cmd=f"{shlex.quote(sys.executable)} -c pass", stop_cmd=None, endpoint=f"http://localhost:{port}",
                         host="localhost", port=port, ignore_binding_error=ignore_binding_error)

@pytest.fixture
def recently_used_port():
    """
    A port where nothing is listening, but with a connection in TIME_WAIT from a server which just stopped
    """
    with contextlib.closing(listen("")) as server:
        port = server.getsockname()[1]
        with contextlib.closing(socket.create_connection(("127.0.0.1", port))) as connection:
            accepted, _ = server.accept()
            # the side which closes first is the side which goes to TIME_WAIT
            accepted.close()
            assert connection.recv(1) == b""
    return port

@pytest.mark.parametrize("ignore_binding_error", [False, True])
def test_start_after_recent_stop(recently_used_port, ignore_binding_error):
    with build_service(recently_used_port, ignore_binding_error) as service:
        assert service.server is not None

@pytest.mark.parametrize("address, family", [
    ("127.0.0.1", socket.AF_INET),
    ("", socket.AF_INET),
    # this is what the CoreNLP server itself does
    pytest.param("::", socket.AF_INET6, marks=pytest.mark.skipif(not socket.has_dualstack_ipv6(), reason="needs IPv6")),
])
def test_port_in_use(address, family):
    with contextlib.closing(listen(address, family)) as server:
        port = server.getsockname()[1]
        with pytest.raises(PermanentlyFailedException, match=str(port)):
            build_service(port, ignore_binding_error=False).start()

        # with StartServer.TRY_START, the client should use the existing server
        service = build_service(port, ignore_binding_error=True)
        service.start()
        assert service.server is None
