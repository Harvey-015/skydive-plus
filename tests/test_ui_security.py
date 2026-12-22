"""The UI has no login, so requests that another web site could send must be refused."""
from __future__ import annotations

import http.client
import select
import socket
import threading
from http.server import ThreadingHTTPServer

import pytest

from skydive_plus.ui.server import make_handler


class FakeApp:
    def __init__(self):
        self.commands = []

    def state(self):
        return {"running": False}

    def command(self, cmd, body):
        self.commands.append((cmd, body))
        return 200, {"ok": True}


@pytest.fixture
def server():
    app = FakeApp()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield app, httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def request(port, method="POST", path="/api/configure", **headers):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
    h.update({k.replace("_", "-"): v for k, v in headers.items()})
    conn.request(method, path, body=b"{}" if method == "POST" else None, headers=h)
    status = conn.getresponse().status
    conn.close()
    return status


@pytest.mark.parametrize("headers", [
    {"Origin": "https://attacker.example"},
    {"Origin": "null"},                                                    # sandboxed iframe
    {"Origin": "http://127.0.0.1:1"},                                      # another local server
    {"Content_Type": "text/plain"},                                        # sent without preflight
    {"Host": "attacker.example", "Origin": "http://attacker.example"},     # DNS rebinding
])
def test_other_sites_cannot_send_commands(server, headers):
    app, port = server
    assert request(port, **headers) == 403
    assert app.commands == []


def test_rebound_domain_cannot_read_state(server):
    _, port = server
    assert request(port, "GET", "/api/state", Host=f"attacker.example:{port}") == 403


@pytest.mark.parametrize("name", ["127.0.0.1", "localhost", "192.168.1.20", "[::1]", socket.gethostname()])
def test_the_page_itself_works(server, name):
    app, port = server
    host = f"{name}:{port}"
    assert request(port, "GET", "/api/state", Host=host) == 200
    assert request(port, Host=host, Origin=f"http://{host}") == 200
    assert app.commands == [("configure", {})]


def test_script_without_origin_works(server):
    app, port = server
    assert request(port) == 200
    assert app.commands == [("configure", {})]


@pytest.mark.parametrize("path, origin, status", [("/api/configure", "http://attacker.example", b"403"),
                                                  ("/nowhere", None, b"404")])
def test_refusal_reads_the_body_before_it_closes(server, path, origin, status):
    """Clients send the body after the headers. If the connection is already closed when it
    comes, it is reset, and Windows then often drops the reply before the client reads it."""
    app, port = server
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                  f"Origin: {origin or f'http://127.0.0.1:{port}'}\r\n"
                  "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n".encode())
        assert select.select([s], [], [], 0.3)[0] == [], "answered and closed without the body"
        s.sendall(b"{}")
        assert s.recv(4096).split()[1] == status
    assert app.commands == []


def test_refusal_does_not_wait_for_a_body_that_never_comes(server):
    app, port = server
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(b"POST /api/configure HTTP/1.1\r\nHost: attacker.example\r\nContent-Length: 50\r\n\r\n")
        assert s.recv(4096).split()[1] == b"403"
    assert app.commands == []
