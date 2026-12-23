"""get_real_client_ip: proxy headers are trusted only from proxies, and only
when they hold an IP address."""
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from app import rate_limit


@pytest.fixture(autouse=True)
def trusted_localhost(monkeypatch):
    settings = SimpleNamespace(trusted_proxies_set={"127.0.0.1"})
    monkeypatch.setattr(rate_limit, "get_settings", lambda: settings)


def request_from(host, **headers):
    return Request({
        "type": "http",
        "headers": [(k.replace("_", "-").lower().encode(), v.encode()) for k, v in headers.items()],
        "client": (host, 50000),
    })


@pytest.mark.parametrize("headers, expected", [
    ({"CF_Connecting_IP": "203.0.113.7"}, "203.0.113.7"),
    ({"X_Forwarded_For": "198.51.100.2, 127.0.0.1"}, "198.51.100.2"),
    ({"X_Forwarded_For": " 2001:DB8::1 "}, "2001:db8::1"),        # canonical form
    # Not addresses: fall through to the next header, then to the proxy itself
    ({"CF_Connecting_IP": "x" * 60, "X_Forwarded_For": "198.51.100.2"}, "198.51.100.2"),
    ({"X_Forwarded_For": "x" * 60 + ", 198.51.100.2"}, "127.0.0.1"),
    ({"X_Forwarded_For": "fe80::1%eth0"}, "127.0.0.1"),
    ({"X_Forwarded_For": ""}, "127.0.0.1"),
])
def test_headers_from_trusted_proxy(headers, expected):
    assert rate_limit.get_real_client_ip(request_from("127.0.0.1", **headers)) == expected


def test_headers_from_anyone_else_ignored():
    request = request_from("192.0.2.9", CF_Connecting_IP="203.0.113.7", X_Forwarded_For="198.51.100.2")
    assert rate_limit.get_real_client_ip(request) == "192.0.2.9"
