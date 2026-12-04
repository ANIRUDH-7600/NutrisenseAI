from ipaddress import ip_network

from starlette.requests import Request

import src.api.rate_limiter as rate_limiter


def make_request(peer_ip, forwarded_for=None):
    headers = []
    if forwarded_for is not None:
        headers.append((b"x-forwarded-for", forwarded_for.encode("ascii")))
    return Request({
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": headers,
        "client": (peer_ip, 12345),
        "server": ("testserver", 80),
    })


def test_untrusted_client_cannot_spoof_forwarded_ip(monkeypatch):
    monkeypatch.setattr(rate_limiter, "TRUSTED_PROXY_NETWORKS", ())
    request = make_request("198.51.100.10", "203.0.113.99")

    assert rate_limiter.get_client_ip(request) == "198.51.100.10"


def test_forwarded_ip_is_used_from_explicitly_trusted_proxy(monkeypatch):
    monkeypatch.setattr(rate_limiter, "TRUSTED_PROXY_NETWORKS", (ip_network("10.0.0.0/8"),))
    request = make_request("10.0.0.10", "198.51.100.10")

    assert rate_limiter.get_client_ip(request) == "198.51.100.10"


def test_trusted_proxy_chain_resolves_nearest_untrusted_client(monkeypatch):
    monkeypatch.setattr(rate_limiter, "TRUSTED_PROXY_NETWORKS", (ip_network("10.0.0.0/8"),))
    request = make_request("10.0.0.10", "198.51.100.10, 10.0.0.9")

    assert rate_limiter.get_client_ip(request) == "198.51.100.10"


def test_untrusted_peer_ignores_forwarded_chain_even_when_proxy_is_configured(monkeypatch):
    monkeypatch.setattr(rate_limiter, "TRUSTED_PROXY_NETWORKS", (ip_network("10.0.0.0/8"),))
    request = make_request("198.51.100.10", "203.0.113.99, 10.0.0.9")

    assert rate_limiter.get_client_ip(request) == "198.51.100.10"
