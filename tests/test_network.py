import pytest

from app.network import NetworkDenied, WebGateway, checked_url, host_name
from app.storage import Store


def gateway(tmp_path, pages=None, addresses=None):
    calls = []
    pages = pages or {}

    def transport(url, address, timeout, max_bytes):
        calls.append((url, address))
        if url.endswith("/robots.txt"):
            return pages.get(
                url,
                {
                    "status": 200,
                    "headers": {"content-type": "text/plain"},
                    "body": b"User-agent: *\nAllow: /",
                },
            )
        return pages.get(
            url,
            {
                "status": 200,
                "headers": {"content-type": "text/html; charset=utf-8"},
                "body": b"<html><title>Source title</title><script>not content</script><p>Real readable material.</p><a href='/next'>Next source</a></html>",
            },
        )

    result = WebGateway(
        Store(tmp_path), resolver=lambda host: addresses or ["93.184.216.34"], transport=transport
    )
    return result, calls


def test_network_disabled_never_resolves_or_connects(tmp_path):
    gate, calls = gateway(tmp_path)
    with pytest.raises(NetworkDenied, match="выключено"):
        gate.fetch("https://example.org/page", user_requested=True)
    assert not calls


def test_robots_crawl_delay_persists_across_gateway_restart(tmp_path):
    gate, calls = gateway(
        tmp_path,
        pages={
            "https://example.org/robots.txt": {
                "status": 200,
                "headers": {},
                "body": b"User-agent: *\nAllow: /\nCrawl-delay: 60",
            }
        },
    )
    gate.set_policy(True, ["example.org"])
    gate.fetch("https://example.org/", user_requested=True)
    restarted = WebGateway(Store(tmp_path), resolver=gate.resolver, transport=gate.transport)
    before = len(calls)
    with pytest.raises(NetworkDenied, match="отложить"):
        restarted.fetch("https://example.org/next", user_requested=True)
    assert len(calls) == before


def test_shared_fetch_deadline_rejects_late_response_before_content_is_accepted(
    tmp_path, monkeypatch
):
    gate, _ = gateway(tmp_path)
    gate.set_policy(True, ["example.org"])
    current = [10.0]
    monkeypatch.setattr("app.network.time.monotonic", lambda: current[0])
    transport = gate.transport

    def delayed(*args):
        current[0] += 11
        return transport(*args)

    gate.transport = delayed
    with pytest.raises(NetworkDenied, match="общий срок"):
        gate.fetch("https://example.org/", user_requested=True)
    assert gate.store.sources("fake") == []


def test_dns_timeout_does_not_wait_for_os_resolution(monkeypatch):
    import threading

    from app.network import bounded_dns

    release = threading.Event()
    finished = threading.Event()

    def unresolved(host):
        try:
            release.wait(2)
            return ["93.184.216.34"]
        finally:
            finished.set()

    monkeypatch.setattr("app.network.public_addresses", unresolved)
    try:
        with pytest.raises(NetworkDenied, match="DNS"):
            bounded_dns("example.org", 0.01)
        assert not finished.is_set()
    finally:
        release.set()
        assert finished.wait(1)


def test_robots_redirect_denied_before_target_is_requested(tmp_path):
    gate, calls = gateway(
        tmp_path,
        pages={
            "https://example.org/robots.txt": {
                "status": 200,
                "headers": {},
                "body": b"User-agent: *\nDisallow: /private",
            },
            "https://example.org/start": {
                "status": 302,
                "headers": {"location": "/private"},
                "body": b"",
            },
        },
    )
    gate.set_policy(True, ["example.org"])
    with pytest.raises(NetworkDenied, match="robots"):
        gate.fetch("https://example.org/start", user_requested=True)
    assert [url for url, _ in calls] == [
        "https://example.org/robots.txt",
        "https://example.org/start",
    ]


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/",
        "https://127.0.0.1/",
        "https://[::1]/",
        "https://169.254.169.254/",
        "https://localhost/",
        "https://user:password@example.org/",
        "https://example.org:444/",
        "https://example.org/?api_key=private",
        "https://example.org/?action=delete",
        "file:///etc/passwd",
        "https://other.example/",
        "https://example.org/\nsecret",
    ],
)
def test_unsafe_urls_rejected_before_network(url):
    with pytest.raises(NetworkDenied):
        checked_url(url, ["example.org"])


@pytest.mark.parametrize(
    "addresses",
    [["127.0.0.1"], ["10.0.0.1"], ["169.254.169.254"], ["::1"], ["93.184.216.34", "192.168.1.1"]],
)
def test_private_or_rebinding_dns_never_reaches_transport(tmp_path, addresses):
    gate, calls = gateway(tmp_path, addresses=addresses)
    gate.set_policy(True, ["example.org"])
    with pytest.raises(NetworkDenied, match="запрещена"):
        gate.fetch("https://example.org/page", user_requested=True)
    assert not calls


def test_source_text_is_extracted_links_filtered_and_dns_pinned(tmp_path):
    gate, calls = gateway(tmp_path)
    gate.set_policy(True, ["example.org"])
    source = gate.fetch("https://example.org/page", user_requested=True)
    assert source["title"] == "Source title"
    assert "Real readable material." in source["text"]
    assert "not content" not in source["text"]
    assert source["links"] == [{"url": "https://example.org/next", "title": "Next source"}]
    assert all(address == "93.184.216.34" for _, address in calls)
    assert source["trust"].startswith("untrusted")
    gate.fetch("https://example.org/other", user_requested=True)
    assert sum(url.endswith("/robots.txt") for url, _ in calls) == 1


def test_robots_and_redirects_cannot_bypass_policy(tmp_path):
    gate, calls = gateway(
        tmp_path,
        {
            "https://example.org/robots.txt": {
                "status": 200,
                "headers": {},
                "body": b"User-agent: *\nDisallow: /",
            }
        },
    )
    gate.set_policy(True, ["example.org"])
    with pytest.raises(NetworkDenied, match="robots"):
        gate.fetch("https://example.org/page", user_requested=True)
    assert len(calls) == 1
    gate2, calls2 = gateway(
        tmp_path / "second",
        {
            "https://example.org/page": {
                "status": 302,
                "headers": {"location": "https://other.example/page"},
                "body": b"",
            }
        },
    )
    gate2.set_policy(True, ["example.org", "other.example"])
    with pytest.raises(NetworkDenied, match="между сайтами"):
        gate2.fetch("https://example.org/page", user_requested=True)
    assert len(calls2) == 2


def test_daily_attempt_quota_persists_after_restart(tmp_path):
    gate, _ = gateway(tmp_path)
    gate.set_policy(True, ["example.org"])
    with gate.store.transaction() as db:
        config = gate.store.get(db, "network_policy")
        config["daily_limit"] = 1
        gate.store.set(db, "network_policy", config)
    gate.fetch("https://example.org/page", user_requested=True)
    restarted, calls = gateway(tmp_path)
    with pytest.raises(NetworkDenied, match="квота"):
        restarted.fetch("https://example.org/second", user_requested=True)
    assert not calls


def test_html_is_data_not_execution_and_unicode_is_bounded(tmp_path):
    text = ("<p>" + "😀" * 55000 + "</p>").encode()
    gate, _ = gateway(
        tmp_path,
        {
            "https://example.org/page": {
                "status": 200,
                "headers": {"content-type": "text/html"},
                "body": text,
            }
        },
    )
    gate.set_policy(True, ["example.org"])
    source = gate.fetch("https://example.org/page", user_requested=True)
    assert len(source["text"].encode()) <= 95000


def test_host_list_has_no_wildcards_or_internal_names():
    for host in [
        "*.example.org",
        "localhost",
        "x.local",
        "x.internal",
        "127.0.0.1",
        "example.org:443",
    ]:
        with pytest.raises(NetworkDenied):
            host_name(host)


def test_autonomy_can_follow_public_links_but_cannot_encode_private_chat_in_new_urls(tmp_path):
    gate, calls = gateway(tmp_path)
    gate.set_policy(True, ["example.org"])
    with pytest.raises(NetworkDenied, match="Новый URL"):
        gate.fetch("https://example.org/search?q=private-conversation")
    assert not calls
    gate.fetch("https://example.org/")
    gate.fetch("https://example.org/next")
    before = len(calls)
    with pytest.raises(NetworkDenied, match="Новый URL"):
        gate.fetch("https://example.org/next?text=private-conversation")
    assert len(calls) == before


def test_title_from_path_fallback():
    from app.network import _title_from_path

    url = "https://ru.wikipedia.org/wiki/%D0%A4%D1%83%D0%B3%D0%B0?action=render"
    assert _title_from_path(url, "ru.wikipedia.org") == "Фуга — ru.wikipedia.org"
    assert _title_from_path("https://example.org/", "example.org") == "example.org"
