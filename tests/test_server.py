"""The OpenAI-compatible server: response shapes, streaming, errors, and concurrent requests.

Uses FastAPI's TestClient, which runs the app in-process (lifespan included, so the engine thread really runs).
Greedy (temperature 0) responses are checked against the same prompt run alone through a fresh engine.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from helpers import solo

from minivllm.server import create_app

MODEL = "test-model"
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village,",
    "Q: What is 17 * 23?\nA:",
    "Hello",
    "x",
]
NEW = 24


@pytest.fixture
def client(make_engine):
    engine = make_engine()
    with TestClient(create_app(engine, MODEL)) as c:   # `with` runs startup/shutdown: starts and stops the engine
        c.engine = engine
        yield c


def expected_text(make_engine, tokenizer, prompt):
    ids = solo(make_engine, tokenizer(prompt).input_ids, NEW)
    return tokenizer.decode(ids, skip_special_tokens=True), ids


def body(prompt, **extra):
    return {"model": MODEL, "prompt": prompt, "max_tokens": NEW, "temperature": 0.0, **extra}


def read_stream(client, payload):
    """POST with stream=true and return the decoded data payloads ('[DONE]' kept as a string)."""
    events = []
    with client.stream("POST", "/v1/completions", json=payload) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if not line:
                continue
            assert line.startswith("data: ")
            data = line[len("data: "):]
            events.append(data if data == "[DONE]" else json.loads(data))
    return events


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok"}
    models = client.get("/v1/models").json()
    assert models["object"] == "list"
    assert [m["id"] for m in models["data"]] == [MODEL]


def test_completion_matches_engine(client, make_engine, tokenizer):
    prompt = PROMPTS[0]
    r = client.post("/v1/completions", json=body(prompt))
    assert r.status_code == 200
    out = r.json()

    text, ids = expected_text(make_engine, tokenizer, prompt)
    assert out["object"] == "text_completion" and out["model"] == MODEL and out["id"].startswith("cmpl-")
    assert out["choices"][0]["text"] == text
    assert out["choices"][0]["finish_reason"] == ("stop" if ids[-1] == client.engine.eos_id else "length")
    assert out["usage"] == {
        "prompt_tokens": len(tokenizer(prompt).input_ids),
        "completion_tokens": len(ids),
        "total_tokens": len(tokenizer(prompt).input_ids) + len(ids),
    }


def test_streaming_matches_non_streaming(client):
    for prompt in PROMPTS[:3]:
        full = client.post("/v1/completions", json=body(prompt)).json()
        events = read_stream(client, body(prompt, stream=True, stream_options={"include_usage": True}))

        assert events[-1] == "[DONE]"
        usage_chunk, chunks = events[-2], events[:-2]
        assert usage_chunk["choices"] == [] and usage_chunk["usage"] == full["usage"]

        assert "".join(c["choices"][0]["text"] for c in chunks) == full["choices"][0]["text"]
        assert all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1])
        assert chunks[-1]["choices"][0]["finish_reason"] == full["choices"][0]["finish_reason"]
        assert len({c["id"] for c in chunks}) == 1, "every chunk of one response shares an id"


def test_stream_without_usage_has_no_usage_chunk(client):
    events = read_stream(client, body("Hello", stream=True))
    assert events[-1] == "[DONE]"
    assert all(e["choices"] for e in events[:-1])


def test_concurrent_requests_match_solo(client, make_engine, tokenizer):
    """Requests sent at the same time are batched by the engine; each must still get its own correct answer."""
    with ThreadPoolExecutor(max_workers=len(PROMPTS)) as pool:
        responses = list(pool.map(lambda p: client.post("/v1/completions", json=body(p)), PROMPTS))
    for prompt, r in zip(PROMPTS, responses):
        assert r.status_code == 200
        assert r.json()["choices"][0]["text"] == expected_text(make_engine, tokenizer, prompt)[0], prompt[:24]


def test_errors_use_openai_shape(client):
    def check(r, status):
        assert r.status_code == status
        err = r.json()["error"]
        assert err["message"] and err["type"]

    # too long for the KV pool -> 400
    check(client.post("/v1/completions", json=body("Hello", max_tokens=10_000_000)), 400)
    # unsupported feature -> 400
    check(client.post("/v1/completions", json=body("Hello", n=2)), 400)
    check(client.post("/v1/completions", json=body("Hello", stop=["\n"])), 400)
    # schema violations -> 400 (FastAPI's 422 converted)
    check(client.post("/v1/completions", json={"model": MODEL}), 400)
    check(client.post("/v1/completions", json=body("Hello", temperature=-1)), 400)

    # the server still works after rejecting bad requests
    assert client.post("/v1/completions", json=body("Hello")).status_code == 200


def test_unknown_fields_are_ignored(client):
    r = client.post("/v1/completions", json=body("Hello", ignore_eos=False, user="abc"))
    assert r.status_code == 200


def test_engine_crash_returns_500_then_503(make_engine):
    engine = make_engine()

    def boom():
        raise RuntimeError("boom")

    engine.step = boom
    with TestClient(create_app(engine, MODEL)) as c:
        r = c.post("/v1/completions", json=body("Hello"))
        assert r.status_code in (500, 503)
        assert "error" in r.json()

        engine.thread.join(timeout=30)
        assert c.get("/health").status_code == 503
        assert c.post("/v1/completions", json=body("Hello")).status_code == 503