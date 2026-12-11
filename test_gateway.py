"""Offline tests for routing and fallback — litellm.completion is mocked, no model runs."""

import pytest

import gateway_app as gw


def fake_response(text="positive"):
    return {
        "choices": [{"message": {"content": f" {text} "}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }


@pytest.fixture
def calls(monkeypatch):
    """Record which models were called; models listed in `failing` raise."""
    log = {"models": [], "failing": set()}

    def fake_completion(model, messages, timeout, temperature):
        log["models"].append(model)
        if model in log["failing"]:
            raise TimeoutError(f"{model} timed out")
        return fake_response()

    monkeypatch.setattr(gw.litellm, "completion", fake_completion)
    monkeypatch.setattr(gw.litellm, "completion_cost", lambda completion_response: 0.0)
    return log


def test_easy_task_routes_to_easy_model(calls):
    r = gw.route_meta("easy", "x")
    assert calls["models"] == [gw.EASY_MODEL]
    assert r.model == gw.EASY_MODEL and r.text == "positive" and not r.fell_back
    assert (r.prompt_tokens, r.completion_tokens) == (12, 3)


def test_hard_task_routes_to_hard_model(calls):
    gw.route_meta("hard", "x")
    assert calls["models"] == [gw.HARD_MODEL]


def test_unknown_task_is_rejected_without_calling_a_model(calls):
    with pytest.raises(ValueError):
        gw.route("medium", "x")
    assert calls["models"] == []


def test_primary_failure_falls_back_once(calls):
    calls["failing"].add(gw.HARD_MODEL)
    r = gw.route_meta("hard", "x")
    assert calls["models"] == [gw.HARD_MODEL, gw.FALLBACK_MODEL]
    assert r.fell_back and r.model == gw.FALLBACK_MODEL
    assert "timed out" in r.errors[0]


def test_fallback_failure_raises_and_does_not_loop(calls):
    calls["failing"].update({gw.HARD_MODEL, gw.FALLBACK_MODEL})
    with pytest.raises(gw.GatewayError):
        gw.route("hard", "x")
    assert calls["models"] == [gw.HARD_MODEL, gw.FALLBACK_MODEL]


def test_failing_fallback_as_primary_is_not_retried(calls):
    calls["failing"].add(gw.FALLBACK_MODEL)
    with pytest.raises(gw.GatewayError):
        gw.call_model(gw.FALLBACK_MODEL, "x")
    assert calls["models"] == [gw.FALLBACK_MODEL]


def test_fallback_gets_full_timeout_not_the_primary_budget(monkeypatch):
    seen = []

    def fake_completion(model, messages, timeout, temperature):
        seen.append((model, timeout))
        if model != gw.FALLBACK_MODEL:
            raise TimeoutError("too slow")
        return fake_response()

    monkeypatch.setattr(gw.litellm, "completion", fake_completion)
    monkeypatch.setattr(gw.litellm, "completion_cost", lambda completion_response: 0.0)
    gw.call_model_meta(gw.HARD_MODEL, "x", timeout=0.001)
    assert seen == [(gw.HARD_MODEL, 0.001), (gw.FALLBACK_MODEL, gw.TIMEOUT_S)]
