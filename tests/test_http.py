import os
import threading
import time
from collections import Counter

import pytest
import requests


BASE = os.environ.get("DRILL_URL")


class Api:
    """HTTP access to a running drill (local uvicorn or docker compose)."""

    def __init__(self, base: str) -> None:
        self.base = base
        self.s = requests.Session()

    def state(self):
        r = self.s.get(f"{self.base}/api/state", timeout=10)
        r.raise_for_status()
        return r.json()

    def reset(self, queues, sample=True):
        r = self.s.post(
            f"{self.base}/api/reset",
            json={"queues": list(queues), "sample": sample},
            timeout=10,
        )
        if r.status_code != 200:
            raise RuntimeError(r.text)
        return r.json()

    def submit(self, source, body, frame_id=None):
        payload = {"source": source, "body": body}
        if frame_id is not None:
            payload["frame_id"] = frame_id
        r = self.s.post(f"{self.base}/api/submit", json=payload, timeout=10)
        return r

    def tick(self, steps=1):
        r = self.s.post(f"{self.base}/api/tick?steps={steps}", timeout=120)
        r.raise_for_status()
        return r.json()

    def run_sample(self, **params):
        r = self.s.post(f"{self.base}/api/run-sample", params=params, timeout=120)
        r.raise_for_status()
        return r.json()

    def pause(self, egress):
        r = self.s.post(f"{self.base}/api/pause", json={"egress": egress}, timeout=10)
        r.raise_for_status()
        return r.json()

    def resume(self, egress=None):
        r = self.s.post(
            f"{self.base}/api/resume",
            json={"egress": egress} if egress is not None else {},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()


@pytest.fixture(scope="session")
def api():
    if BASE:
        yield Api(BASE)
        return
    from fastapi.testclient import TestClient
    from app.main import app

    class LocalApi(Api):
        def __init__(self):
            self.base = None
            self.client = TestClient(app)
            self.client.__enter__()

        def state(self):
            return self.client.get("/api/state").json()

        def reset(self, queues, sample=True):
            r = self.client.post(
                "/api/reset", json={"queues": list(queues), "sample": sample}
            )
            if r.status_code != 200:
                raise RuntimeError(r.text)
            return r.json()

        def submit(self, source, body, frame_id=None):
            payload = {"source": source, "body": body}
            if frame_id is not None:
                payload["frame_id"] = frame_id
            return self.client.post("/api/submit", json=payload)

        def tick(self, steps=1):
            return self.client.post(f"/api/tick?steps={steps}").json()

        def run_sample(self, **params):
            return self.client.post("/api/run-sample", params=params).json()

        def pause(self, egress):
            return self.client.post("/api/pause", json={"egress": egress}).json()

        def resume(self, egress=None):
            payload = {"egress": egress} if egress is not None else {}
            return self.client.post("/api/resume", json=payload).json()

    api = LocalApi()
    yield api
    api.client.__exit__(None, None, None)


def _drive(api, max_ticks=60):
    out = api.tick(20)
    total = 0
    while not out["state"]["done"] and total < max_ticks:
        assert not any(r["stalled"] for r in out["reports"]), out["reports"]
        total += len(out["reports"])
        out = api.tick(20)
    return out["state"]


def test_sample_finishes_within_8_ticks(api):
    out = api.run_sample(max_ticks=8)
    assert out["delivered"] == 9, out
    assert out["within_8_ticks"] is True, out
    assert out["ticks_used"] <= 8, out
    state = out["state"]
    assert state["done"] is True
    assert state["order_violations"] == []
    ids = [f["id"] for f in state["delivered"]]
    assert len(ids) == len(set(ids)) == 9
    for r in out["reports"]:
        assert r["progressed"], r
        assert r["stalled"] is False


def test_sample_delivery_order_per_source(api):
    out = api.run_sample(max_ticks=8)
    by_src = {}
    for f in out["state"]["delivered"]:
        by_src.setdefault(f["source"], []).append(f["seq"])
    for src, seqs in by_src.items():
        assert seqs == sorted(seqs), (src, seqs)


def test_three_way_single_slot_each(api):
    """Three paths sharing one slot per egress (1/1/1) still drain cleanly."""
    api.reset([1, 1, 1], sample=False)
    for src in range(3):
        for k in range(3):
            r = api.submit(src, f"slot-{src}-{k}")
            assert r.status_code == 200, r.text
    state = _drive(api)
    assert state["done"]
    assert state["delivered_count"] == 9
    assert state["order_violations"] == []


def test_submit_between_ticks_and_live_drain(api):
    api.reset([2, 2, 2], sample=False)
    for src in range(3):
        assert api.submit(src, f"first-{src}").status_code == 200
    api.tick(1)
    for src in range(3):
        assert api.submit(src, f"second-{src}").status_code == 200
    api.tick(1)
    for src in range(3):
        assert api.submit(src, f"third-{src}").status_code == 200
    state = _drive(api)
    assert state["delivered_count"] == 9
    bodies = [f["body"] for f in state["delivered"]]
    assert Counter(bodies) == Counter(
        [f"{p}-{s}" for s in range(3) for p in ("first", "second", "third")]
    )


def test_slot_limits_respected(api):
    api.reset([1, 1, 1], sample=False)
    for src in range(3):
        for k in range(3):
            api.submit(src, f"limit-{src}-{k}")
    for _ in range(3):
        out = api.tick(1)
        for cap, occ in zip([1, 1, 1], out["state"]["last_report"]["occupancy"]):
            assert occ <= cap, out
    state = _drive(api)
    assert state["done"]


def test_invalid_inputs(api):
    assert api.submit(9, "bad").status_code == 422
    assert api.submit(0, "").status_code == 422


def test_invalid_capacity_rejected(api):
    api.reset([2, 2, 2], sample=False)
    if api.base:
        r = api.s.post(
            f"{api.base}/api/reset", json={"queues": [5, 1, 1], "sample": True}
        )
        assert r.status_code == 400
    else:
        r = api.client.post(
            "/api/reset", json={"queues": [5, 1, 1], "sample": True}
        )
        assert r.status_code == 400
    api.reset([2, 2, 2], sample=True)


# ---------------------------------------------------------------------------
# receive pause / resume over HTTP
# ---------------------------------------------------------------------------
# These tests drive a tick from a worker thread while the main thread keeps
# calling /api/state and /api/submit.  The in-process TestClient is a single
# synchronous portal and cannot express that concurrency, so they only run
# against a real server (DRILL_URL, e.g. uvicorn or docker compose).
LIVE_SERVER = bool(BASE)
pytestmark_live = pytest.mark.skipif(
    not LIVE_SERVER, reason="并发暂停语义需要真实服务（设置 DRILL_URL）"
)


def _wait_paused(api, egress, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pause = api.state()["pause"]
        if pause["paused_egress"] == egress:
            return pause
        time.sleep(0.02)
    raise AssertionError("receive never paused")


def _post(api, path, json_body=None, timeout=10):
    """POST on a fresh connection/session.

    The shared session's keep-alive connection may be occupied by the tick
    request that is blocked on a paused receive; concurrent probes must not
    queue behind it.
    """
    if api.base:
        return requests.post(
            f"{api.base}{path}", json=json_body or {}, timeout=timeout
        )
    return api.client.post(path, json=json_body or {})


def _get(api, path, timeout=10):
    if api.base:
        return requests.get(f"{api.base}{path}", timeout=timeout)
    return api.client.get(path)


@pytestmark_live
def test_pause_keeps_state_and_submit_responsive(api):
    api.reset([2, 2, 2], sample=True)
    api.tick(1)  # tick 1: admits + first hops; tick stays at 1
    api.pause(1)

    box = {}
    t = threading.Thread(target=lambda: box.update(out=api.tick(1)), daemon=True)
    t.start()
    pause = _wait_paused(api, 1)

    # While blocked before recvfrom, state still shows the last complete tick.
    state = _get(api, "/api/state").json()
    assert state["tick"] == 1
    assert state["pause"]["paused_egress"] == 1
    assert state["pause"]["paused_frame"] is not None
    assert state["pause"]["paused_hop"] == 2

    # The operator can still refresh state and submit frames while waiting.
    r = _post(api, "/api/submit",
              {"source": 0, "body": "submitted-while-waiting", "frame_id": "W1"})
    assert r.status_code == 200, r.text
    state = _get(api, "/api/state").json()
    assert any(f["id"] == "W1" for f in state["pending"][0]["frames"])
    # The new frame must not occupy a queue slot during the waiting tick.
    assert all(
        f["id"] != "W1" for q in state["queues"] for f in q["frames"]
    )

    # A second tick cannot be opened while the current one is in flight.
    r2 = _post(api, "/api/tick?steps=1")
    assert r2.status_code == 409

    api.resume()
    t.join(timeout=15)
    assert "out" in box
    assert box["out"]["reports"][0]["tick"] == 2
    state = api.state()
    assert state["tick"] == 2
    assert state["pause"]["paused_egress"] is None
    # Submitted frame is still only pending: earliest next tick admission.
    assert any(f["id"] == "W1" for f in state["pending"][0]["frames"])
    assert all(
        f["id"] != "W1" for q in state["queues"] for f in q["frames"]
    )


@pytestmark_live
def test_drain_after_waiting_on_last_frame_delivers_appended_frames(api):
    api.reset([2, 2, 2], sample=False)
    assert api.submit(0, "the-last-frame", frame_id="LF").status_code == 200
    api.tick(1)  # admit + first hop
    # Final hop of LF is egress 1 -> egress 2.
    api.pause(2)

    box = {}
    t = threading.Thread(target=lambda: box.update(out=api.tick(1)), daemon=True)
    t.start()
    _wait_paused(api, 2)

    # Even though LF is the last currently-in-flight frame, append more work
    # while its delivery is waiting.
    for k in range(3):
        r = _post(api, "/api/submit",
                  {"source": 0, "body": f"extra-{k}", "frame_id": f"E{k}"})
        assert r.status_code == 200

    api.resume()
    t.join(timeout=15)
    assert "out" in box
    state = api.state()
    delivered = [f["id"] for f in state["delivered"]]
    assert delivered == ["LF"]
    assert state["done"] is False  # not "all received" yet

    # Continuous driving must finish the frames accepted during the wait
    # before reporting completion.
    out = api.tick(20)
    guard = 0
    while not out["state"]["done"] and guard < 10:
        assert not any(r["stalled"] for r in out["reports"])
        out = api.tick(20)
        guard += 1
    state = out["state"]
    assert state["done"] is True
    ids = {f["id"] for f in state["delivered"]}
    assert {"LF", "E0", "E1", "E2"}.issubset(ids)
    assert state["order_violations"] == []


def test_resume_disarms_idle_pause_and_rejects_unknown(api):
    api.reset([2, 2, 2], sample=False)
    out = api.pause(0)
    assert out["pause"]["armed"] == [0]
    out = api.resume(0)
    assert out["pause"]["armed"] == []
    if api.base:
        r = api.s.post(f"{api.base}/api/resume", json={}, timeout=10)
        assert r.status_code == 409
    else:
        r = api.client.post("/api/resume", json={})
        assert r.status_code == 409
