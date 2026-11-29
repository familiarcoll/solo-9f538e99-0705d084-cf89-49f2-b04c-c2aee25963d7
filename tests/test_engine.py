import itertools
import random
import threading

import pytest

from app.engine import (
    HOP_LIMIT,
    N_SWITCHES,
    RingError,
    SWITCHES,
    Frame,
    RingEngine,
    ValidationError,
    build_sample_engine,
    run_ticks,
)


def build_frame(frame_id: str, source: int, seq: int) -> Frame:
    return Frame(id=frame_id, source=source, seq=seq, body=f"block-{seq}")


def drain(engine: RingEngine, limit: int = 5000) -> list:
    reports = []
    while engine.has_work():
        report = engine.tick()
        reports.append(report)
        assert not report.stalled, report.to_dict()
        if len(reports) >= limit:
            raise AssertionError("did not drain")
    return reports


def shot(engine: RingEngine):
    return tuple(tuple((f.id, f.source, f.hops) for f in q) for q in engine.queues)


def test_builtin_sample_finishes_in_six_ticks():
    engine = build_sample_engine(udp=False)
    reports = []
    for _ in range(8):
        if not engine.has_work():
            break
        reports.append(engine.tick())
    assert engine.tick_no == 6, engine.snapshot()["last_report"]
    assert len(engine.delivered) == 9
    assert not engine.has_work()
    assert [r.tick for r in reports] == [1, 2, 3, 4, 5, 6]
    for report in reports:
        assert report.progressed and not report.stalled
    assert engine.order_violations() == []
    assert len(set(engine.delivered_ids)) == 9


def test_every_frame_takes_exactly_two_hops():
    engine = build_sample_engine(udp=False)
    drain(engine)
    for event in engine.frame_trace():
        if event["kind"] == "hop":
            assert event["hop"] == 1
            assert event["to"] == (event["from"] + 1) % N_SWITCHES
        elif event["kind"] == "deliver":
            assert event["hop"] == HOP_LIMIT
        elif event["kind"] == "admit":
            assert event["hop"] == 0
    delivered_from = {
        e["frame_id"]: e["from"] for e in engine.frame_trace() if e["kind"] == "deliver"
    }
    for frame in engine.delivered:
        assert delivered_from[frame.id] == (frame.source + 1) % N_SWITCHES


def test_three_way_single_slot_drains():
    """Three sources, one slot per egress, three frames each: no cyclic wait."""
    engine = RingEngine([1, 1, 1], udp=False)
    for s in range(N_SWITCHES):
        for k in range(3):
            engine.submit(s, f"single-{s}-{k}")
    reports = drain(engine)
    assert len(reports) == 10
    assert len(engine.delivered) == 9
    assert engine.order_violations() == []
    assert [len(q) for q in engine.queues] == [0, 0, 0]
    for report in reports:
        assert report.progressed and not report.stalled


def test_one_slot_one_frame_each():
    engine = RingEngine([1, 1, 1], udp=False)
    for s in range(N_SWITCHES):
        engine.submit(s, f"one-{s}")
    drain(engine)
    assert len(engine.delivered) == 3
    # delivered in submission order per source trivially
    assert sorted(f.id for f in engine.delivered) == sorted(
        f"sw-{'abc'[s]}#1" for s in range(3)
    )


@pytest.mark.parametrize(
    "caps", list(itertools.product([1, 2, 3, 4], repeat=3))
)
def test_all_capacity_combinations_never_deadlock(caps):
    engine = RingEngine(list(caps), udp=False)
    rnd = random.Random(sum(caps))
    submitted = 0
    for _ in range(12):
        for s in range(N_SWITCHES):
            if rnd.random() < 0.7:
                engine.submit(s, f"cap-{caps}-{submitted}")
                submitted += 1
        report = engine.tick()
        assert not report.stalled, (caps, report.to_dict())
    drain(engine)
    assert len(engine.delivered) == submitted
    assert len(set(engine.delivered_ids)) == submitted
    assert engine.order_violations() == []


def test_delivery_order_matches_submission_order_per_source():
    engine = RingEngine([3, 1, 4], udp=False)
    expected = {}
    for seq in range(12):
        for s in range(N_SWITCHES):
            body = f"src{s}-msg{seq}"
            frame = engine.submit(s, body)
            expected.setdefault(s, []).append(frame.id)
    drain(engine)
    for s in range(N_SWITCHES):
        got = [f.id for f in engine.delivered if f.source == s]
        assert got == expected[s]
    assert engine.order_violations() == []


def test_frames_never_exceed_capacity_or_one_move_per_egress():
    engine = RingEngine([2, 3, 4], udp=False)
    for seq in range(6):
        for s in range(N_SWITCHES):
            engine.submit(s, f"load-{s}-{seq}")
    while engine.has_work():
        before = shot(engine)
        report = engine.tick()
        assert all(
            len(q) <= cap for q, cap in zip(engine.queues, engine.caps)
        ), (engine.snapshot(), report.to_dict())
        moved = 0
        for event in report.events:
            if event.kind in ("hop", "deliver"):
                moved += 1
        assert moved <= N_SWITCHES
        for i in range(N_SWITCHES):
            sends = [
                e
                for e in report.events
                if e.frm == i and e.kind in ("hop", "deliver")
            ]
            assert len(sends) <= 1, report.to_dict()
        # exactly one hop per moving frame per tick
        for event in report.events:
            if event.kind == "hop":
                assert event.hop == 1
            if event.kind == "deliver":
                assert event.hop == 2
        del before


def test_admission_is_fifo_and_only_into_empty_own_queue():
    engine = RingEngine([2, 2, 2], udp=False)
    for k in range(3):
        engine.submit(0, f"fifo-{k}")
    assert [f.seq for f in engine.pending[0]] == [0, 1, 2]
    # Block the first hop so the admitted frame stays in the source queue:
    # fill the next egress and give it a first-hop frame at its head.
    engine.queues[1] = [
        build_frame("block0", 1, 0),
        build_frame("block1", 1, 1),
    ]
    engine.tick()
    assert engine.queues[0][0].seq == 0
    assert engine.queues[0][0].hops == 0
    assert [f.seq for f in engine.pending[0]] == [1, 2]
    # empty-only: the queue is not empty at admission time, so nothing new
    # is admitted on the next tick.
    frame0 = engine.queues[0][0]
    engine.queues[1].pop(0)  # let the blocker's second hop happen
    engine.tick()
    assert [f.seq for f in engine.pending[0]] == [1, 2]
    assert [f.id for f in engine.queues[1]] == [frame0.id]


def test_duplicate_and_bad_input_rejected():
    engine = RingEngine([2, 2, 2], udp=False)
    engine.submit(0, "a", frame_id="dup")
    with pytest.raises(ValidationError):
        engine.submit(0, "b", frame_id="dup")
    with pytest.raises(ValidationError):
        engine.submit(3, "c")
    with pytest.raises(ValidationError):
        engine.submit(0, "")
    with pytest.raises(ValidationError):
        RingEngine([0, 2, 2], udp=False)
    with pytest.raises(ValidationError):
        RingEngine([2, 2, 2, 2], udp=False)


def test_real_udp_round_trip():
    engine = build_sample_engine(udp=True)
    ports = engine.ports
    assert len(set(ports)) == 3
    reports = drain(engine)
    assert engine.tick_no == 6
    assert len(engine.delivered) == 9
    assert all(r.progressed for r in reports)
    engine.close()


def test_udp_uses_real_datagrams(monkeypatch):
    """Every committed hop must have been received from a real UDP socket."""
    import socket as socket_mod

    sender = socket_mod.socket
    sent = []

    class RecordingSocket:
        def __init__(self, *args, **kwargs):
            self._sock = sender(*args, **kwargs)

        def sendto(self, data, addr):
            sent.append((addr, data))
            return self._sock.sendto(data, addr)

        def __getattr__(self, name):
            return getattr(self._sock, name)

    monkeypatch.setattr(socket_mod, "socket", RecordingSocket)
    engine = build_sample_engine(udp=True)
    drain(engine)
    engine.close()
    # 18 real link crossings: 9 frames x 2 hops
    assert len(sent) == 18
    import json

    seen = set()
    for addr, data in sent:
        payload = json.loads(data)
        seen.add((payload["id"], payload["hop"]))
    assert len(seen) == 18
    assert all(addr[0] == "127.0.0.1" for addr, _ in sent)


def test_snapshot_shape():
    engine = build_sample_engine(udp=False)
    engine.tick()
    snap = engine.snapshot()
    assert [q["switch"] for q in snap["queues"]] == list(SWITCHES)
    assert [q["capacity"] for q in snap["queues"]] == [2, 2, 2]
    assert [p["count"] for p in snap["pending"]] == [2, 2, 2]
    assert snap["delivered_count"] == 0
    assert snap["last_report"]["tick"] == 1
    assert snap["last_report"]["reserved"] == [1, 1, 1]
    assert len(snap["history"]) == 1


# ---------------------------------------------------------------------------
# receive-pause machinery
# ---------------------------------------------------------------------------
def _wait_until(condition, timeout=5.0):
    deadline = threading.Event()
    deadline.wait(0.01)
    for _ in range(int(timeout * 100)):
        if condition():
            return
        threading.Event().wait(0.01)
    raise AssertionError("condition not met before timeout")


def test_pause_blocks_before_recv_and_state_keeps_last_full_tick():
    engine = build_sample_engine(udp=True, pause_timeout=10)
    # Tick 1 completes normally: three first hops.
    engine.tick()
    assert engine.tick_no == 1

    # Arm a one-shot pause on sw-b's receive (egress 1).  Tick 2 is a pure
    # delivery tick; whichever crossing hits egress 1 first blocks there.
    status = engine.arm_pause(1)
    assert status["armed"] == [1]
    assert status["paused_egress"] is None

    done = threading.Event()
    box = {}

    def run_tick():
        box["report"] = engine.tick()
        done.set()

    t = threading.Thread(target=run_tick, daemon=True)
    t.start()
    _wait_until(lambda: engine.snapshot()["pause"]["paused_egress"] == 1)

    with engine.lock:
        pause = engine.pause_status()
        assert pause["paused_egress"] == 1
        # After tick 1, sw-a's own queue holds C1 (it received C1's first
        # hop); sw-a -> sw-b is therefore the delivery crossing into egress 1.
        assert pause["paused_from"] == 0
        assert pause["paused_frame"]["hops"] == 1
        assert pause["paused_hop"] == 2
        assert pause["paused_tick"] == 2
        # The in-flight tick must not be observable: still the previous tick.
        assert engine.tick_no == 1
        assert engine.snapshot()["tick"] == 1
        assert engine.report.tick == 1
        assert len(engine.delivered) == 0

    # A second tick cannot be opened while the current one is waiting.
    with pytest.raises(RingError):
        engine.tick()

    # Submitting during the wait works and the frame lands in the pending
    # list immediately; it cannot occupy a queue slot this tick.
    extra = engine.submit(0, "during-wait", frame_id="WAIT1")
    with engine.lock:
        assert engine.pending[0][-1] is extra
        assert all(extra is not f for q in engine.queues for f in q)
        # Tick 2's admission was planned before submission, so the frame
        # remains pending after the tick commits as well.
    assert not done.is_set()

    engine.resume_pause()
    assert done.wait(timeout=5)
    t.join(timeout=5)
    report = box["report"]
    assert report.tick == 2
    assert {e.kind for e in report.events} == {"deliver"}
    assert len(engine.delivered) == 3
    with engine.lock:
        assert engine.pending[0][-1] is extra
        assert all(extra is not f for q in engine.queues for f in q)
        assert engine.pause_status()["paused_egress"] is None
        assert engine.pause_status()["armed"] == []
    engine.close()


def test_wait_on_last_frame_delivery_then_appended_frames_are_drained():
    engine = RingEngine([2, 2, 2], udp=True, pause_timeout=10)
    engine.submit(0, "only-frame", frame_id="LAST")
    engine.tick()  # admit + first hop: frame now hop-1 in egress 1
    assert engine.queues[1][0].id == "LAST"

    # Pause the receiving egress of the final hop (egress 2 = sw-c).
    engine.arm_pause(2)
    done = threading.Event()
    box = {}

    def run_tick():
        box["report"] = engine.tick()
        done.set()

    t = threading.Thread(target=run_tick, daemon=True)
    t.start()
    _wait_until(lambda: engine.snapshot()["pause"]["paused_egress"] == 2)
    assert engine.snapshot()["pause"]["paused_frame"]["id"] == "LAST"

    # While the last frame's delivery is waiting, append more frames.
    appended = []
    for k in range(3):
        appended.append(
            engine.submit(0, f"appended-{k}", frame_id=f"APP{k}").id
        )
    state = engine.snapshot()
    assert state["tick"] == 1  # last complete tick, tick 2 not committed
    assert state["delivered_count"] == 0
    assert [f["id"] for f in state["pending"][0]["frames"]] == appended

    engine.resume_pause()
    assert done.wait(timeout=5)
    t.join(timeout=5)
    assert box["report"].tick == 2
    assert [f.id for f in engine.delivered] == ["LAST"]
    # The appended frames still have to be delivered: not "done" yet.
    assert engine.has_work()
    assert not engine.delivered_ids.intersection(appended)

    # Continuous driving (the drain button) must send them before reporting
    # completion.
    while engine.has_work():
        report = engine.tick()
        assert not report.stalled
    delivered = [f.id for f in engine.delivered]
    assert delivered[0] == "LAST"
    assert set(appended).issubset(delivered)
    assert engine.order_violations() == []
    engine.close()


def test_pause_is_one_shot_and_skip_keeps_arm_armed():
    # Single source: tick 1 admit+hop (lands on egress 1); tick 2 delivers
    # (lands on egress 2).  Arming egress 2 before tick 1 must NOT fire then.
    engine = RingEngine([2, 2, 2], udp=True)
    engine.submit(0, "one", frame_id="X")
    engine.arm_pause(2)

    done = threading.Event()
    box = {}

    def run_tick():
        box["report"] = engine.tick()
        done.set()

    t = threading.Thread(target=run_tick)
    t.start()
    assert done.wait(timeout=5)
    t.join(timeout=5)
    with engine.lock:
        assert engine.pause_status()["armed"] == [2]
        assert engine.pause_status()["paused_egress"] is None
    assert engine.queues[1][0].id == "X"

    # Tick 2 crosses into egress 2 and now blocks there.
    t2 = threading.Thread(target=run_tick)
    t2.start()
    _wait_until(lambda: engine.snapshot()["pause"]["paused_egress"] == 2)
    engine.resume_pause()
    assert done.wait(timeout=5)
    t2.join(timeout=5)
    assert [f.id for f in engine.delivered] == ["X"]
    engine.close()


def test_resume_disarms_idle_pause_and_rejects_unknown_wait():
    engine = RingEngine([2, 2, 2], udp=False)
    engine.arm_pause(0)
    status = engine.resume_pause(0)
    assert status["armed"] == []
    with pytest.raises(ValidationError):
        engine.resume_pause(0)


def test_pause_validation_and_timeout():
    engine = RingEngine([2, 2, 2], udp=True)
    with pytest.raises(ValidationError):
        engine.arm_pause(3)
    timed = RingEngine([2, 2, 2], udp=True, pause_timeout=0.05)
    timed.arm_pause(1)
    timed.submit(0, "tick", frame_id="T")
    with pytest.raises(TimeoutError):
        timed.tick()
    with timed.lock:
        assert timed.tick_active is False
        assert timed.paused_egress is None
    # The gate is released again: a fresh tick without a pause works.
    timed.tick()
    timed.close()
    engine.close()
