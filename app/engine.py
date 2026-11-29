"""Deterministic storage-replication ring engine.

Topology
--------
Three switches are wired one-way in a ring: S0 -> S1 -> S2 -> S0.
``SWITCH_NAMES[i]`` is the name of switch ``i``; switch ``i`` forwards to
``(i + 1) % 3``.

Frames
------
A frame submitted at source ``s`` must travel exactly two hops and is then
consumed by the switch that receives its second hop:

    s --(hop 1)--> (s+1)%3 --(hop 2)--> (s+2)%3, where it is delivered.

So a frame is delivered by the *neighbour of its source*, two switches
downstream.  Each frame carries ``id`` (assigned by the client, unique),
``seq`` (per-source order), ``body`` text, and ``hops`` (0, 1 or 2).

Ticks and slots
---------------
Time advances in discrete ticks.  At every tick boundary:

1. **Admission** - frames may move from a source's pending list into the
   source's own outbound queue, within the per-egress slot limit and the
   admission policy (at most one in-network frame per source, see below).
2. **Movement** - every egress may emit at most one frame per tick; a frame
   travels at most one hop per tick, and only if it is actually received by
   the next egress (the next egress must have a free slot).  A first hop
   copies the frame into the next egress' queue (hop=1); a second hop is
   received by the destination switch and the frame is delivered.

A queue is attached to an egress; occupancy counts both frames that are
parked and frames reserved to be emitted this tick ("已占和已预留").  A frame
that cannot be admitted or forwarded stays at its source / previous hop.

Deadlock avoidance
------------------
The classic three-switch store-and-forward cycle stalls when every egress is
full of hop-1 frames and each one wants the next (full) egress.  The engine
never lets that state arise: it uses *empty-only admission* (a source may only
inject into its own egress while that egress is empty) combined with a strict
**global spare slot**: the sum of queue occupancies is never allowed to reach
the total slot count, so at every tick at least one queue has free space.
Together with "one emission per egress per tick" and two-hop frames whose
final hop needs no queue slot, this guarantees that whenever frames are
outstanding at least one frame advances.  We additionally reserve target
space while planning all first hops so concurrent emissions can never
oversubscribe a queue.  Admission of a new frame only happens while its own
egress is empty, so admitting can never block the very frame it is admitted
next to.

Delivery guarantee
------------------
Per source the pending list is FIFO and admission takes from its head, so
frames enter the network and are delivered in submission order.  A frame is
removed from its queue exactly when it is delivered (its source egress drains
FIFO), so every frame is delivered at most once.  The final hop does not need
a free slot, so a delivered frame cannot be overtaken by later frames of the
same source (later frames are still behind it in its source queue or not yet
admitted).  A frame can never be delivered twice because it is popped from the
queue in the same step it is marked delivered.
"""

from __future__ import annotations

import json
import os
import socket
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

SWITCHES = ("sw-a", "sw-b", "sw-c")
N_SWITCHES = len(SWITCHES)
HOP_LIMIT = 2
QUEUE_MIN = 1
QUEUE_MAX = 4
MAX_FRAMES_PER_TICK_PER_EGRESS = 1

# Per-source number of frames that may be in the ring at once.  One frame in
# flight per source is what makes the 3-source / 2-slot sample finish in six
# ticks and keeps the ring free of cyclic waits.
ADMISSION_WINDOW = 1

# How long a tick may sit blocked before a receive (waiting for the operator
# to click "继续收包") before it fails loudly.  Overridable via the
# DRILL_PAUSE_TIMEOUT environment variable (seconds).
DEFAULT_PAUSE_TIMEOUT = float(os.environ.get("DRILL_PAUSE_TIMEOUT", "300"))


class RingError(Exception):
    """Base error for ring operations."""


class ValidationError(RingError):
    """Raised for malformed API input."""


@dataclass
class Frame:
    """A single replication frame travelling around the ring."""

    id: str
    source: int
    seq: int
    body: str
    hops: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "source_name": SWITCHES[self.source],
            "seq": self.seq,
            "body": self.body,
            "hops": self.hops,
        }


@dataclass
class Event:
    """One observable step of one frame during a tick."""

    tick: int
    kind: str  # "admit" | "hop" | "deliver"
    frame_id: str
    source: int
    seq: int
    frm: int
    to: int
    hop: int  # hop number completed (1 or 2)
    body: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "kind": self.kind,
            "frame_id": self.frame_id,
            "source": self.source,
            "source_name": SWITCHES[self.source],
            "seq": self.seq,
            "from": self.frm,
            "from_name": SWITCHES[self.frm],
            "to": self.to,
            "to_name": SWITCHES[self.to],
            "hop": self.hop,
            "body": self.body,
        }


@dataclass
class TickReport:
    """What happened during one tick."""

    tick: int
    admitted: list[str] = field(default_factory=list)
    # Slots reserved on each egress while planning this tick's first hops.
    reserved: list[int] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    # Occupancy after the tick per egress.
    occupancy: list[int] = field(default_factory=list)
    # Pending frames per source after the tick.
    pending: list[int] = field(default_factory=list)
    # Total frames delivered after the tick.
    delivered_total: int = 0
    # True when at least one frame advanced this tick.
    progressed: bool = False
    # True when the tick produced no movement although work remains (a bug
    # guard, should never fire).
    stalled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "admitted": list(self.admitted),
            "reserved": list(self.reserved),
            "events": [e.to_dict() for e in self.events],
            "occupancy": list(self.occupancy),
            "pending": list(self.pending),
            "delivered_total": self.delivered_total,
            "progressed": self.progressed,
            "stalled": self.stalled,
        }


class RingEngine:
    """State machine for the three-switch ring.

    All public methods are synchronous and intended to be called while
    holding :attr:`lock`; :meth:`tick` emits frames over real UDP sockets
    before mutating state, so the trace always corresponds to datagrams that
    were actually received by the next switch.
    """

    def __init__(
        self,
        queues: Iterable[int] | None = None,
        *,
        host: str | None = None,
        base_port: int = 0,
        udp: bool = True,
        admission_window: int = ADMISSION_WINDOW,
        pause_timeout: float = DEFAULT_PAUSE_TIMEOUT,
    ) -> None:
        caps = list(queues) if queues is not None else [2, 2, 2]
        if len(caps) != N_SWITCHES:
            raise ValidationError(f"need {N_SWITCHES} queue sizes")
        for cap in caps:
            if not isinstance(cap, int) or not (QUEUE_MIN <= cap <= QUEUE_MAX):
                raise ValidationError(
                    f"queue sizes must be integers in [{QUEUE_MIN}, {QUEUE_MAX}]"
                )
        if admission_window < 1:
            raise ValidationError("admission window must be >= 1")
        self.caps = caps
        self.admission_window = admission_window
        self.lock = threading.RLock()
        self.udp_enabled = udp
        self.host = host or os.environ.get("DRILL_UDP_HOST", "127.0.0.1")

        # egress queue per switch; index 0 is the head (next to be emitted)
        self.queues: list[list[Frame]] = [[] for _ in range(N_SWITCHES)]
        self.pending: list[list[Frame]] = [[] for _ in range(N_SWITCHES)]
        self.next_seq = [0] * N_SWITCHES
        self.frame_order: dict[str, int] = {}
        self.delivered: list[Frame] = []
        self.delivered_ids: set[str] = set()
        self.delivered_seq: list[list[Frame]] = [[] for _ in range(N_SWITCHES)]
        self.tick_no = 0
        self.events_log: list[Event] = []
        self.report: TickReport | None = None
        self.history: list[dict[str, Any]] = []
        self._rr = 0  # round-robin start for admission ordering

        # ------------------------------------------------------------------
        # receive-pause machinery and tick gate
        # ------------------------------------------------------------------
        # Egresses whose *next* receive must pause right before recvfrom.
        self.pause_armed: set[int] = set()
        # The egress currently blocked waiting for "继续收包", if any.
        self.paused_egress: int | None = None
        # Frame the blocked receive is about to read (datagram already sent).
        self.paused_frame: Frame | None = None
        self.paused_tick: int | None = None
        self.paused_hop: int | None = None
        self.paused_from: int | None = None
        self._resume_event: threading.Event | None = None
        # Only one tick at a time; submit/state keep working while a tick is
        # blocked because the blocking receive happens *outside* self.lock.
        self.tick_gate = threading.Lock()
        self.tick_active = False
        self.pause_timeout = pause_timeout

        self._sockets: list[tuple[socket.socket, int]] = []
        if self.udp_enabled:
            self._open_sockets(base_port)

    # ------------------------------------------------------------------
    # sockets
    # ------------------------------------------------------------------
    def _open_sockets(self, base_port: int) -> None:
        for i in range(N_SWITCHES):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # base_port=0 means "any free port per switch"
            requested = 0 if base_port == 0 else base_port + i
            sock.bind((self.host, requested))
            sock.settimeout(0.2)
            self._sockets.append((sock, sock.getsockname()[1]))

    @property
    def ports(self) -> list[int]:
        return [port for _, port in self._sockets]

    def close(self) -> None:
        for sock, _ in self._sockets:
            sock.close()
        self._sockets.clear()

    # ------------------------------------------------------------------
    # receive pause control
    # ------------------------------------------------------------------
    def arm_pause(self, egress: int) -> dict[str, Any]:
        """Arm a one-shot pause on egress ``egress``'s next receive.

        The next tick whose first datagram lands on that egress stops after
        ``sendto`` and before ``recvfrom``; state keeps showing the previous
        complete tick until :meth:`resume_pause` releases it.
        """
        if not isinstance(egress, int) or not (0 <= egress < N_SWITCHES):
            raise ValidationError("egress must be 0, 1 or 2")
        with self.lock:
            self.pause_armed.add(egress)
            return self.pause_status()

    def resume_pause(self, egress: int | None = None) -> dict[str, Any]:
        """Release a blocked receive (or disarm a waiting break point)."""
        with self.lock:
            if egress is not None and (
                not isinstance(egress, int) or not (0 <= egress < N_SWITCHES)
            ):
                raise ValidationError("egress must be 0, 1 or 2")
            event = self._resume_event
            if event is not None and (egress is None or self.paused_egress == egress):
                self.paused_egress = None
                self.paused_frame = None
                self.paused_tick = None
                self.paused_hop = None
                self.paused_from = None
                self._resume_event = None
                status = self.pause_status()
            elif egress is not None and egress in self.pause_armed:
                self.pause_armed.discard(egress)
                status = self.pause_status()
            else:
                raise ValidationError("该出口当前没有等待中的收包")
        if event is not None:
            event.set()
        return status

    def pause_status(self) -> dict[str, Any]:
        """Snapshot of pause / tick-gate state (caller holds self.lock)."""
        return {
            "armed": sorted(self.pause_armed),
            "armed_names": [SWITCHES[i] for i in sorted(self.pause_armed)],
            "paused_egress": self.paused_egress,
            "paused_egress_name": (
                SWITCHES[self.paused_egress]
                if self.paused_egress is not None
                else None
            ),
            "paused_frame": self.paused_frame.to_dict() if self.paused_frame else None,
            "paused_tick": self.paused_tick,
            "paused_hop": self.paused_hop,
            "paused_from": self.paused_from,
            "paused_from_name": (
                SWITCHES[self.paused_from] if self.paused_from is not None else None
            ),
            "tick_active": self.tick_active,
        }

    def _send_hop(
        self, frm: int, to: int, frame: Frame, hop: int | None = None
    ) -> None:
        """Send exactly one hop over a real local UDP datagram.

        ``hop`` is the hop number *after* the crossing (1 for the first hop,
        2 for the final hop); it defaults to ``frame.hops + 1``.  The datagram
        leaves the *source switch's* own bound socket and is synchronously
        received from the *next switch's* socket.  Only a successful receive
        (with matching frame id, hop and source port) lets the frame advance,
        so the trace mirrors what was really received.
        """
        if not self.udp_enabled:
            return
        hop = frame.hops + 1 if hop is None else hop
        payload = json.dumps(
            {
                "id": frame.id,
                "source": frame.source,
                "seq": frame.seq,
                "body": frame.body,
                "hop": hop,
                "from": frm,
                "to": to,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        tx = self._sockets[frm][0]
        rx = self._sockets[to][0]
        tx.sendto(payload, (self.host, self.ports[to]))

        # Optional one-shot break point: the operator can make the next
        # receive of egress ``to`` stop here.  The datagram has already left
        # the sender and is buffered by the kernel on the receiver; the pause
        # happens *before* recvfrom reads it, with no engine state held.
        event: threading.Event | None = None
        with self.lock:
            if to in self.pause_armed:
                self.pause_armed.discard(to)
                self.paused_egress = to
                self.paused_frame = frame
                self.paused_tick = self.tick_no + 1
                self.paused_hop = hop
                self.paused_from = frm
                self._resume_event = event = threading.Event()
        if event is not None:
            if not event.wait(timeout=self.pause_timeout):
                with self.lock:
                    self.paused_egress = None
                    self.paused_frame = None
                    self.paused_tick = None
                    self.paused_hop = None
                    self.paused_from = None
                    self._resume_event = None
                raise TimeoutError(
                    f"等待出口 {SWITCHES[to]} 继续收包超时（{self.pause_timeout}s）"
                )

        data, addr = rx.recvfrom(65535)
        echoed = json.loads(data.decode("utf-8"))
        if (
            echoed.get("id") != frame.id
            or echoed.get("hop") != hop
            or echoed.get("from") != frm
            or addr[1] != self.ports[frm]
        ):
            raise RuntimeError("UDP receive mismatch")

    # ------------------------------------------------------------------
    # submission
    # ------------------------------------------------------------------
    def submit(
        self, source: int, body: str, *, frame_id: str | None = None
    ) -> Frame:
        """Append a frame to ``source``'s pending list.

        ``frame_id`` is optional; when omitted a unique id is generated.  The
        frame is *not* in the ring yet; it is admitted at the next tick if
        the admission policy allows it.
        """
        if not isinstance(source, int) or not (0 <= source < N_SWITCHES):
            raise ValidationError("source must be 0, 1 or 2")
        if not isinstance(body, str) or not body:
            raise ValidationError("body must be a non-empty string")
        if len(body) > 4096:
            raise ValidationError("body is limited to 4096 characters")
        if frame_id is None:
            frame_id = f"{SWITCHES[source]}#{self.next_seq[source] + 1}"
        if not isinstance(frame_id, str) or not frame_id:
            raise ValidationError("frame id must be a non-empty string")
        if frame_id in self.frame_order:
            raise ValidationError(f"duplicate frame id: {frame_id}")
        frame = Frame(
            id=frame_id, source=source, seq=self.next_seq[source], body=body
        )
        self.next_seq[source] += 1
        self.frame_order[frame_id] = source
        self.pending[source].append(frame)
        return frame

    def _outstanding(self, source: int) -> int:
        count = sum(
            1 for q in self.queues for f in q if f.source == source
        )
        return count
    # ------------------------------------------------------------------
    # tick
    # ------------------------------------------------------------------
    def _plan_tick(
        self,
    ) -> tuple[
        int,
        list[tuple[int, Frame]],
        list[tuple[int, int, Frame]],
        list[tuple[int, int, Frame]],
        list[int],
        int,
    ]:
        """Plan the next tick without mutating any engine state.

        Returns ``(tick_no, admits, deliveries, first_hops, reserved, new_rr)``.
        Movement is planned against a *virtual* post-admission view because the
        original rules let a freshly admitted frame take its first hop in the
        same tick.  Nothing here changes pending lists or queues, so while the
        tick later blocks on a UDP receive the visible state is still the
        previous complete tick.
        """
        total_slots = sum(self.caps)
        occupancy = sum(len(q) for q in self.queues)
        admits: list[tuple[int, Frame]] = []
        for offset in range(N_SWITCHES):
            s = (self._rr + offset) % N_SWITCHES
            if not self.pending[s]:
                continue
            if self._outstanding(s) >= self.admission_window:
                continue
            if self.queues[s]:
                # empty-only admission: never inject next to a frame that
                # is itself waiting for the same egress.
                continue
            if occupancy + 1 > total_slots - 1:
                # always keep one slot free across the ring
                continue
            admits.append((s, self.pending[s][0]))
            occupancy += 1
        new_rr = (self._rr + 1) % N_SWITCHES
        admit_by = dict(admits)

        def vhead(i: int) -> Frame | None:
            if i in admit_by:
                return admit_by[i]  # freshly admitted, hops == 0
            return self.queues[i][0] if self.queues[i] else None

        def vlen(i: int) -> int:
            return len(self.queues[i]) + (1 if i in admit_by else 0)

        # Delivery is possible for a front frame that already made its first
        # hop.  Final hops do not need target capacity, so plan them first and
        # use their departure as capacity credit for first hops that target
        # the same egress.
        delivery_queues: set[int] = set()
        for i in range(N_SWITCHES):
            head = vhead(i)
            if head is not None and head.hops == HOP_LIMIT - 1:
                delivery_queues.add(i)

        reserved = [0] * N_SWITCHES
        first_hops: list[tuple[int, int, Frame]] = []
        for i in range(N_SWITCHES):
            if i in delivery_queues:
                continue
            frame = vhead(i)
            if frame is None or frame.hops != 0:
                continue
            j = (i + 1) % N_SWITCHES
            credit = 1 if j in delivery_queues else 0
            if self.caps[j] - vlen(j) + credit - reserved[j] > 0:
                reserved[j] += 1
                first_hops.append((i, j, frame))

        deliveries = [
            (i, (i + 1) % N_SWITCHES, vhead(i)) for i in sorted(delivery_queues)
        ]
        return self.tick_no + 1, admits, deliveries, first_hops, reserved, new_rr

    def tick(self) -> TickReport:
        """Advance the ring by one tick and return what happened.

        Three phases:

        1. **plan** under :attr:`lock` — read-only, state stays on the previous
           complete tick;
        2. **execute** the real UDP crossings *without* the lock, which is what
           allows a receive to pause before ``recvfrom`` while the operator
           keeps submitting frames and refreshing state;
        3. **commit** under the lock — all planned admissions/movements land in
           one step, so the state never shows a half-finished tick.

        A second tick cannot start while one is in progress (the gate raises
        :class:`RingError`), covering both single-step and continuous driving.
        """
        if not self.tick_gate.acquire(blocking=False):
            raise RingError("当前拍尚未走完，不能再开一拍")
        try:
            with self.lock:
                plan = self._plan_tick()
                self.tick_active = True
            try:
                _, _, deliveries, first_hops, _, _ = plan
                for i, j, frame in deliveries:
                    # A final hop is a real frame crossing a real link; it is
                    # only committed after the datagram is received.
                    self._send_hop(i, j, frame, hop=HOP_LIMIT)
                for i, j, frame in first_hops:
                    self._send_hop(i, j, frame, hop=1)
            except BaseException:
                with self.lock:
                    self.tick_active = False
                raise
            with self.lock:
                try:
                    return self._commit_tick(plan)
                finally:
                    self.tick_active = False
        finally:
            self.tick_gate.release()

    def _commit_tick(
        self,
        plan: tuple[
            int,
            list[tuple[int, Frame]],
            list[tuple[int, int, Frame]],
            list[tuple[int, int, Frame]],
            list[int],
            int,
        ],
    ) -> TickReport:
        """Apply a planned tick to the real state (caller holds self.lock)."""
        tick_num, admits, deliveries, first_hops, reserved, new_rr = plan
        report = TickReport(tick=tick_num)
        events: list[Event] = []

        # --- admission (planned against the same pending heads) -------
        for s, frame in admits:
            if not self.pending[s] or self.pending[s][0] is not frame:
                raise RuntimeError("接纳计划与当前待发队列不一致")
            self.pending[s].pop(0)
            self.queues[s].append(frame)
            report.admitted.append(frame.id)
            events.append(
                Event(
                    tick=tick_num,
                    kind="admit",
                    frame_id=frame.id,
                    source=frame.source,
                    seq=frame.seq,
                    frm=s,
                    to=s,
                    hop=0,
                    body=frame.body,
                )
            )
        self._rr = new_rr

        # --- deliveries (second hop), datagrams already received ------
        for i, j, frame in deliveries:
            if not self.queues[i] or self.queues[i][0] is not frame:
                raise RuntimeError("交付计划与当前出口队列不一致")
            self.queues[i].pop(0)
            frame.hops = HOP_LIMIT
            self.delivered.append(frame)
            self.delivered_ids.add(frame.id)
            self.delivered_seq[frame.source].append(frame)
            report.progressed = True
            events.append(
                Event(
                    tick=tick_num,
                    kind="deliver",
                    frame_id=frame.id,
                    source=frame.source,
                    seq=frame.seq,
                    frm=i,
                    to=j,
                    hop=HOP_LIMIT,
                    body=frame.body,
                )
            )

        # --- first hops, datagrams already received -------------------
        for i, j, frame in first_hops:
            if not self.queues[i] or self.queues[i][0] is not frame:
                continue
            if len(self.queues[j]) >= self.caps[j]:
                # Lost the race to a delivery that did not actually happen;
                # frame stays put and the reservation is moot.
                continue
            self.queues[i].pop(0)
            frame.hops = 1
            self.queues[j].append(frame)
            report.progressed = True
            events.append(
                Event(
                    tick=tick_num,
                    kind="hop",
                    frame_id=frame.id,
                    source=frame.source,
                    seq=frame.seq,
                    frm=i,
                    to=j,
                    hop=1,
                    body=frame.body,
                )
            )

        # --- bookkeeping ----------------------------------------------
        report.events = events
        report.reserved = reserved
        report.occupancy = [len(q) for q in self.queues]
        report.pending = [len(p) for p in self.pending]
        report.delivered_total = len(self.delivered)
        self.tick_no = tick_num
        self.events_log.extend(events)
        if not report.progressed and self.has_work():
            report.stalled = True
        self.report = report
        self.history.append(report.to_dict())
        return report

    def has_work(self) -> bool:
        return (
            any(self.pending)
            or any(self.queues)
            or len(self.delivered) < len(self.frame_order)
        )

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            queues = []
            for i, q in enumerate(self.queues):
                queues.append(
                    {
                        "switch": SWITCHES[i],
                        "index": i,
                        "capacity": self.caps[i],
                        "used": len(q),
                        "frames": [f.to_dict() for f in q],
                    }
                )
            pending = []
            for i, p in enumerate(self.pending):
                pending.append(
                    {
                        "switch": SWITCHES[i],
                        "index": i,
                        "count": len(p),
                        "frames": [f.to_dict() for f in p],
                    }
                )
            return {
                "tick": self.tick_no,
                "switch_order": list(SWITCHES),
                "links": [
                    {"from": SWITCHES[i], "to": SWITCHES[(i + 1) % N_SWITCHES]}
                    for i in range(N_SWITCHES)
                ],
                "queues": queues,
                "pending": pending,
                "delivered": [f.to_dict() for f in self.delivered],
                "delivered_count": len(self.delivered),
                "submitted_count": len(self.frame_order),
                "frame_order": dict(self.frame_order),
                "admission_window": self.admission_window,
                "udp_ports": self.ports,
                "pause": self.pause_status(),
                "last_report": self.report.to_dict() if self.report else None,
                "history": self.history,
            }

    def frame_trace(self) -> list[dict[str, Any]]:
        """All recorded per-frame steps, ordered by tick."""
        with self.lock:
            return [e.to_dict() for e in self.events_log]

    def order_violations(self) -> list[dict[str, Any]]:
        """Return frames delivered out of per-source submission order."""
        violations: list[dict[str, Any]] = []
        for s in range(N_SWITCHES):
            seen = -1
            for frame in self.delivered_seq[s]:
                if frame.seq <= seen:
                    violations.append(
                        {
                            "source": s,
                            "source_name": SWITCHES[s],
                            "seq": frame.seq,
                            "frame_id": frame.id,
                        }
                    )
                seen = max(seen, frame.seq)
        return violations


def build_sample_engine(
    queues: Iterable[int] | None = None, **kwargs: Any
) -> RingEngine:
    """Three sources x three frames, two slots per egress (the built-in sample)."""
    engine = RingEngine(queues if queues is not None else [2, 2, 2], **kwargs)
    for s in range(N_SWITCHES):
        letter = chr(ord("A") + s)
        for k in range(3):
            engine.submit(s, f"replica-frame {letter}{k + 1}", frame_id=f"{letter}{k + 1}")
    return engine


def run_ticks(engine: RingEngine, n: int) -> list[TickReport]:
    return [engine.tick() for _ in range(n)]
