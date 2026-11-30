"""Iterative-feedback dataflow over a shared, bounded buffer pool.

Model
-----
- The execution graph contains one iterative operator. Keys converge at
  different speeds: key ``k`` must iterate ``targets[k]`` times.
- The operator consumes one batch per step. A record ``(key, i, v)`` is
  updated to ``(key, i+1, v + weight[key])``. When ``i+1`` reaches the
  key's target the record is emitted as final output; otherwise it is
  pushed back upstream inside a *feedback batch*.
- New input (from the source) and feedback (from the operator itself)
  share one bounded buffer pool. Every in-flight batch holds exactly one
  buffer from enqueue until the operator consumes it.
- Schedulers differ only in (a) how the pool is divided into tiers and
  (b) the operator's poll order. Everything else is identical, so any
  difference in liveness is caused by the scheduling policy.

Liveness argument for the tiered-credit policy
----------------------------------------------
The feedback tier is reserved: input can never acquire its buffers. The
operator always drains queued feedback before touching new input, so at
most one feedback batch is ever in flight when the operator starts
processing, and processing one batch releases at least the buffer the
next feedback batch needs. Hence feedback can always cycle and the
system always progresses. Input starvation of feedback is impossible
because the reserved tier is a hard guarantee, not a loan.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Record:
    key: str
    iteration: int
    value: int


@dataclass
class Batch:
    kind: str                      # 'input' | 'feedback'
    tier: str                      # pool tier that issued this batch's buffer
    records: tuple


class BufferPool:
    """Bounded buffer pool statically divided into named tiers.

    A tier can never exceed its cap, so a reserved tier is a hard
    guarantee: other traffic classes cannot drain it. ``capacity`` is the
    sum of all tier caps.
    """

    def __init__(self, tiers: dict):
        if not tiers or any(v <= 0 for v in tiers.values()):
            raise ValueError("tier caps must be positive")
        self.caps = dict(tiers)
        self.capacity = sum(self.caps.values())
        self.out = {t: 0 for t in self.caps}
        self.total = 0
        self.peak = {t: 0 for t in self.caps}
        self.peak_total = 0
        self.on_release = None     # optional hook(released_tier)

    def acquire(self, tier: str) -> bool:
        if self.out[tier] >= self.caps[tier]:
            return False
        self.out[tier] += 1
        self.total += 1
        self.peak[tier] = max(self.peak[tier], self.out[tier])
        self.peak_total = max(self.peak_total, self.total)
        return True

    def release(self, tier: str) -> None:
        assert self.out[tier] > 0, f"release of unheld '{tier}' buffer"
        self.out[tier] -= 1
        self.total -= 1
        if self.on_release is not None:
            self.on_release(tier)


@dataclass(frozen=True)
class Policy:
    name: str
    tiers: dict                    # tier -> max buffers (credits)
    tier_of: dict                  # batch kind -> tier it must acquire from
    poll_order: tuple              # operator input preference


class Engine:
    """Single-operator iterative dataflow with pluggable scheduling."""

    def __init__(self, targets, weights, v0, batch_size, policy):
        self.targets = dict(targets)
        self.weights = dict(weights)
        self.batch_size = batch_size
        self.policy = policy
        self.pool = BufferPool(policy.tiers)
        # initial records, not yet assigned a buffer
        self.source_pending = deque(Record(k, 0, v0[k]) for k in targets)
        self.queues = {"input": deque(), "feedback": deque()}
        self.blocked = None        # computed feedback batch that got no buffer
        self.outputs = []          # (key, iteration, value)
        self.done = set()
        self.ticks = 0
        self.progress = 0          # monotone work counter, for stall detection
        self.stalled = False
        self.ever_blocked = False
        self.cancelled = False
        self.status = "new"
        self.frontier_log = []     # (tick, frontier, done_count)
        self.peak_queued_batches = 0
        self.buffers_returned_on_cancel = 0
        # A released buffer is announced synchronously; a greedy source
        # re-fills its window before the operator's next acquire. This
        # models the credit-announcement race in real credit-based flow
        # control and is what makes the fixed-window deadlock real.
        self.pool.on_release = lambda tier: self._refill_source()

    # -- source ----------------------------------------------------------

    def _refill_source(self):
        if self.cancelled:
            return
        tier = self.policy.tier_of["input"]
        while self.source_pending and self.pool.acquire(tier):
            recs = []
            while self.source_pending and len(recs) < self.batch_size:
                recs.append(self.source_pending.popleft())
            self.queues["input"].append(Batch("input", tier, tuple(recs)))
            self.progress += 1
        self._update_peaks()

    # -- operator --------------------------------------------------------

    def step(self):
        """One operator action: retry a blocked emit, else consume one batch."""
        if self.cancelled:
            return
        if self.blocked is not None:
            # Backpressured on the feedback channel: the operator cannot
            # consume anything else until this emit goes through.
            self.ever_blocked = True
            if self.pool.acquire(self.blocked.tier):
                self.queues["feedback"].append(self.blocked)
                self.blocked = None
                self.progress += 1
                self._update_peaks()
            return
        for kind in self.policy.poll_order:
            if self.queues[kind]:
                batch = self._consume(kind)
                self._process(batch)
                self.progress += 1
                self._update_peaks()
                return

    def _consume(self, kind):
        batch = self.queues[kind].popleft()
        self.pool.release(batch.tier)   # release hook may refill the source
        self._update_peaks()
        return batch

    def _process(self, batch):
        fb = []
        for r in batch.records:
            it = r.iteration + 1
            val = r.value + self.weights[r.key]
            if it >= self.targets[r.key]:
                self.outputs.append((r.key, it, val))
                self.done.add(r.key)
                self.progress += 1
            else:
                fb.append(Record(r.key, it, val))
        if fb:
            self._emit_feedback(fb)

    def _emit_feedback(self, records):
        tier = self.policy.tier_of["feedback"]
        batch = Batch("feedback", tier, tuple(records))
        if not self.pool.acquire(tier):
            self.blocked = batch        # operator stalls holding results
            self.ever_blocked = True
            return
        self.queues["feedback"].append(batch)
        self.progress += 1
        self._update_peaks()

    # -- cancellation ------------------------------------------------------

    def cancel(self):
        """Drop all in-flight work and return every occupied buffer."""
        self.cancelled = True
        returned = 0
        for q in self.queues.values():
            while q:
                self.pool.release(q.popleft().tier)
                returned += 1
        # self.blocked holds no buffer by construction (that is why it is
        # blocked), so there is nothing to return for it.
        self.blocked = None
        self.source_pending.clear()
        self.buffers_returned_on_cancel = returned

    # -- observability -----------------------------------------------------

    def work_remaining(self):
        return (bool(self.source_pending)
                or any(self.queues.values())
                or self.blocked is not None)

    def in_flight(self):
        recs = list(self.source_pending)
        for q in self.queues.values():
            for b in q:
                recs.extend(b.records)
        if self.blocked is not None:
            recs.extend(self.blocked.records)
        return recs

    def frontier(self):
        """Min iteration among unfinished keys; max target when all done."""
        undone = {k for k in self.targets if k not in self.done}
        if not undone:
            return max(self.targets.values())
        return min(r.iteration for r in self.in_flight())

    def _log_frontier(self):
        # Integrity invariant: exactly one in-flight record per unfinished
        # key (no lost or duplicated iterations).
        inflight_keys = sorted(r.key for r in self.in_flight())
        undone = sorted(k for k in self.targets if k not in self.done)
        assert inflight_keys == undone, (inflight_keys, undone)
        self.frontier_log.append((self.ticks, self.frontier(), len(self.done)))

    def _update_peaks(self):
        n = len(self.queues["input"]) + len(self.queues["feedback"])
        self.peak_queued_batches = max(self.peak_queued_batches, n)


def run(engine, max_ticks=200_000, stall_after=30, cancel_at=None):
    """Drive the engine tick by tick until done / stalled / cancelled."""
    engine._refill_source()
    engine._log_frontier()
    last_progress, last_progress_tick = engine.progress, 0
    status = "tick-limit"
    for t in range(1, max_ticks + 1):
        engine.ticks = t
        if cancel_at is not None and t == cancel_at:
            engine.cancel()
            status = "cancelled"
            break
        engine.step()
        engine._log_frontier()
        if engine.progress != last_progress:
            last_progress, last_progress_tick = engine.progress, t
        elif engine.work_remaining() and t - last_progress_tick >= stall_after:
            engine.stalled = True
            status = "stalled"
            break
        if not engine.work_remaining():
            status = "done"
            break
    engine.status = status
    return engine
