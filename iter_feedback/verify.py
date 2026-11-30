#!/usr/bin/env python3
"""Scenario comparison: fixed-window vs. tiered-credit scheduling.

Run:  python3 verify.py
Exit code is 0 iff every check passes.
"""
import sys

from sim import Engine, Policy, run

# --------------------------------------------------------------------------
# Workload: ten keys with very different convergence speeds (iterations
# needed = 1..89). Ten keys / batch size 2 = 5 input batches, one more
# than the pool can hold (4) -- this is the adversarial ingredient: the
# source can always re-take a freed buffer before the operator emits
# feedback, and the very first processed batch already produces feedback.
# --------------------------------------------------------------------------
KEYS = [f"k{i}" for i in range(10)]
TARGETS = dict(zip(KEYS, [1, 2, 3, 5, 8, 13, 21, 34, 55, 89]))
WEIGHTS = {k: i + 1 for i, k in enumerate(KEYS)}
V0 = {k: 100 * i for i, k in enumerate(KEYS)}
BATCH = 2
CAP = 4          # total buffers shared by new input and feedback
RESERVE = 2      # credits reserved for feedback in the tiered policy
MAX_T = max(TARGETS.values())

P_FIXED = Policy("fixed-window",
                 tiers={"shared": CAP},
                 tier_of={"input": "shared", "feedback": "shared"},
                 poll_order=("input", "feedback"))
P_SPLIT = Policy("static-split",   # reserved buffer, but no priority
                 tiers={"input": CAP - 1, "feedback": 1},
                 tier_of={"input": "input", "feedback": "feedback"},
                 poll_order=("input", "feedback"))
P_TIERED = Policy("tiered-credit",  # reserved credits + feedback priority
                  tiers={"input": CAP - RESERVE, "feedback": RESERVE},
                  tier_of={"input": "input", "feedback": "feedback"},
                  poll_order=("feedback", "input"))
P_ORACLE = Policy("oracle-unbounded",
                  tiers={"shared": 1 << 20},
                  tier_of={"input": "shared", "feedback": "shared"},
                  poll_order=("feedback", "input"))


def expected(targets):
    return {k: (targets[k], V0[k] + WEIGHTS[k] * targets[k]) for k in targets}


def make(policy, targets=TARGETS):
    return Engine(targets, WEIGHTS, V0, BATCH, policy)


def outputs_of(engine):
    return {k: (it, v) for k, it, v in engine.outputs}


def frontier_series(engine):
    return [f for _, f, _ in engine.frontier_log]


def monotone(xs):
    return all(a <= b for a, b in zip(xs, xs[1:]))


CHECKS = []


def check(name, cond, detail=""):
    CHECKS.append((name, bool(cond), detail))
    return cond


# --------------------------------------------------------------------------
# S1: benign input (every key converges in 1 iteration -> no feedback at
# all). Fixed window completes: the stall is input-dependent, not a bug
# that fires on every workload.
# --------------------------------------------------------------------------
benign_targets = {k: 1 for k in KEYS}
s1 = run(make(P_FIXED, benign_targets))
check("S1 benign input: fixed-window completes", s1.status == "done",
      f"status={s1.status}")
check("S1 benign input: outputs correct",
      outputs_of(s1) == expected(benign_targets))

# --------------------------------------------------------------------------
# S2: adversarial input + fixed window -> deadlock. Input and feedback
# wait on each other: the pool is 100% held by queued input while the
# operator sits blocked trying to emit the first feedback batch.
# --------------------------------------------------------------------------
s2 = run(make(P_FIXED))
check("S2 fixed-window: stalls on adversarial input", s2.status == "stalled",
      f"status={s2.status}")
check("S2 fixed-window: output incomplete",
      0 < len(s2.outputs) < len(KEYS), f"outputs={len(s2.outputs)}")
check("S2 fixed-window: all buffers captive at stall",
      s2.pool.total == CAP, f"held={s2.pool.total}/{CAP}")
check("S2 fixed-window: frontier stuck below max",
      s2.frontier() < MAX_T, f"frontier={s2.frontier()}")
check("S2 fixed-window: operator blocked on feedback emit",
      s2.blocked is not None and s2.ever_blocked)

# --------------------------------------------------------------------------
# S3: adversarial input + static split (feedback gets its own buffer but
# the operator still polls input first) -> still stalls. Reservation
# without priority is not enough.
# --------------------------------------------------------------------------
s3 = run(make(P_SPLIT))
check("S3 static-split (no priority): still stalls", s3.status == "stalled",
      f"status={s3.status}")
check("S3 static-split: feedback buffer captive at stall",
      s3.pool.out["feedback"] == 1)

# --------------------------------------------------------------------------
# S4: adversarial input + tiered credit -> completes. Verify final output,
# output frontier and peak state.
# --------------------------------------------------------------------------
s4 = run(make(P_TIERED))
check("S4 tiered-credit: completes", s4.status == "done",
      f"status={s4.status}")
check("S4 tiered-credit: final output exact",
      outputs_of(s4) == expected(TARGETS))
check("S4 tiered-credit: each key output exactly once",
      len(s4.outputs) == len({k for k, _, _ in s4.outputs}) == len(KEYS))
check("S4 tiered-credit: frontier monotone",
      monotone(frontier_series(s4)))
check("S4 tiered-credit: frontier reaches max target",
      s4.frontier() == MAX_T, f"frontier={s4.frontier()}")
check("S4 tiered-credit: never blocked on feedback emit",
      not s4.ever_blocked)
check("S4 tiered-credit: peak buffers within capacity",
      s4.pool.peak_total <= CAP, f"peak={s4.pool.peak_total}")
check("S4 tiered-credit: feedback tier stayed within reserve",
      s4.pool.peak["feedback"] <= RESERVE,
      f"peak_feedback={s4.pool.peak['feedback']}")
check("S4 tiered-credit: all buffers returned by end of run",
      s4.pool.total == 0)

# --------------------------------------------------------------------------
# S5: same input, unbounded buffers (oracle). Independent execution path;
# its output must equal both the analytical expectation and S4's output.
# --------------------------------------------------------------------------
s5 = run(make(P_ORACLE))
check("S5 oracle: completes", s5.status == "done", f"status={s5.status}")
check("S5 oracle: output matches analytical expectation",
      outputs_of(s5) == expected(TARGETS))
check("S5 oracle: tiered-credit output identical to oracle",
      outputs_of(s4) == outputs_of(s5))

# --------------------------------------------------------------------------
# S6: cancellation mid-run must return every occupied buffer.
# --------------------------------------------------------------------------
s6 = make(P_TIERED)
run(s6, cancel_at=40)
check("S6 cancel: run was cancelled mid-flight",
      s6.status == "cancelled" and s6.buffers_returned_on_cancel > 0,
      f"returned={s6.buffers_returned_on_cancel}")
check("S6 cancel: every occupied buffer returned",
      s6.pool.total == 0 and all(v == 0 for v in s6.pool.out.values()),
      f"out={s6.pool.out}")
check("S6 cancel: partial outputs still correct",
      all(expected(TARGETS)[k] == (it, v) for k, it, v in s6.outputs))
check("S6 cancel: frontier was monotone up to cancel",
      monotone(frontier_series(s6)))

# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def row(tag, e):
    tiers = ",".join(f"{t}:{e.pool.peak[t]}" for t in e.pool.peak)
    return (f"  {tag:<34} {e.status:<10} ticks={e.ticks:<4} "
            f"out={len(e.outputs):>2}/{len(e.targets)} "
            f"frontier={e.frontier():<3} peak_buf={e.pool.peak_total} "
            f"({tiers}) peak_queued={e.peak_queued_batches}")


print("=" * 78)
print("Scenario summary (adversarial input unless noted)")
print("=" * 78)
print(row("S1 fixed-window / benign input", s1))
print(row("S2 fixed-window", s2))
print(row("S3 static-split, input-first", s3))
print(row("S4 tiered-credit, feedback-first", s4))
print(row("S5 oracle, unbounded buffers", s5))
print(f"  {'S6 tiered-credit, cancel@40':<34} {s6.status:<10} "
      f"ticks={s6.ticks:<4} out={len(s6.outputs):>2}/{len(s6.targets)} "
      f"buffers_returned={s6.buffers_returned_on_cancel} "
      f"held_after={s6.pool.total}")

print()
print("S4 frontier progression (tick: frontier/done):")
log = s4.frontier_log
samples = [log[0], log[len(log)//4], log[len(log)//2],
           log[3*len(log)//4], log[-1]]
print("  " + "  ".join(f"t{t}: {f}/{d}" for t, f, d in samples))

print()
print("=" * 78)
failed = 0
for name, ok, detail in CHECKS:
    mark = "PASS" if ok else "FAIL"
    if not ok:
        failed += 1
    suffix = f"  [{detail}]" if detail and not ok else ""
    print(f"  {mark}  {name}{suffix}")
print("=" * 78)
print(f"{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
sys.exit(1 if failed else 0)
