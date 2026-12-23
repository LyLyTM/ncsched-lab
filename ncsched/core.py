"""Exact finite-horizon reconstruction of non-clairvoyant scheduling
with a long-term late-start allowance for wide jobs.

Only the abstract of arXiv:2612.36838 was read, so the model below is an
explicit reconstruction, not a reproduction of the paper's proof:

* 5 identical processors, discrete slots, no preemption.
* Narrow jobs need 2 processors for 1 slot or a fixed longer duration
  L in {2, 3}; the duration is hidden at release and revealed only by
  whether the job is still running after its first slot.
* Wide jobs need 3 processors for 1 slot.
* Flow time of a job is completion slot minus release slot; total flow
  equals the sum over slots of the number of released, unfinished jobs.
* A wide job is "late" if it starts after its release slot.  The delay
  allowance alpha bounds late wide starts by alpha * (wide jobs).
* Offline optimum (OPT) knows every duration and arrival in advance.
  Unless stated otherwise OPT is unconstrained (the stronger benchmark)
  while the online scheduler must respect the allowance.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product

PROCESSORS = 5
WIDTH = {"N": 2, "W": 3}


# ---------------------------------------------------------------- offline

@lru_cache(maxsize=None)
def offline_optimum(arrivals, alpha=None):
    """Exact offline optimum by DP over (remaining arrivals, queues,
    running, late).  Sharing subproblems by arrival suffix makes
    whole-horizon enumeration feasible.

    arrivals: tuple of slots; each slot a tuple of (kind, duration).
    Returns (total_flow, late_wide_starts) minimising flow first and
    late starts second, or None if the allowance alpha (a Fraction)
    cannot be met.  Queued narrow jobs keep their (offline-known)
    durations, and the DP may start any subset that fits.
    """
    return _offline_dp(arrivals, (), 0, 0, (), 0, 0, alpha)


@lru_cache(maxsize=None)
def _offline_dp(suffix, queue_n, q_w_fresh, q_w_old, running, late,
                wide_total, alpha):
    if suffix:
        add_n = tuple(sorted(d for k, d in suffix[0] if k == "N"))
        add_w = sum(1 for k, d in suffix[0] if k == "W")
        queue_n = tuple(sorted(queue_n + add_n))
        q_w_fresh += add_w
        if alpha is not None:
            wide_total += add_w
        rest = suffix[1:]
    else:
        rest = ()
    if not suffix and not queue_n and q_w_fresh == 0 and \
            q_w_old == 0 and not running:
        if alpha is not None and Fraction(late) > alpha * wide_total:
            return None
        return (0, late)
    present = len(queue_n) + q_w_fresh + q_w_old + len(running)
    free = PROCESSORS - sum(w for w, _ in running)
    best = None
    n_idx = range(len(queue_n))
    for r in range(len(queue_n) + 1):
        for start_idx in combinations(n_idx, r):
            used_n = 2 * r
            if used_n > free:
                continue
            rest_n = tuple(queue_n[i] for i in n_idx if i not in start_idx)
            started_n = tuple(queue_n[i] for i in start_idx)
            for b_old in range(min(q_w_old, (free - used_n) // 3) + 1):
                for b_fresh in range(
                        min(q_w_fresh, (free - used_n - 3 * b_old) // 3) + 1):
                    if not suffix:
                        # no future arrivals: idling while a queued job
                        # fits is never useful and would loop forever
                        leftover = free - used_n - 3 * (b_old + b_fresh)
                        wide_left = (q_w_old - b_old) + (q_w_fresh - b_fresh)
                        if (rest_n and leftover >= 2) or \
                                (wide_left and leftover >= 3):
                            continue
                    new_running = [(w, rem - 1) for w, rem in running
                                   if rem - 1 > 0]
                    for d in started_n:
                        if d - 1 > 0:
                            new_running.append((2, d - 1))
                    sub = _offline_dp(
                        rest, rest_n, 0,
                        q_w_old - b_old + (q_w_fresh - b_fresh),
                        tuple(sorted(new_running)), late + b_old,
                        wide_total, alpha)
                    if sub is None:
                        continue
                    cand = (present + sub[0], sub[1])
                    if best is None or cand < best:
                        best = cand
    return best


def offline_bruteforce(arrivals, alpha=None):
    """Independent oracle: recursion over individual distinguishable jobs.

    State is a frozenset-like tuple of job records
    (kind, release, duration, state, remaining) with state in
    {future, queued, running, done}; every subset of queued jobs that
    fits may start.  Used only to cross-check offline_optimum on tiny
    instances.
    """
    jobs0 = []
    for t, slot in enumerate(arrivals):
        for kind, dur in slot:
            jobs0.append((kind, t, dur, "future", 0))
    jobs0 = tuple(jobs0)
    max_slot = len(arrivals) + 30

    @lru_cache(maxsize=None)
    def dp(t, jobs, late, wide_total):
        jobs = tuple(
            (k, r, d, "queued" if s == "future" and r == t else s, rem)
            for k, r, d, s, rem in jobs)
        wide_total = sum(1 for k, r, d, s, rem in jobs
                         if k == "W" and r <= t)
        if all(s == "done" for _, _, _, s, _ in jobs):
            if alpha is not None and Fraction(late) > alpha * wide_total:
                return None
            return (0, late)
        if t > max_slot:
            return None
        present = sum(1 for _, r, _, s, _ in jobs
                      if s in ("queued", "running"))
        free = PROCESSORS - sum(WIDTH[k] for k, _, _, s, _ in jobs
                                if s == "running")
        queued = [i for i, j in enumerate(jobs) if j[3] == "queued"]
        best = None
        for r in range(len(queued) + 1):
            for start in combinations(queued, r):
                if sum(WIDTH[jobs[i][0]] for i in start) > free:
                    continue
                new_jobs = []
                add_late = 0
                for i, (k, rel, d, s, rem) in enumerate(jobs):
                    if i in start:
                        if k == "W" and rel < t:
                            add_late += 1
                        if d - 1 > 0:
                            new_jobs.append((k, rel, d, "running", d - 1))
                        else:
                            new_jobs.append((k, rel, d, "done", 0))
                    elif s == "running":
                        if rem - 1 > 0:
                            new_jobs.append((k, rel, d, "running", rem - 1))
                        else:
                            new_jobs.append((k, rel, d, "done", 0))
                    else:
                        new_jobs.append((k, rel, d, s, rem))
                sub = dp(t + 1, tuple(new_jobs), late + add_late, wide_total)
                if sub is None:
                    continue
                cand = (present + sub[0], sub[1])
                if best is None or cand < best:
                    best = cand
        return best

    return dp(0, jobs0, 0, 0)


# ---------------------------------------------------------------- policies

class Policy:
    name = "policy"

    def reset(self):
        pass

    def decide(self, state):
        """Return (start_narrow, start_wide_old, start_wide_fresh)."""
        raise NotImplementedError

    def on_wide_start(self, late):
        pass


def _fill_wide_first(state, max_narrow=None, reserve=0):
    free = state["free"]
    b_old = min(state["q_w_old"], free // 3)
    free -= 3 * b_old
    b_fresh = min(state["q_w_fresh"], free // 3)
    free -= 3 * b_fresh
    cap = free // 2
    if max_narrow is not None:
        cap = min(cap, max_narrow)
    a = min(state["q_n"], cap)
    while a > 0 and free - 2 * a < reserve and state["q_w_old"] + \
            state["q_w_fresh"] == 0:
        # keep `reserve` processors free for a possible wide job,
        # unless a wide job is already queued (handled above)
        a -= 1
    return a, b_old, b_fresh


class GreedyPair(Policy):
    """Start wide jobs first, then fill every free pair with narrow jobs."""
    name = "greedy-pair"

    def decide(self, state):
        return _fill_wide_first(state)


class ReserveThree(Policy):
    """Never let narrow starts drop free processors below 3 while no
    wide job is queued: a wide job arriving next slot can always start
    on time.  The first narrow job may still start if 5 are free
    (5-2=3); a second concurrent narrow start is what gets blocked."""
    name = "reserve-3"

    def decide(self, state):
        return _fill_wide_first(state, reserve=3)


class SingleNarrow(Policy):
    """Start at most one narrow job per slot (wide jobs unrestricted)."""
    name = "single-narrow"

    def decide(self, state):
        return _fill_wide_first(state, max_narrow=1)


class ReserveAged(Policy):
    """Reserve-3, but a narrow job that has waited `age` slots may
    break the reserve (starvation guard)."""
    name = "reserve-aged"

    def __init__(self, age=2):
        self.age = age
        self.name = f"reserve-aged{age}"

    def decide(self, state):
        if state["oldest_narrow_age"] >= self.age:
            return _fill_wide_first(state)
        return _fill_wide_first(state, reserve=3)


class ReserveQueue(Policy):
    """Reserve-3, but break the reserve once at least `threshold`
    narrow jobs are queued (queue-pressure guard)."""

    def __init__(self, threshold=4):
        self.threshold = threshold
        self.name = f"reserve-q{threshold}"

    def decide(self, state):
        if state["q_n"] >= self.threshold:
            return _fill_wide_first(state)
        return _fill_wide_first(state, reserve=3)


class CreditReserve(Policy):
    """Reserve-credit scheduler in the spirit of the abstract.

    Starting a second narrow job while no wide job is queued is the
    potentially blocking pair: it costs 1 credit, paid in advance.
    Each on-time wide start earns alpha/(1-alpha) credit, so one late
    wide start is affordable per (1-alpha)/alpha on-time starts and
    the long-run late fraction stays within alpha.  alpha = 0 never
    pairs; the first narrow job and wide jobs are never blocked.
    """

    def __init__(self, alpha):
        self.alpha = Fraction(alpha)
        self.name = f"credit-{self.alpha}"
        self.credit = Fraction(0)

    def reset(self):
        self.credit = Fraction(0)

    def on_wide_start(self, late):
        if not late and self.alpha < 1:
            self.credit += self.alpha / (1 - self.alpha)

    def decide(self, state):
        free = state["free"]
        b_old = min(state["q_w_old"], free // 3)
        free -= 3 * b_old
        b_fresh = min(state["q_w_fresh"], free // 3)
        free -= 3 * b_fresh
        a = min(state["q_n"], free // 2)
        running_narrow = state["running_narrow"]
        wide_queued = state["q_w_old"] + state["q_w_fresh"] > 0
        # A pair is formed when this slot's starts bring the number of
        # concurrently running narrow jobs to 2 with no wide queued.
        if not wide_queued and running_narrow + a >= 2 and a >= 1:
            if self.credit >= 1:
                self.credit -= 1
            else:
                a = max(0, 1 - running_narrow)
        return a, b_old, b_fresh


# ---------------------------------------------------------------- simulator

def simulate(arrivals, policy):
    """Run a deterministic online policy on a fixed arrival sequence.

    The policy sees queue counts, ages and running jobs only; narrow
    durations are not exposed.  Returns dict with total flow, late and
    total wide starts, per-slot trace of starts, and idle processors
    summed over slots where work was queued.
    """
    policy.reset()
    horizon = len(arrivals)
    queue_n = []          # release slots, FIFO
    queue_w = []          # release slots, FIFO
    running = []          # [kind, remaining]
    flow = 0
    late = 0
    wide_total = 0
    idle_with_queue = 0
    trace = []
    t = 0
    # durations of queued narrow jobs, FIFO, hidden from the policy
    hidden_n = []
    while True:
        if t < horizon:
            for kind, dur in arrivals[t]:
                if kind == "N":
                    queue_n.append(t)
                    hidden_n.append(dur)
                else:
                    queue_w.append(t)
                    wide_total += 1
        if not queue_n and not queue_w and not running and t >= horizon:
            break
        present = len(queue_n) + len(queue_w) + len(running)
        flow += present
        free = PROCESSORS - sum(WIDTH[k] for k, _ in running)
        q_w_old = sum(1 for r in queue_w if r < t)
        q_w_fresh = len(queue_w) - q_w_old
        state = {
            "t": t,
            "free": free,
            "q_n": len(queue_n),
            "q_w_old": q_w_old,
            "q_w_fresh": q_w_fresh,
            "running_narrow": sum(1 for k, _ in running if k == "N"),
            "running_wide": sum(1 for k, _ in running if k == "W"),
            "oldest_narrow_age": (t - queue_n[0]) if queue_n else 0,
            "late_so_far": late,
            "wide_so_far": wide_total,
        }
        a, b_old, b_fresh = policy.decide(state)
        assert 0 <= a <= len(queue_n)
        assert 0 <= b_old <= q_w_old and 0 <= b_fresh <= q_w_fresh
        assert 2 * a + 3 * (b_old + b_fresh) <= free
        used = PROCESSORS - free + 2 * a + 3 * (b_old + b_fresh)
        if (len(queue_n) - a) + (len(queue_w) - b_old - b_fresh) > 0:
            idle_with_queue += PROCESSORS - used
        trace.append((t, a, b_old, b_fresh))
        # start wide jobs: old first for b_old, fresh for b_fresh
        old_idx = [i for i, r in enumerate(queue_w) if r < t][:b_old]
        fresh_idx = [i for i, r in enumerate(queue_w) if r == t][:b_fresh]
        for i in sorted(old_idx + fresh_idx, reverse=True):
            rel = queue_w.pop(i)
            is_late = rel < t
            late += 1 if is_late else 0
            policy.on_wide_start(is_late)
            running.append(["W", 1])
        for _ in range(a):
            queue_n.pop(0)
            dur = hidden_n.pop(0)
            running.append(["N", dur])
        # advance one slot
        running = [[k, rem - 1] for k, rem in running if rem - 1 > 0]
        t += 1
        if t > horizon + 100:
            raise RuntimeError("simulation did not drain")
    return {
        "flow": flow,
        "late": late,
        "wide_total": wide_total,
        "idle_with_queue": idle_with_queue,
        "trace": trace,
        "slots": t,
    }


# ---------------------------------------------------------------- episodes

def canonical_episode(long_duration, wide_next, durations):
    """Two narrow jobs at slot 0; optionally one wide job at slot 1."""
    slot0 = tuple(("N", d) for d in durations)
    slot1 = (("W", 1),) if wide_next else ()
    return (slot0, slot1)


def repeated_episodes(policy, long_duration, episodes):
    """Adversarial repeated dilemma, episodes separated by draining.

    In each episode two narrow jobs arrive; the adversary, seeing
    whether the policy starts both at slot 0, then chooses the branch:
    pair -> both long and a wide job next slot (the wide job is late);
    single/idle -> both short and a wide job next slot (on time if the
    reserve was kept).  Policy state (credit) carries across episodes.
    Returns totals and the ratio against per-episode offline optima.
    """
    policy.reset()
    total_flow = 0
    total_opt = 0
    total_late = 0
    total_wide = 0
    pairs = 0
    for _ in range(episodes):
        # probe the slot-0 decision; restore carried credit afterwards
        # so a pair is paid for once, in the real episode
        saved_credit = getattr(policy, "credit", None)
        probe = simulate(canonical_episode(long_duration, False,
                                           (1, 1)), _Probe(policy))
        if saved_credit is not None:
            policy.credit = saved_credit
        paired = probe["trace"][0][1] >= 2
        if paired:
            pairs += 1
            arrivals = canonical_episode(
                long_duration, True, (long_duration, long_duration))
        else:
            arrivals = canonical_episode(long_duration, True, (1, 1))
        result = simulate(arrivals, _Carry(policy))
        total_flow += result["flow"]
        total_late += result["late"]
        total_wide += result["wide_total"]
        total_opt += offline_optimum(arrivals)[0]
    return {
        "flow": total_flow,
        "opt": total_opt,
        "ratio": Fraction(total_flow, total_opt),
        "late": total_late,
        "wide_total": total_wide,
        "late_fraction": Fraction(total_late, total_wide),
        "pairs": pairs,
        "episodes": episodes,
    }


class _Probe(Policy):
    """Wrap a policy without mutating its carried state."""

    def __init__(self, inner):
        self.inner = inner
        self._saved = getattr(inner, "credit", None)

    def decide(self, state):
        return self.inner.decide(state)

    def on_wide_start(self, late):
        pass


class _Carry(Policy):
    """Wrap a policy so simulate()'s reset does not clear carried state,
    while credit spending in decide() is kept exactly once.

    The probe already called decide() once at slot 0, which may have
    spent credit; restore the pre-probe credit before the real run so
    the spend happens in the real episode only.
    """

    def __init__(self, inner):
        self.inner = inner

    def decide(self, state):
        return self.inner.decide(state)

    def on_wide_start(self, late):
        self.inner.on_wide_start(late)


# ---------------------------------------------------------------- enumeration

def arrival_options(long_duration, max_narrow=2, allow_wide=True,
                    allow_mixed=True):
    """All arrival multisets for one slot under a burst cap."""
    options = [()]
    for d in (1, long_duration):
        options.append((("N", d),))
    if max_narrow >= 2:
        for d1 in (1, long_duration):
            for d2 in (1, long_duration):
                if d1 <= d2:
                    options.append((("N", d1), ("N", d2)))
    if max_narrow >= 3:
        for ds in product((1, long_duration), repeat=3):
            if list(ds) == sorted(ds):
                options.append(tuple(("N", d) for d in ds))
    if allow_wide:
        options.append((("W", 1),))
        if allow_mixed:
            for d in (1, long_duration):
                options.append((("N", d), ("W", 1)))
    # deduplicate, keep order
    seen = set()
    out = []
    for o in options:
        if o not in seen:
            seen.add(o)
            out.append(o)
    return out


def enumerate_sequences(horizon, long_duration, **kw):
    options = arrival_options(long_duration, **kw)
    return product(options, repeat=horizon)


def evaluate_policies(horizon, long_duration, policies, **kw):
    """Worst ratio / late behaviour of each policy over every arrival
    sequence of the given horizon under the burst cap."""
    stats = {p.name: {"worst_ratio": Fraction(0), "worst_seq": None,
                      "ratio_sum": Fraction(0), "count": 0,
                      "late_sequences": 0, "max_late_fraction": Fraction(0),
                      "flow_sum": 0, "opt_sum": 0}
             for p in policies}
    for arrivals in enumerate_sequences(horizon, long_duration, **kw):
        opt_flow, _ = offline_optimum(arrivals)
        if opt_flow == 0:
            continue
        for policy in policies:
            result = simulate(arrivals, policy)
            ratio = Fraction(result["flow"], opt_flow)
            s = stats[policy.name]
            s["count"] += 1
            s["ratio_sum"] += ratio
            s["flow_sum"] += result["flow"]
            s["opt_sum"] += opt_flow
            if ratio > s["worst_ratio"]:
                s["worst_ratio"] = ratio
                s["worst_seq"] = arrivals
            if result["late"] > 0:
                s["late_sequences"] += 1
                frac = Fraction(result["late"], result["wide_total"])
                s["max_late_fraction"] = max(s["max_late_fraction"], frac)
    for s in stats.values():
        s["mean_ratio"] = s["ratio_sum"] / s["count"] if s["count"] else None
    return stats


# ---------------------------------------------------------------- adaptive game

def adaptive_game(horizon, long_duration, alpha=None, policy=None,
                  no_idle=False, allow_mixed=False):
    """Exact minimax ratio against an adaptive adversary.

    Each slot the adversary first chooses arrivals (burst cap: at most
    two narrow, or one wide, optionally one narrow + one wide), then
    the scheduler chooses starts, then the adversary reveals whether
    each narrow job started this slot finishes (duration 1) or
    continues (duration L).  After `horizon` arrival slots the system
    drains.  The leaf payoff is ALG flow / unconstrained OPT flow of
    the realised sequence; if alpha is given, leaves violating the
    late allowance are infeasible for the scheduler (value None =
    adversary can force a violation).  With `policy` given, scheduler
    moves are fixed by that policy (worst case of a concrete policy);
    otherwise the scheduler plays optimally.  `no_idle` forbids
    leaving a queued job unstarted while it fits in free processors.
    Returns (value, states) where value is a Fraction or None.
    """
    options = [(), (("N", None),), (("N", None), ("N", None)),
               (("W", 1),)]
    if allow_mixed:
        options.append((("N", None), ("W", 1)))
    states = [0]

    # history: tuple of (release, kind, duration-or-None) for every job
    # queue_n: tuple of history indices; queue_w: tuple of (index, release)
    # running: tuple of (kind, remaining) with known remaining
    @lru_cache(maxsize=None)
    def adversary_node(t, queue_n, queue_w, running, history,
                       alg_flow, late, wide_total):
        states[0] += 1
        if t >= horizon:
            if not queue_n and not queue_w and not running:
                if alpha is not None and wide_total > 0 and \
                        Fraction(late) > alpha * wide_total:
                    return None
                arrivals = [[] for _ in range(horizon)]
                for rel, kind, dur in history:
                    arrivals[rel].append((kind, dur))
                opt_flow, _ = offline_optimum(
                    tuple(tuple(s) for s in arrivals))
                if opt_flow == 0:
                    return Fraction(1)
                return Fraction(alg_flow, opt_flow)
            return scheduler_node(t, queue_n, queue_w, running, history,
                                  alg_flow, late, wide_total)
        worst = Fraction(0)
        for option in options:
            qn = list(queue_n)
            qw = list(queue_w)
            hist = list(history)
            wt = wide_total
            for kind, dur in option:
                idx = len(hist)
                hist.append((t, kind, dur))
                if kind == "N":
                    qn.append(idx)
                else:
                    qw.append((idx, t))
                    wt += 1
            value = scheduler_node(t, tuple(qn), tuple(qw), running,
                                   tuple(hist), alg_flow, late, wt)
            if value is None:
                return None
            worst = max(worst, value)
        return worst

    @lru_cache(maxsize=None)
    def scheduler_node(t, queue_n, queue_w, running, history,
                       alg_flow, late, wide_total):
        states[0] += 1
        present = len(queue_n) + len(queue_w) + len(running)
        free = PROCESSORS - sum(WIDTH[k] for k, _ in running)
        q_w_old = sum(1 for _, rel in queue_w if rel < t)
        q_w_fresh = len(queue_w) - q_w_old
        actions = []
        for a in range(min(len(queue_n), free // 2) + 1):
            for b_old in range(min(q_w_old, (free - 2 * a) // 3) + 1):
                for b_fresh in range(
                        min(q_w_fresh, (free - 2 * a - 3 * b_old) // 3) + 1):
                    actions.append((a, b_old, b_fresh))
        if no_idle or t >= horizon:
            # in the drain phase idling while a job fits only loops
            maximal = []
            for a, b_old, b_fresh in actions:
                leftover_free = free - 2 * a - 3 * (b_old + b_fresh)
                can_n = a < len(queue_n) and leftover_free >= 2
                can_w = b_old + b_fresh < len(queue_w) and leftover_free >= 3
                if not can_n and not can_w:
                    maximal.append((a, b_old, b_fresh))
            actions = maximal
        if policy is not None:
            state = {
                "t": t, "free": free, "q_n": len(queue_n),
                "q_w_old": q_w_old, "q_w_fresh": q_w_fresh,
                "running_narrow": sum(1 for k, _ in running if k == "N"),
                "running_wide": sum(1 for k, _ in running if k == "W"),
                "oldest_narrow_age": 0,
                "late_so_far": late, "wide_so_far": wide_total,
            }
            # oldest narrow age from history
            if queue_n:
                state["oldest_narrow_age"] = t - history[queue_n[0]][0]
            actions = [policy.decide(state)]
        best = None
        for a, b_old, b_fresh in actions:
            value = reveal_node(t, queue_n, queue_w, running, history,
                                alg_flow + present, late, wide_total,
                                a, b_old, b_fresh)
            if value is not None and (best is None or value < best):
                best = value
        return best

    @lru_cache(maxsize=None)
    def reveal_node(t, queue_n, queue_w, running, history,
                    alg_flow, late, wide_total, a, b_old, b_fresh):
        states[0] += 1
        started_n = queue_n[:a]
        rest_n = queue_n[a:]
        old = [qw for qw in queue_w if qw[1] < t]
        fresh = [qw for qw in queue_w if qw[1] == t]
        rest_w = tuple(old[b_old:] + fresh[b_fresh:])
        new_late = late + b_old
        base_running = tuple((k, rem - 1) for k, rem in running
                             if rem - 1 > 0)
        worst = Fraction(0)
        # adversary reveals finish/continue for each started narrow job
        for mask in range(1 << a):
            hist = list(history)
            new_running = list(base_running)
            for i, idx in enumerate(started_n):
                rel, kind, _ = hist[idx]
                if mask & (1 << i):
                    hist[idx] = (rel, kind, long_duration)
                    if long_duration - 1 > 0:
                        new_running.append(("N", long_duration - 1))
                else:
                    hist[idx] = (rel, kind, 1)
            value = adversary_node(t + 1, rest_n, rest_w,
                                   tuple(sorted(new_running)),
                                   tuple(hist), alg_flow, new_late,
                                   wide_total)
            if value is None:
                return None
            worst = max(worst, value)
        return worst

    if policy is not None:
        policy.reset()
    value = adversary_node(0, (), (), (), (), 0, 0, 0)
    return value, states[0]
