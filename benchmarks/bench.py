"""Benchmark tables for ncsched-lab.  Run: python3 -m benchmarks.bench"""

import time
from fractions import Fraction

from ncsched.core import (
    CreditReserve,
    GreedyPair,
    ReserveAged,
    ReserveQueue,
    ReserveThree,
    SingleNarrow,
    adaptive_game,
    canonical_episode,
    evaluate_policies,
    offline_optimum,
    repeated_episodes,
    simulate,
)

POLICIES = lambda: [GreedyPair(), ReserveThree(), SingleNarrow(),
                    ReserveAged(1), ReserveAged(2), ReserveQueue(3),
                    ReserveQueue(4), CreditReserve(Fraction(1, 7)),
                    CreditReserve(Fraction(1, 2))]


def fmt_frac(x):
    return f"{x} ({float(x):.4f})" if isinstance(x, Fraction) else str(x)


def table1_canonical():
    print("== 1. Canonical dilemma: two narrow at slot 0, wide at slot 1 ==")
    print("L wide durations OPT(flow,late) OPT-alpha0 greedy reserve single")
    for long_duration in (2, 3):
        for wide in (False, True):
            for durations in [(1, 1), (1, long_duration),
                              (long_duration, long_duration)]:
                arr = canonical_episode(long_duration, wide, durations)
                cells = []
                for policy in (GreedyPair(), ReserveThree(), SingleNarrow()):
                    r = simulate(arr, policy)
                    cells.append(f"{r['flow']}/{r['late']}")
                print(long_duration, int(wide), durations,
                      offline_optimum(arr),
                      offline_optimum(arr, Fraction(0)), *cells)


def table2_enumeration():
    print("\n== 2. Exhaustive arrival sequences, horizon 4 ==")
    for long_duration in (2, 3):
        stats = evaluate_policies(4, long_duration, POLICIES())
        print(f"-- L={long_duration}")
        for name, s in stats.items():
            print(f"  {name:16s} worst={fmt_frac(s['worst_ratio'])} "
                  f"mean={float(s['mean_ratio']):.4f} "
                  f"late_seq={s['late_sequences']}/{s['count']} "
                  f"max_late_frac={s['max_late_fraction']}")


def table3_horizon_growth():
    print("\n== 3. Worst ratio as horizon grows (L=2) ==")
    for horizon in (2, 3, 4, 5):
        stats = evaluate_policies(
            horizon, 2,
            [GreedyPair(), ReserveThree(), ReserveAged(2), ReserveQueue(4)])
        print("H", horizon,
              {k: str(v["worst_ratio"]) for k, v in stats.items()},
              "sequences", stats["greedy-pair"]["count"])


def table4_adaptive_game():
    print("\n== 4. Adaptive adversary: exact minimax ratio ==")
    for horizon in (2, 3, 4):
        for long_duration in (2, 3):
            row = {}
            row["optimal"] = adaptive_game(horizon, long_duration)[0]
            row["optimal-alpha0"] = adaptive_game(
                horizon, long_duration, alpha=Fraction(0))[0]
            row["optimal-alpha1/2"] = adaptive_game(
                horizon, long_duration, alpha=Fraction(1, 2))[0]
            row["no-idle"] = adaptive_game(
                horizon, long_duration, no_idle=True)[0]
            for policy in (GreedyPair(), ReserveThree(), ReserveAged(2),
                           ReserveQueue(4)):
                row[policy.name] = adaptive_game(
                    horizon, long_duration, policy=policy)[0]
            print(f"H={horizon} L={long_duration}",
                  {k: str(v) for k, v in row.items()})


def table5_credit_episodes():
    print("\n== 5. Repeated adversarial episodes, credit reserve (70 eps) ==")
    for alpha in (Fraction(0), Fraction(1, 7), Fraction(1, 5),
                  Fraction(1, 4), Fraction(1, 3), Fraction(1, 2)):
        for long_duration in (2, 3):
            r = repeated_episodes(CreditReserve(alpha), long_duration, 70)
            print(f"alpha={alpha} L={long_duration} pairs={r['pairs']} "
                  f"late_frac={r['late_fraction']} "
                  f"ratio={fmt_frac(r['ratio'])}")
    for policy in (GreedyPair(), ReserveThree(), ReserveAged(2)):
        r = repeated_episodes(policy, 2, 70)
        print(f"{policy.name} L=2 pairs={r['pairs']} "
              f"late_frac={r['late_fraction']} ratio={fmt_frac(r['ratio'])}")


def table6_allowance_granularity():
    print("\n== 6. Allowance granularity: wide jobs needed per late start ==")
    for alpha in (Fraction(1, 7), Fraction(1, 5), Fraction(1, 4),
                  Fraction(1, 3), Fraction(1, 2)):
        on_time_needed = (1 - alpha) / alpha
        print(f"alpha={alpha}: 1 late needs {on_time_needed} on-time wide "
              f"starts first; credit per on-time start = "
              f"{alpha / (1 - alpha)}")


def table7_burst_caps():
    print("\n== 7. Burst cap sensitivity (H=4, L=2) ==")
    variants = [("max1-narrow", dict(max_narrow=1)),
                ("max2-narrow", dict(max_narrow=2)),
                ("max3-narrow", dict(max_narrow=3)),
                ("no-wide", dict(allow_wide=False)),
                ("no-mixed", dict(allow_mixed=False))]
    for label, kw in variants:
        stats = evaluate_policies(
            4, 2, [GreedyPair(), ReserveThree(), ReserveAged(2),
                   ReserveQueue(4)], **kw)
        print(label, {k: (str(v["worst_ratio"]), v["late_sequences"])
                      for k, v in stats.items()},
              "sequences", stats["greedy-pair"]["count"])


def table8_opt_denominator():
    print("\n== 8. OPT denominator: unconstrained vs same-allowance ==")
    for long_duration in (2, 3):
        arr = canonical_episode(long_duration, True,
                                (long_duration, long_duration))
        print(f"L={long_duration} canonical both-long+wide:",
              {str(a): offline_optimum(arr, a)
               for a in (None, Fraction(0), Fraction(1, 2), Fraction(1))})


def main():
    start = time.time()
    table1_canonical()
    table2_enumeration()
    table3_horizon_growth()
    table4_adaptive_game()
    table5_credit_episodes()
    table6_allowance_granularity()
    table7_burst_caps()
    table8_opt_denominator()
    print(f"\ntotal {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
