import unittest
from fractions import Fraction

from ncsched.core import (
    CreditReserve,
    GreedyPair,
    ReserveAged,
    ReserveQueue,
    ReserveThree,
    SingleNarrow,
    adaptive_game,
    arrival_options,
    canonical_episode,
    enumerate_sequences,
    evaluate_policies,
    offline_bruteforce,
    offline_optimum,
    repeated_episodes,
    simulate,
)


class OfflineTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(offline_optimum(((), ())), (0, 0))

    def test_single_wide(self):
        self.assertEqual(offline_optimum(((("W", 1),),)), (1, 0))

    def test_gap_slot_not_terminal(self):
        # regression: an empty slot before later arrivals is not the end
        arr = ((("N", 1),), (), (("N", 2), ("N", 2)))
        self.assertEqual(offline_optimum(arr), (5, 0))

    def test_canonical_pair_long_wide_l2(self):
        arr = canonical_episode(2, True, (2, 2))
        self.assertEqual(offline_optimum(arr), (6, 1))
        self.assertEqual(offline_optimum(arr, Fraction(0)), (7, 0))
        self.assertEqual(offline_optimum(arr, Fraction(1)), (6, 1))

    def test_canonical_pair_long_wide_l3_opt_avoids_late(self):
        arr = canonical_episode(3, True, (3, 3))
        self.assertEqual(offline_optimum(arr), (9, 0))

    def test_dp_matches_bruteforce_h3(self):
        # deterministic stride sample: the brute-force oracle is slow
        for i, arrivals in enumerate(enumerate_sequences(3, 2)):
            if i % 13:
                continue
            self.assertEqual(offline_optimum(arrivals),
                             offline_bruteforce(arrivals))

    def test_dp_matches_bruteforce_alpha(self):
        for i, arrivals in enumerate(enumerate_sequences(3, 3)):
            if i % 29:
                continue
            for alpha in (Fraction(0), Fraction(1, 2)):
                self.assertEqual(offline_optimum(arrivals, alpha),
                                 offline_bruteforce(arrivals, alpha))

    def test_alpha_infeasible_never_for_wide_only(self):
        # a lone wide job can always start on time
        self.assertEqual(
            offline_optimum(((("W", 1),),), Fraction(0)), (1, 0))


class PolicyTests(unittest.TestCase):
    def test_greedy_canonical_late(self):
        arr = canonical_episode(2, True, (2, 2))
        result = simulate(arr, GreedyPair())
        self.assertEqual((result["flow"], result["late"]), (6, 1))

    def test_reserve_canonical_on_time_but_costly(self):
        arr = canonical_episode(2, True, (2, 2))
        result = simulate(arr, ReserveThree())
        self.assertEqual((result["flow"], result["late"]), (7, 0))

    def test_reserve_never_late_enumeration(self):
        stats = evaluate_policies(3, 3, [ReserveThree()])
        self.assertEqual(stats["reserve-3"]["late_sequences"], 0)

    def test_single_narrow_l3_can_still_block_wide(self):
        stats = evaluate_policies(3, 3, [SingleNarrow()])
        self.assertGreater(stats["single-narrow"]["late_sequences"], 0)

    def test_greedy_worst_ratio_h4_l2(self):
        stats = evaluate_policies(4, 2, [GreedyPair()])
        self.assertEqual(stats["greedy-pair"]["worst_ratio"],
                         Fraction(11, 9))

    def test_reserve_worst_ratio_grows_with_horizon(self):
        stats3 = evaluate_policies(3, 2, [ReserveThree()])
        stats4 = evaluate_policies(4, 2, [ReserveThree()])
        self.assertEqual(stats3["reserve-3"]["worst_ratio"], Fraction(5, 2))
        self.assertEqual(stats4["reserve-3"]["worst_ratio"], Fraction(3))

    def test_aged_guard_improves_worst_ratio(self):
        stats = evaluate_policies(4, 2, [ReserveAged(2), ReserveQueue(4)])
        self.assertEqual(stats["reserve-aged2"]["worst_ratio"],
                         Fraction(9, 4))
        self.assertEqual(stats["reserve-q4"]["worst_ratio"], Fraction(5, 2))

    def test_credit_alpha_zero_never_pairs(self):
        result = repeated_episodes(CreditReserve(Fraction(0)), 2, 70)
        self.assertEqual(result["pairs"], 0)
        self.assertEqual(result["ratio"], Fraction(4, 3))
        self.assertEqual(result["late"], 0)

    def test_credit_one_seventh_exact_allowance(self):
        result = repeated_episodes(CreditReserve(Fraction(1, 7)), 2, 70)
        self.assertEqual(result["pairs"], 10)
        self.assertEqual(result["late_fraction"], Fraction(1, 7))
        self.assertEqual(result["ratio"], Fraction(5, 4))

    def test_credit_one_fifth_l3(self):
        result = repeated_episodes(CreditReserve(Fraction(1, 5)), 3, 70)
        self.assertEqual(result["late_fraction"], Fraction(1, 5))
        self.assertEqual(result["ratio"], Fraction(25, 21))

    def test_credit_never_exceeds_allowance(self):
        for alpha in (Fraction(1, 7), Fraction(1, 5), Fraction(1, 4),
                      Fraction(1, 3), Fraction(1, 2)):
            for long_duration in (2, 3):
                result = repeated_episodes(
                    CreditReserve(alpha), long_duration, 70)
                self.assertLessEqual(result["late_fraction"], alpha)


class GameTests(unittest.TestCase):
    def test_optimal_online_unconstrained_h3(self):
        self.assertEqual(adaptive_game(3, 2)[0], Fraction(8, 7))
        self.assertEqual(adaptive_game(3, 3)[0], Fraction(5, 4))

    def test_greedy_is_optimal_unconstrained_h3(self):
        for long_duration in (2, 3):
            self.assertEqual(
                adaptive_game(3, long_duration, policy=GreedyPair())[0],
                adaptive_game(3, long_duration)[0])

    def test_no_idle_is_optimal_unconstrained_h3(self):
        for long_duration in (2, 3):
            self.assertEqual(
                adaptive_game(3, long_duration, no_idle=True)[0],
                adaptive_game(3, long_duration)[0])

    def test_zero_allowance_cost_h3(self):
        self.assertEqual(
            adaptive_game(3, 2, alpha=Fraction(0))[0], Fraction(11, 6))
        self.assertEqual(
            adaptive_game(3, 3, alpha=Fraction(0))[0], Fraction(11, 6))

    def test_half_allowance_equals_zero_finite_horizon(self):
        # one forced late wide job out of one already breaks alpha=1/2
        self.assertEqual(
            adaptive_game(3, 2, alpha=Fraction(1, 2))[0],
            adaptive_game(3, 2, alpha=Fraction(0))[0])

    def test_arrival_options_burst_cap(self):
        self.assertEqual(len(arrival_options(2)), 9)
        self.assertEqual(len(arrival_options(2, max_narrow=1)), 6)


if __name__ == "__main__":
    unittest.main()
