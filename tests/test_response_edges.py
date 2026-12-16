"""Counterexamples and exact small-instance checks on payoff and coverage semantics."""
from fractions import Fraction as F
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from price_groups import response_checks
from verify_breadth import country_intervals


def responses(actions, climate=0, biodiversity=0):
    """Enumerate all tied selections. Row tuples contain (E, B, C)."""
    winners = []
    for row in actions:
        utility = [F(e) + F(climate) * max(0, c - row[0][2]) + F(biodiversity) * b
                   for e, b, c in row]
        winners.append([s for s, u in enumerate(utility) if u == max(utility)])
    return {
        tuple(sum(actions[i][s][k] for i, s in enumerate(selection)) for k in range(3))
        for selection in itertools.product(*winners)
    }


class ResponseExamples(unittest.TestCase):
    def test_isolated_endpoint_failure_hidden_by_merged_interval(self):
        # The middle action is best only at the crossing. It has low biodiversity.
        actions = [[(2, 1, 0), (1, 0, 1), (0, 1, 2)]]
        for rate in [F(1, 2), 1, F(3, 2)]:
            attainable = responses(actions, climate=rate)
            self.assertEqual(min(b for e,b,c in attainable), int(rate != 1))
        e, b, c = np.array(actions, dtype=float).transpose(2,0,1)
        intervals, _ = country_intervals(e, b, c, [(-1, .5, -1)])
        self.assertEqual(intervals[0], [(F(0), None)])
        checks = response_checks(e, b, c, {"E0":-1, "B0":.5, "Bmax":.5, "C0":-1},
                                 0., 1., 0.)
        self.assertFalse(any(row["compliant"] for row in checks))

    def test_coordinate_minima_need_different_witnesses(self):
        actions = [[(2, 0, 0), (0, 2, 0)]]
        feasible = responses(actions, biodiversity=1)
        self.assertEqual(feasible, {(2, 0, 0), (0, 2, 0)})
        self.assertNotIn((0, 0, 0), feasible)

    def test_scoring_units_and_mixed_tolerance(self):
        example = [[(2, 0, 1), (0, 2, 0), (1, 1, 0)]]
        p = responses(example, biodiversity=1)
        scale = 17
        converted = [[(e, scale*b, c) for e,b,c in example[0]]]
        q = responses(converted, biodiversity=F(1,scale))
        self.assertEqual({(e, scale*b, c) for e,b,c in p}, q)
        # Numerical acceptance uses an absolute 1e-8 tolerance below one unit.
        data = np.array([[(0, 0, 0), (0, 1, 0)]], dtype=float)
        margins = []
        for factor in [1,1e-9]:
            e,b,c=data.transpose(2,0,1)
            rows = response_checks(e,b*factor,c,{"E0":0,"B0":0,"Bmax":factor,"C0":0},.05,0,0)
            margins.append(rows[0]["compliant"])
        self.assertEqual(margins, [False, True])

    def test_negative_change_zero_rate_and_threshold_tightening(self):
        # A lower climate score than the reference earns zero climate payment.
        actions = [[(1, 0, 2), (2, 0, -4)]]
        self.assertEqual(responses(actions, climate=0), {(2, 0, -4)})
        self.assertEqual(responses(actions, climate=10**6), {(2, 0, -4)})
        e,b,c=np.array(actions,dtype=float).transpose(2,0,1)
        tests=[]
        for threshold in [-4, -3]:
            tests.append(response_checks(e,b,c,{"E0":0,"B0":0,"Bmax":0,"C0":threshold},0,3,0)[0]["compliant"])
        self.assertEqual(tests,[True,False])

    def test_empty_country_rejects_complete_policy(self):
        # With one country missing a candidate, no Cartesian product is feasible.
        self.assertEqual(list(itertools.product([0,1], [], [0])), [])
        # At a higher ambition the feasible set is empty even for the outer intervals.
        e=np.array([[1.,0.]]); b=np.zeros((1,2)); c=np.array([[0.,2.]])
        intervals,_=country_intervals(e,b,c,[(0.,1.,0.)])
        self.assertEqual(intervals,[[]])

    def test_nominal_exact_guard_can_include_strict_second_best(self):
        near = np.nextafter(1.,0.)
        actions=[[(1., 1, 0),(near,0,0)]]
        self.assertEqual(responses(actions),{(1.,1,0)})
        e,b,c=np.array(actions,dtype=float).transpose(2,0,1)
        result=response_checks(e,b,c,{"E0":0,"B0":.5,"Bmax":.5,"C0":0},0,0,0)
        self.assertEqual(result[0]["B_min"],0)
        self.assertFalse(result[0]["compliant"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
