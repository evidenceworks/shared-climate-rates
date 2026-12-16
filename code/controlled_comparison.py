"""Recompute controlled two-rate comparisons on the unmodified source matrix."""
import argparse
import csv
import hashlib
import itertools
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import architecture_accounts as aa

PAIR_NAMES = ("low_mid", "low_high", "mid_high")
REGIMES = ("free", "cee_higher", "cee_lower", "fixed_membership_status", "free_fixed_status")
TARGETS = ("original", "guaranteed_anchor", "canonical_band", "same_allocation")
OBJECTIVES = {"canonical_E": ("E", 1), "floor_E": ("Emin", 1), "min_transfer": ("transfer", -1)}
LIMITS = ("minimum_K", "exact_19", "at_most_19")


def dump(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def candidate_menu(database, out):
    _, data = aa.load(database)
    national = defaultdict(set)
    for filename in ("certificates/price_groups.csv", "certificates/policies.csv",
                     "certificates/safeguard_frontier_policies.csv", "data/fixed_groups/fixed_group_policies.csv"):
        for r in aa.read_csv(aa.ROOT / filename):
            if filename == "certificates/policies.csv" and (r["climate"], r["bio"]) != ("positive", "level"):
                continue
            national[r["country"]].add(float(r["beta_B"]))
    policies = [r for r in aa.policy_rows() if r["architecture"] in ("free_q2", "fixed_q2")]
    rates = sorted({r["lambda_climate"] for r in policies})
    assert len(rates) == 3
    anchor = {r["country"]: r for r in policies if r["architecture"] == "fixed_q2"}
    rows, attempts = [], []
    for country, d in sorted(data.items()):
        positives = sorted(b for b in national[country] if b > 0)
        beta_menu = set(positives) | {0.0, positives[0] / 2, positives[-1] * 2}
        beta_menu.update(math.sqrt(a*b) for a,b in zip(positives, positives[1:]))
        thresholds = [d["E0"], d["Btarget"], d["C0"]]
        for rate in rates:
            ntotal = nfeasible = 0
            for b in sorted(beta_menu):
                ntotal += 1
                _, _, utility, guard = aa.utilities(d, rate, b)
                admissible = (utility.max(axis=1)[:, None] - utility <=
                              (1e-4*d["scale"] + 2*guard)[:, None])
                minima = [aa.total(np.where(admissible, d[k], np.inf).min(axis=1)) for k in ("E", "B", "C")]
                if any(v < t - 1e-8 * max(1, abs(t)) for v,t in zip(minima, thresholds)):
                    continue
                nfeasible += 1
                a, _ = aa.canonical(d, rate, b)
                rows.append(dict(id=len(rows), country=country, cee=int(d["CEE11"]), rate=rate,
                                 beta=b, positive=int(b>0), E=a["E_canonical"], B=a["B_canonical"],
                                 C=a["C20_canonical"], transfer=a["net_transfer"], Emax=a["unassisted_E_max"],
                                 Emin=minima[0], Bmin=minima[1], Cmin=minima[2],
                                 assignment=a["canonical_assignment_sha256"]))
            attempts.append(dict(country=country, rate=rate, attempted=ntotal, feasible=nfeasible))
    amap = {r["country"]: r for r in rows if (r["rate"], r["beta"]) ==
            (anchor[r["country"]]["lambda_climate"], anchor[r["country"]]["beta_B"])}
    assert len(amap) == 23
    for r in rows:
        a = amap[r["country"]]
        r["anchor_rate"] = a["rate"]
        r["anchor_positive"] = a["positive"]
        r["anchor_id"] = a["id"]
        r["guaranteed_anchor"] = int(all(r[k] >= a[k] - 1e-8*max(1, abs(a[k])) for k in ("Bmin","Cmin")))
        r["canonical_band"] = int(all(abs(r[k]-a[k]) <= 1e-10*max(1,abs(a[k])) for k in ("B","C")))
        r["same_allocation"] = int(r["assignment"] == a["assignment"])
    dump(out / "candidate_accounts.csv", rows)
    dump(out / "menu_coverage.csv", attempts)
    return rows, rates


def filtered(candidates, pair, regime, target):
    choices = defaultdict(list)
    for r in candidates:
        if r["rate"] not in pair or (target != "original" and not r[target]):
            continue
        if regime in ("cee_higher", "cee_lower", "fixed_membership_status"):
            higher_in_cee = regime != "cee_lower"
            if r["rate"] != pair[int(bool(r["cee"]) == higher_in_cee)]:
                continue
        if regime in ("fixed_membership_status", "free_fixed_status") and r["positive"] != r["anchor_positive"]:
            continue
        choices[r["country"]].append(r)
    return choices


def dynamic(choices, countries, pair, objective):
    """Retain the best additive objective for each used-rate mask and K."""
    field, direction = OBJECTIVES[objective]
    layer = {(0,0): (0.0, ())}
    for country in countries:
        new = {}
        for (k, mask), (value, path) in layer.items():
            for r in choices[country]:
                key = (k + r["positive"], mask | (1 << pair.index(r["rate"])))
                new_value = value + direction*r[field]
                if key not in new or new_value > new[key][0]:
                    new[key] = (new_value, path + (r["id"],))
        layer = new
    return {k: state for (k,mask),state in layer.items() if mask == 3}


def summarize(candidates, rates, out):
    countries = sorted({r["country"] for r in candidates})
    sums, policies = [], []
    for pair_name, pair in zip(PAIR_NAMES, itertools.combinations(rates, 2)):
        for regime, target in itertools.product(REGIMES, TARGETS):
            if regime in ("fixed_membership_status","free_fixed_status") and pair_name != "low_mid":
                continue
            choices = filtered(candidates, pair, regime, target)
            missing = "|".join(c for c in countries if not choices[c])
            for obj in OBJECTIVES:
                states = dynamic(choices, countries, pair, obj)
                for limit in LIMITS:
                    allowed = list(states)
                    if allowed and limit == "minimum_K":
                        allowed = [min(allowed)]
                    if limit == "exact_19":
                        allowed = [k for k in allowed if k == 19]
                    if limit == "at_most_19":
                        allowed = [k for k in allowed if k <= 19]
                    rec = dict(test_id=len(sums), pair=pair_name, lower=pair[0], upper=pair[1], regime=regime,
                               target=target, objective=obj, limit=limit, missing_countries=missing,
                               status="feasible" if allowed else "no_menu_policy", Kmin=min(states,default=None),
                               K=None, E=None, Emin=None, C=None, transfer=None, resource_cost=None, n_anchor_rates_changed=None,
                               n_anchor_status_changed=None, n_anchor_allocations_changed=None)
                    if allowed:
                        k = max(allowed, key=lambda x: states[x][0])
                        rr = [candidates[i] for i in states[k][1]]
                        rec.update(K=k, **{key:math.fsum(r[key] for r in rr) for key in ("E","Emin","C","transfer")})
                        rec["resource_cost"] = math.fsum(r["Emax"] - r["E"] for r in rr)
                        rec["n_anchor_rates_changed"] = sum(r["rate"] != r["anchor_rate"] for r in rr)
                        rec["n_anchor_status_changed"] = sum(r["positive"] != r["anchor_positive"] for r in rr)
                        rec["n_anchor_allocations_changed"] = sum(not r["same_allocation"] for r in rr)
                        policies.extend(dict(test_id=rec["test_id"], id=r["id"]) for r in rr)
                    sums.append(rec)
    dump(out / "comparisons.csv", sums)
    dump(out / "chosen_policies.csv", policies)


def run(database, out):
    out.mkdir(parents=True, exist_ok=True)
    candidates, rates = candidate_menu(database, out)
    summarize(candidates, rates, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.database, args.output)
