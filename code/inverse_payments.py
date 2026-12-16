"""Bound the transfer needed to retain a specified land-use allocation at two fixed rates."""
import argparse
import csv
from fractions import Fraction as Q
import math
from pathlib import Path

import numpy as np
import architecture_accounts as aa

RATES = (0.18, 0.27)


def exact(x):
    return Q(float(x))


def certificate_row(d, selection, lam, row, action):
    a = selection[row]
    den = exact(d["B"][row, a]) - exact(d["B"][row, action])
    rhs = (exact(d["E"][row, action]) - exact(d["E"][row, a]) +
           exact(lam)*(exact(d["A"][row, action]) - exact(d["A"][row, a])))
    return rhs, den, f'{d["ids"][row]}/{action}'


def necessary_bounds(d, selection, lam):
    i = np.arange(len(selection))
    e, b, a = [d[k].astype(np.longdouble) for k in ("E","B","A")]
    rhs = (e-e[i,selection,None]) + np.longdouble(lam)*(a-a[i,selection,None])
    den = b[i,selection,None]-b
    flat = np.argwhere((den == 0) & (rhs > 0))
    for row, action in flat:
        r, _, where = certificate_row(d, selection, lam, row, action)
        if r > 0:
            return None, None, where, "", "parallel_dominance"
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = rhs / den
    bounds = []
    for lower in (True, False):
        mask = den > 0 if lower else den < 0
        if not mask.any():
            bounds.append((Q(0) if lower else None, "nonnegative" if lower else ""))
            continue
        x = np.where(mask, ratios, -np.inf if lower else np.inf)
        flat_index = x.argmax() if lower else x.argmin()
        row, action = np.unravel_index(flat_index, x.shape)
        r, coeff, where = certificate_row(d, selection, lam, row, action)
        value = r/coeff
        if lower and value < 0:
            value, where = Q(0), "nonnegative"
        bounds.append((value, where))
    (lo, source_lo), (hi, source_hi) = bounds
    reason = "inconsistent_bounds" if hi is not None and hi < lo else ""
    return lo, hi, source_lo, source_hi, reason


def check(d, lam, beta, selection, targets):
    if not math.isfinite(beta):
        return False
    pc, pb, u, guard = aa.utilities(d, lam, beta)
    gap = u.max(axis=1)[:,None]-u
    ii = np.arange(len(selection))
    if (gap[ii,selection] > 2*guard).any():
        return False
    admitted = gap <= (1e-4*d["scale"] + 2*guard)[:,None]
    for field,t in zip(("E","B","C"), targets):
        if aa.total(np.where(admitted,d[field],np.inf).min(axis=1)) < t-1e-8*max(1,abs(t)):
            return False
    # Certify the selected stored-float policy and tie rule.
    _, selected = aa.canonical(d,lam,beta)
    return np.array_equal(selection, selected)


def seek(d, lam, original, b0, selection, targets, lo, hi):
    if not b0:
        return 0.0 if check(d,lam,0.0,selection,targets) else None
    low = float(lo)
    high = float(hi) if hi is not None else max(low * 2.0 + 1, b0)
    if low > high:
        return None
    probes = [b0] if original else []
    probes += [low + w*(high-low) for w in (0.5, 0.25, 0.75)]
    endpoint = max(np.nextafter(low, math.inf), np.finfo(float).tiny)
    if endpoint <= high and check(d,lam,endpoint,selection,targets):
        return endpoint
    feasible = [p for p in probes if p > 0 and check(d,lam,p,selection,targets)]
    if not feasible:
        return None
    upper = min(feasible)
    for _ in range(40):
        trial = 0.5*(low+upper)
        if trial == low or trial == upper:
            break
        if check(d,lam,trial,selection,targets):
            upper = trial
        else:
            low = trial
    return upper


def interval_exclusion(d, s, lam, lo, upper_beta, targets):
    """Prove a whole interval fails using the same adverse action profile throughout."""
    ii = np.arange(len(s))
    e,a,b = (d[k].astype(np.longdouble) for k in ("E","A","B"))
    const = (e[ii,s,None]-e) + np.longdouble(lam)*(a[ii,s,None]-a)
    slope = b[ii,s,None]-b
    tol = np.longdouble(1e-4)*d["scale"]
    # A conservative numerical screen nominates witnesses. Exact arithmetic verifies each nomination below.
    lower_mask = const + np.longdouble(float(lo))*slope <= tol[:,None]
    effective = [t-1e-8*max(1,abs(t)) for t in targets]
    def failed(end):
        mask = lower_mask & (const+np.longdouble(end)*slope <= tol[:,None])
        mask[ii,s]=True
        for k,targ in zip(("E","B","C"),effective):
            v = np.where(mask,d[k],np.inf)
            al = v.argmin(axis=1)
            # If tied on the outcome, use the reference choice when available.
            al = np.where(v[ii,s]==v[ii,al],s,al)
            if aa.total(d[k][ii,al]) < targ:
                return k, al, targ
        return None
    if not failed(float(lo)):
        return lo, "", []
    left, right = float(lo), upper_beta
    for _ in range(40):
        trial=(left+right)/2
        if failed(trial) is None:
            right=trial
        else:
            left=trial
    for margin in (1e-11,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4):
        end = exact(left-max(1,abs(left))*margin)
        if end <= lo:
            break
        res=failed(float(end))
        if res is None:
            continue
        key,al,targ=res
        exact_aggregate=sum(map(exact,d[key][ii,s]),Q(0))
        changes=[]
        for i in np.flatnonzero(al!=s):
            action=al[i]
            constq=(exact(d["E"][i,s[i]])-exact(d["E"][i,action])+
                    exact(lam)*(exact(d["A"][i,s[i]])-exact(d["A"][i,action])))
            slopeq=exact(d["B"][i,s[i]])-exact(d["B"][i,action])
            band=exact(1e-4)*exact(d["scale"][i])
            if max(constq+lo*slopeq,constq+end*slopeq)>band:
                break
            exact_aggregate+=exact(d[key][i,action])-exact(d[key][i,s[i]])
            changes.append((int(d["ids"][i]),int(s[i]),int(action)))
        else:
            if exact_aggregate < exact(targ) and float(exact_aggregate)<targ:
                return end, key, changes
    return lo, "", []


def best_options(options, countries, regime, key):
    states = {0:(Q(0), ())}
    for c in countries:
        new = {}
        for r in options:
            if r["country"] != c or r[key] is None:
                continue
            if regime == "fixed" and not r["original_rate"]:
                continue
            if regime == "reversed" and r["original_rate"]:
                continue
            for mask,(value,path) in states.items():
                m = mask | 1<<RATES.index(r["rate"])
                nv = value + r[key]
                if m not in new or nv < new[m][0]:
                    new[m] = (nv, path+(r["id"],))
        states = new
    return states.get(3, (None, ()))


def dump(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(database,out):
    out.mkdir(parents=True,exist_ok=True)
    _, data = aa.load(database)
    anchor = {r["country"]: r for r in aa.policy_rows() if r["architecture"] == "fixed_q2"}
    options, audits, adverse_rows = [], [], []
    for country,d in sorted(data.items()):
        p=anchor[country]
        rate, b0 = p["lambda_climate"], p["beta_B"]
        a0, s = aa.canonical(d,rate,b0)
        anchorbands = aa.bands(d,rate,b0)
        t = [d["E0"], anchorbands[-1]["B_min"], anchorbands[-1]["C20_min"]]
        aa_sum = sum(map(exact,d["A"][np.arange(len(s)),s]),Q(0))
        b_sum = sum(map(exact,d["B"][np.arange(len(s)),s]),Q(0))
        assert b_sum > 0
        pay0 = exact(rate)*aa_sum+exact(b0)*b_sum
        for lam in RATES:
            lo,hi,lo_id,hi_id,reason = necessary_bounds(d,s,lam)
            if not reason and b0 == 0 and (lo>0 or (hi is not None and hi<0)):
                reason = "zero_status_exclusion"
            upper_beta = None if reason else seek(d,lam,rate==lam,b0,s,t,lo,hi)
            lower_endpoint, violated = lo, ""
            if upper_beta is not None and b0:
                lower_endpoint,violated,changes=interval_exclusion(d,s,lam,lo,upper_beta,t)
                for unit,anchor_action,alternative in changes:
                    adverse_rows.append(dict(option_id=len(options),country=country, coordinate=violated,
                                             sdu=unit,anchor_action=anchor_action,alternative=alternative))
            lower = None if reason else exact(lam)*aa_sum+lower_endpoint*b_sum
            upper = None if upper_beta is None else exact(lam)*aa_sum+exact(upper_beta)*b_sum
            assert upper is None or lower <= upper
            rec = dict(id=len(options),country=country, anchor_rate=rate, anchor_beta=b0, rate=lam,
                       original_rate=int(rate==lam), canonical_hash=a0["canonical_assignment_sha256"],
                       lower_beta_fraction=lo, upper_beta_fraction=hi, lower_sdu_competitor=lo_id,
                       upper_sdu_competitor=hi_id, safeguard_lower_fraction=lower_endpoint, excluded_coordinate=violated, exclusion=reason, feasible_beta=upper_beta,
                       original_payment=pay0, payment_lower=lower, payment_upper=upper)
            options.append(rec)
            if upper is None:
                continue
            for old,new in zip(anchorbands,aa.bands(d,lam,upper_beta)):
                audits.append(dict(option_id=rec["id"],country=country,band=new["response_band"],
                                   E_min=new["E_min"], required_E=d["E0"], B_min=new["B_min"], C_min=new["C20_min"],
                                   anchor_B_min=old["B_min"], anchor_C_min=old["C20_min"],
                                   anchor_E_min=old["E_min"], admitted=new["admitted_actions"], anchor_admitted=old["admitted_actions"],
                                   initial_safeguards=new["compliant"]))
    countries=sorted(data)
    original=sum((r["original_payment"] for r in options if r["original_rate"]),Q(0))
    def fmt(x):
        return None if x is None else float(x)
    summaries=[]
    for regime in ("free","fixed","reversed"):
        lower,lpath=best_options(options,countries,regime,"payment_lower")
        upper,upath=best_options(options,countries,regime,"payment_upper")
        summaries.append(dict(regime=regime, original_payment=float(original),payment_lower=fmt(lower),payment_upper=fmt(upper),
                              saving_lower=fmt(original-upper) if upper is not None else None,
                              saving_upper=fmt(original-lower) if lower is not None else None,
                              payment_gap=fmt(upper-lower) if upper is not None else None,
                              lower_option_ids="|".join(map(str,lpath)),upper_option_ids="|".join(map(str,upath))))
    for r in options:
        for k in ("original_payment","payment_lower","payment_upper"):
            r[k]=fmt(r[k])
    dump(out/"inverse_deviations.csv",adverse_rows);dump(out/"inverse_intervals.csv",options);dump(out/"inverse_floors.csv",audits);dump(out/"inverse_summary.csv",summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    run(args.database,args.output)
