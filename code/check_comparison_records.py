"""Cross-check released country selections, country accounts and objective values."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path


def table(folder, name):
    with (folder / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(left,right):
    if not math.isclose(float(left),float(right),rel_tol=1e-12,abs_tol=1e-6):
        raise AssertionError((left,right))


def controlled(folder):
    candidates = {int(r["id"]):r for r in table(folder,"candidate_accounts.csv")}
    choices = defaultdict(list)
    for row in table(folder,"chosen_policies.csv"):
        choices[int(row["test_id"])].append(candidates[int(row["id"])])
    tests=table(folder,"comparisons.csv")
    feasible=0
    for test in tests:
        selected=choices[int(test["test_id"])]
        if not selected:
            assert test["status"]!="feasible"
            continue
        assert len(selected)==len({r["country"] for r in selected})==23
        assert sum(int(x["positive"]) for x in selected)==int(test["K"])
        assert len({float(x["rate"]) for x in selected})==2
        for key in ("E","Emin","C","transfer"):
            close(math.fsum(float(r[key]) for r in selected),test[key])
        feasible+=1
    assert feasible==162
    return {"feasible":feasible,"comparisons":len(tests)}


def resistance(folder):
    candidates={int(r["id"]):r for r in table(folder,"resistance_candidates.csv")}
    ids=defaultdict(list)
    for r in table(folder,"resistance_selections.csv"):
        ids[r["policy"]].append(int(r["id"]))
    flags={(int(r["id"]),r["scenario"]):int(r["failed"]) for r in table(folder,"resistance_national.csv")}
    totals=table(folder,"resistance_severity.csv")
    for r in totals:
        selection=ids[r["policy"]]
        assert len(selection)==len({candidates[i]["country"] for i in selection})==23
        assert sum(flags[(i,r["scenario"])] for i in selection)==int(r["failures"])
    optimal=0
    for row in table(folder,"resistance_frontier.csv"):
        selection=ids[row["policy"]]
        if not selection:
            assert row["status"]=="infeasible"
            continue
        assert len(selection)==len(set(selection))==23
        assert sum(int(candidates[i]["positive"]) for i in selection)==14
        assert len({float(candidates[i]["rate"]) for i in selection})==2
        for key in ("E","C","T"):
            close(math.fsum(float(candidates[i][key]) for i in selection),row[key])
        train=[int(r["failures"]) for r in totals if r["policy"]==row["policy"] and r["suite"]=="training"]
        assert len(train)==8 and max(train)==int(row["worst"])<=int(row["cap"])
        optimal+=1
    return {"scenario_policy_counts":len(totals),"finite_optimal_witnesses":optimal}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    result={"controlled":controlled(args.data/"controlled"),"resistance":resistance(args.data/"resistance")}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
