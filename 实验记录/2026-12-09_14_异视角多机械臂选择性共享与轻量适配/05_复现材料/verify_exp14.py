"""Verify paired rollouts and build derived experiment tables from immutable inputs."""
import csv
import json
import math
import re
from pathlib import Path

base = Path(__file__).resolve().parents[1]
raw = base / "06_原始归档"
res = raw / "results"
out = base / "03_实验数据"
out.mkdir(exist_ok=True)
tasks = [f"T{i}" for i in range(1, 5)]
views = dict(zip(tasks, ["V1", "V2", "V3", "V4"]))
if not __debug__:
    raise RuntimeError("Run without -O. Verification requires assertions.")


def load(stem):
    return json.loads((res / f"exp14_{stem}.json").read_text(encoding="utf8"))


def rows(stem):
    with (res / f"exp14_{stem}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(name, records):
    with (out / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def paired(data, ids, field="success"):
    keyed = {}
    for row in data:
        t, i = row["task_label"], int(row["init_id"])
        assert row.get("view_id", views[t]) == views[t]
        assert row[field] in ("0", "1") and 1 <= int(row["steps"]) <= 300
        assert (t, i) not in keyed and re.fullmatch("[a-f0-9]{64}", row["init_sha256"])
        keyed[t, i] = row
    assert set(keyed) == {(t, i) for t in tasks for i in ids}
    for t in tasks:
        assert len({keyed[t, i]["init_sha256"] for i in ids}) == len(ids)
    return keyed


def compare(a, b):
    # Two-sided exact McNemar test for the discordant pairs.
    win = sum(x > b[k] for k, x in a.items())
    loss = sum(x < b[k] for k, x in a.items())
    n = win + loss
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(win, loss)+1)) / 2**n)
    return {"wins": win, "losses": loss, "ties": len(a)-n, "exact_p": p}


a = load("a_summary")
boundary = rows("a_boundary")
assert len(boundary) == 380 and len({p["pose"] for p in a["poses"]}) == 19
for pose in a["poses"]:
    subset = [r for r in boundary if r["pose"] == pose["pose"]]
    paired(subset, range(20, 25))
    assert sum(int(r["success"]) for r in subset) == pose["successes"]
dev = paired(rows("b1_fullft_dev"), range(20, 30))
assert sum(int(r["success"]) for r in dev.values()) == 39
b = load("b2_holdout_summary")
arms = b["holdout_summary"]
hold = rows("b2_holdout")
assert len(hold) == 480 and len(arms) == 6
ref = paired([r for r in hold if r["arm"] == "zero_shot"], range(20))
assert not ({r["init_sha256"] for r in dev.values()} & {r["init_sha256"] for r in ref.values()})
outcomes, summary = {}, []
for arm, stats in arms.items():
    group = paired([r for r in hold if r["arm"] == arm], range(20))
    assert all(group[k]["init_sha256"] == v["init_sha256"] for k, v in ref.items())
    y = outcomes[arm] = {k: int(v["success"]) for k, v in group.items()}
    counts = {t: sum(y[t, i] for i in range(20)) for t in tasks}
    assert counts == stats["per_task_out_of_20"] and sum(y.values()) == stats["successes"]
    assert stats["episodes"] == len(y) and sum(y.values()) / len(y) == stats["rate"]
    n, p, z = len(y), stats["rate"], 1.96
    center = (p + z*z/(2*n))/(1+z*z/n)
    delta = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    assert [round(center-delta, 4), round(center+delta, 4)] == stats["ci95"]
    summary.append(dict(arm=arm, **counts, successes=sum(y.values()), episodes=len(y),
                        rate=stats["rate"], wilson_lo=stats["ci95"][0], wilson_hi=stats["ci95"][1]))
save("holdout_verified.csv", summary)
c = load("c_summary")
assert c["variant"] == b["best_light_variant"] == "proj_headtail"
light = "light_" + c["variant"]
fleet = paired(rows("c_live_fleet"), range(20), "fleet_success")
for k, v in fleet.items():
    assert v["init_sha256"] == ref[k]["init_sha256"]
    assert int(v["holdout_ref_success"]) == outcomes[light][k]
outcomes["fleet"] = {k: int(v["fleet_success"]) for k, v in fleet.items()}
for field in ("live_fleet", "parity", "onboarding"):
    assert c[field] == load("c_" + field)
assert sum(outcomes["fleet"].values()) == c["live_fleet"]["fleet_successes"]
assert sum(outcomes[light].values()) == c["live_fleet"]["holdout_ref_successes"]
assert set(c["parity"]["tasks"]) == set(tasks) and c["parity"]["batches_tested"] == 8
for t in tasks:
    gate = c["parity"]["tasks"][t]
    assert gate["motion_mae"] < 0.005 and gate["gripper_flips"] == 0
    assert sum(outcomes["fleet"][t, i] for i in range(20)) == c["live_fleet"]["per_task"][t]["fleet_successes"]
comparisons = [dict(method=x, reference=y, **compare(outcomes[x], outcomes[y]))
               for x, y in [(light, arm) for arm in arms if arm != light] + [("fleet", light)]]
save("paired_tests.csv", comparisons)
save("matched_outcomes.csv", [dict(task=t, view=views[t], init_id=i,
     init_sha256=ref[t, i]["init_sha256"], **{m: y[t, i] for m, y in outcomes.items()})
     for t, i in sorted(ref)])
serving = rows("c_serving")
modes = {"multiview_selective_proj_headtail", "fullft_view_selective", "independent_fullft"}
assert len(serving) == 15 and {(r["mode"], int(r["batch_size"])) for r in serving} == {
    (m, bsz) for m in modes for bsz in [1, 2, 4, 8, 16]}
for r in serving:
    assert abs(float(r["throughput_e2e_chunks_s"]) - 1000 * int(r["batch_size"]) / float(r["e2e_mean_ms"])) < 0.01
for stage in ["a", "b1", "b2", "c"]:
    assert (raw / "logs" / f"exp14_{stage}.exit").read_text().strip() == "0"
print("A 380, B1 40, B2 480, C 80 episodes verified. Serving 15 cells. Parity 32 frames.")
for r in comparisons:
    print(r)

scale = rows("c_scaling")
private = "fullft_view_selective"
repair = raw / "repair_scaling_20261212"
ks = [1, 2, 4, 8, 16, 32]
assert len(scale) == 18 and {(r["mode"], int(r["K"])) for r in scale} == {
    (m, k) for m in [private, "independent_fullft", "multiview_selective_light"] for k in ks}
if not (repair / "run.exit").is_file():
    raise SystemExit("Missing rerun exit record. The original scaling sweep is incomplete.")
assert (repair / "run.exit").read_text().strip() == "0", "Check repair status"
for r in scale:
    r["source"] = "exp14_c_scaling.csv"
    if r["mode"] == private:
        log = repair / f"k{r['K']}.log"
        entries = [json.loads(s.split(":", 1)[1]) for s in log.read_text(encoding="utf8").splitlines()
                   if s.startswith("SCALING_JSON:")]
        assert len(entries) == 1
        record = entries[0]
        assert record["mode"] == private and record["K"] == int(r["K"])
        r.update({k: record.get(k, "") for k in r})
        r["source"] = repair.name + "/" + log.name
    assert r["status"] in {"ok", "oom"}
    if r["status"] == "ok":
        assert float(r["peak_alloc_gib"]) >= float(r["static_alloc_gib"]) > 0
    else:
        assert "out of memory" in r["error"].lower()
save("scaling_verified.csv", scale)
print("Verified 18 scaling cells including", sum(r["status"] == "oom" for r in scale), "OOMs.")
