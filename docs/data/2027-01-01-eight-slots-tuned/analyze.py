"""Summarize paired synthetic bridge counters for Wave 21 eight-slot tuning. No prompt or response text."""
import csv
import json
from pathlib import Path
from statistics import mean, median


def summarize(row):
    requests = row["requests"]
    n = len(requests)
    assert n == len(row["ids"]) == len(row["clients"])
    rates = [1000 * r["gen"] / r["ms"] for r in requests]
    steps = [s for s in row["steps"] if s["users"] == n]
    slots = {s["slot"] for s in steps}
    rounds = sum(r["rounds"] for r in requests)
    tot_experts = sum(r["experts"] for r in requests)
    tot_cpu = sum(r["cpu_experts"] for r in requests)
    tot_eg_rows = sum(r.get("eg_rows", 0) for r in requests)
    tot_eg_reads = sum(r.get("eg_reads", 0) for r in requests)
    result = dict(
        arm=row["label"],
        case=row["ids"][0],
        users=n,
        prompt=sum(r["prompt"] for r in requests),
        reused=sum(r["reused"] for r in requests),
        output=sum(r["gen"] for r in requests),
        median_ttft_ms=median(c["ttft_ms"] for c in row["clients"]),
        gap_max_ms=max(c["gap_max"] for c in row["clients"]),
        request_mean_tps=mean(rates),
        request_min_tps=min(rates),
        full_slots=len(slots),
        cpu_expert_pct=100.0 * tot_cpu / tot_experts if tot_experts else 0.0,
        recoded_gu_pct=mean(r.get("recoded_gu", 0.0) for r in requests),
        recoded_dn_pct=mean(r.get("recoded_dn", 0.0) for r in requests),
        engram_hit_pct=100.0 * (1.0 - tot_eg_reads / tot_eg_rows) if tot_eg_rows else 0.0,
    )
    for k in ("wall_ms", "cpu_lane_ms", "verify_ms", "draft_ms", "engram_ms", "eg_io_ms"):
        result["request_" + k] = sum(r["rounds"] * r.get(k, 0.0) for r in requests) / rounds
    if n > 1 and len(slots) == n:
        per_slot = []
        for slot in slots:
            group = [s for s in steps if s["slot"] == slot]

            def total(key):
                return sum(s[key] for s in group)

            count = total("rounds")
            per_slot.append([
                1000 * total("committed") / total("total_ms"),
                count,
                total("total_ms") / count,
                total("committed") / count,
                total("accepted") / count,
                total("verify_rows") / count,
            ])
        result["full_min_tps"] = min(x[0] for x in per_slot)
        result["full_max_tps"] = max(x[0] for x in per_slot)
        for k, values in zip(
            ("full_tps", "full_rounds", "ms_per_round",
             "output_per_round", "accepted_per_round", "rows_per_round"),
            zip(*per_slot),
        ):
            result[k] = mean(values)
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in result.items()}


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(folder):
    data = [json.loads(line) for line in (folder / "counters.jsonl").read_text().splitlines() if line.strip()]
    stats = [summarize(r) for r in data]
    write_csv(folder / "groups.csv", stats)

    confirmation = [s for s in stats if s["arm"] in ("before-live", "final-live")]
    write_csv(folder / "confirmation.csv", confirmation)

    abab = [s for s in stats if s["arm"].startswith("s2-")]
    write_csv(folder / "abab.csv", abab)

    # Verify parity CSV
    with (folder / "parity.csv").open() as f:
        prows = list(csv.DictReader(f))
    base_p = [r for r in prows if r["arm"] == "base"]
    win_p = [r for r in prows if r["arm"] == "q3xgpu"]
    assert len(base_p) == len(win_p) == 8
    assert all(r["swaps"] == "0" and r["room_experts"] == "0" for r in prows)
    assert [r["spec"] for r in base_p] == [r["spec"] for r in win_p]
    for col in ("out", "tk", "lp"):
        assert sum(a[col] == b[col] for a, b in zip(base_p, win_p)) == 8

    # Before vs final confirmation (same protocol: 2 groups each 8U, 1 prompt each solo)
    def arm_metric(arms, users, case, key):
        sel = [s[key] for s in stats if s["arm"] in arms and s["users"] == users and s["case"] == case]
        assert sel, (arms, users, case, key)
        return mean(sel)

    tps_rows = [
        [
            "8 users · code",
            arm_metric(("before-live",), 8, "code0", "full_tps"),
            arm_metric(("final-live",), 8, "code0", "full_tps"),
        ],
        [
            "8 users · reasoning",
            arm_metric(("before-live",), 8, "think0", "full_tps"),
            arm_metric(("final-live",), 8, "think0", "full_tps"),
        ],
        [
            "Solo · code",
            arm_metric(("before-live",), 1, "code0", "request_mean_tps"),
            arm_metric(("final-live",), 1, "code0", "request_mean_tps"),
        ],
        [
            "Solo · reasoning",
            arm_metric(("before-live",), 1, "think0", "request_mean_tps"),
            arm_metric(("final-live",), 1, "think0", "request_mean_tps"),
        ],
    ]
    tps_spec = dict(
        title="Wave 21 before vs. tuned",
        kind="Bridge test",
        subtitle="2 × V100 at 150 W · output tokens/s per user (same-window confirmation)",
        before="Wave 21 untuned",
        after="Wave 21 tuned (q3xgpu)",
        unit="",
        decimals=2,
        lower_is_better=False,
        rows=tps_rows,
    )
    (folder / "comparison.json").write_text(json.dumps(tps_spec, indent=2, ensure_ascii=False) + "\n")

    rt_rows = [
        [
            "8 users · code",
            arm_metric(("before-live",), 8, "code0", "ms_per_round"),
            arm_metric(("final-live",), 8, "code0", "ms_per_round"),
        ],
        [
            "8 users · reasoning",
            arm_metric(("before-live",), 8, "think0", "ms_per_round"),
            arm_metric(("final-live",), 8, "think0", "ms_per_round"),
        ],
        [
            "Solo · code",
            arm_metric(("before-live",), 1, "code0", "request_wall_ms"),
            arm_metric(("final-live",), 1, "code0", "request_wall_ms"),
        ],
        [
            "Solo · reasoning",
            arm_metric(("before-live",), 1, "think0", "request_wall_ms"),
            arm_metric(("final-live",), 1, "think0", "request_wall_ms"),
        ],
    ]
    rt_spec = dict(
        title="Round time before vs. tuned",
        kind="Bridge test",
        subtitle="2 × V100 at 150 W · milliseconds per decode round (lower is better)",
        before="Wave 21 untuned",
        after="Wave 21 tuned (q3xgpu)",
        unit=" ms",
        decimals=1,
        lower_is_better=True,
        rows=rt_rows,
    )
    (folder / "roundtime.json").write_text(json.dumps(rt_spec, indent=2, ensure_ascii=False) + "\n")

    # Print summary table for verification
    print("=== CONFIRMATION (before-live -> final-live) ===")
    for label, a, b in tps_rows:
        print(f"  {label:20s}: {a:6.2f} -> {b:6.2f} tok/s ({(b/a - 1)*100:+.1f}%)")
    for label, a, b in rt_rows:
        print(f"  {label:20s}: {a:6.1f} -> {b:6.1f} ms/R ({(b/a - 1)*100:+.1f}%)")
    print("=== STAGE 2 MIRRORED ABAB (2 reps each) ===")
    for arm in ("base", "gpu", "q3xgpu", "all"):
        arms = (f"s2-{arm}1", f"s2-{arm}2")
        c_tps = arm_metric(arms, 8, "code0", "full_tps")
        c_ms = arm_metric(arms, 8, "code0", "ms_per_round")
        t_tps = arm_metric(arms, 8, "think0", "full_tps")
        t_ms = arm_metric(arms, 8, "think0", "ms_per_round")
        sc = arm_metric(arms, 1, "code0", "request_mean_tps")
        st = arm_metric(arms, 1, "think0", "request_mean_tps")
        print(f"  s2-{arm:6s}: 8U code={c_tps:5.2f} ({c_ms:5.1f}ms) | 8U think={t_tps:5.2f} ({t_ms:5.1f}ms) | 1U={sc:5.1f}/{st:5.1f}")
    print("=== ALL 4 q3xgpu GROUPS (s2-q3xgpu1/2 + final-live) ===")
    q_arms = ("s2-q3xgpu1", "s2-q3xgpu2", "final-live")
    for case in ("code0", "think0"):
        print(f"  8U {case}: {arm_metric(q_arms, 8, case, 'full_tps'):.2f} tok/s ({arm_metric(q_arms, 8, case, 'ms_per_round'):.1f} ms/R) | 1U: {arm_metric(q_arms, 1, case, 'request_mean_tps'):.2f} tok/s ({arm_metric(q_arms, 1, case, 'request_wall_ms'):.1f} ms/R)")


if __name__ == "__main__":
    report(Path(__file__).parent)
