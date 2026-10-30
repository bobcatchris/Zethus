"""Emit the Z-153 performance record from the session receipts.

Reads every outputs/receipts/*_z153_*_session.json that carries step times and writes
tools/baselines/h3_perf_record_20261030.json. Every number in the arms table is copied from a
receipt, never typed by hand; the analysis fields are literal text. Re-run it after new receipts
land: python tools/ops/perf_record_z153.py
"""
import glob
import json
import os

RECEIPTS = "outputs/receipts"
OUT = "tools/baselines/h3_perf_record_20261030.json"

runs = {}
for path in glob.glob(os.path.join(RECEIPTS, "*_z153_*_session.json")):
    d = json.load(open(path))
    tag = d.get("tag") or ""
    steps = d.get("step_times_s") or []
    if not steps or not tag:
        continue
    req = d.get("request") or {}
    core = d.get("core") or {}
    counters = d.get("os_counters") or {}
    tail = steps[-4:]
    runs[tag] = {
        "tag": tag,
        "receipt": path.replace(os.sep, "/"),
        "created": d.get("created"),
        "commit": str(core.get("commit", ""))[:7],
        "family": req.get("family"),
        "model": req.get("model"),
        "frames": req.get("frames"),
        "resolution": req.get("resolution"),
        "steps": req.get("steps"),
        "outcome": d.get("outcome"),
        "step_times_s": [round(x, 3) for x in steps],
        "steady_s": round(sum(tail) / len(tail), 3),
        "last_s": round(steps[-1], 3),
        "peak_dedicated_core_mb": (counters.get("core") or {}).get("peak_dedicated_mb"),
        "peak_dedicated_worker_mb": (counters.get("worker") or {}).get("peak_dedicated_mb"),
    }

GROUPS = [
    ("stage3-cut1-rownorm", ["z153_ab_block_1", "z153_ab_wave_1", "z153_ab_block_2", "z153_ab_wave_2"]),
    ("stage3-cut2-head-rope", ["z153_hr_off_1", "z153_hr_on_1", "z153_hr_off_2", "z153_hr_on_2"]),
    ("stage3-cut3a-swiglu", ["z153_sg_off_1", "z153_sg_on_1", "z153_sg_off_2", "z153_sg_on_2"]),
    ("stage3-cut3b-swiglu-acc", ["z153_sg_c_off_1", "z153_sg_c_on_1", "z153_sg_c_off_2", "z153_sg_c_on_2"]),
    ("stage3-cut3-four-way", ["z153_sg_b_off,on,off,on_1"]),
    ("stage2-fl2va-cut", ["z153_s2_base22", "z153_s2_new22", "z153_s2_base124", "z153_s2_new124"]),
    ("stage2-fl2va-current", ["z153_s2_fin22", "z153_s2_fin124"]),
    ("stage3-current-175f", ["z153_s2_fh3_dev_1"]),
    ("profile-only", ["z153_rownorm", "z153_opprofile", "z153_opprofile2", "z153_sg_profile", "z153_hr_profile"]),
]

arms = []
for group, tags in GROUPS:
    for tag in tags:
        if tag in runs:
            row = dict(runs[tag])
            row["group"] = group
            arms.append(row)

cancelled = []
for path in glob.glob(os.path.join(RECEIPTS, "*_z153_s2_*_session.json")):
    d = json.load(open(path))
    if d.get("step_times_s"):
        continue
    cancelled.append({
        "tag": d.get("tag"),
        "receipt": path.replace(os.sep, "/"),
        "created": d.get("created"),
        "outcome": d.get("outcome"),
    })
cancelled.sort(key=lambda c: str(c.get("created")))


def steady(tag):
    return runs[tag]["steady_s"] if tag in runs else None


pairs = []


def pair(name, off, on, note):
    a, b = steady(off), steady(on)
    if a is None or b is None:
        return
    pairs.append({
        "cut": name,
        "arms": [off, on],
        "off_steady_s": a,
        "on_steady_s": b,
        "delta_s": round(b - a, 3),
        "pct": round((b - a) / a * 100.0, 1),
        "note": note,
    })


pair("stage3-cut1-rownorm", "z153_ab_block_1", "z153_ab_wave_1", "pair 1, block kernel then wave a row")
pair("stage3-cut1-rownorm", "z153_ab_block_2", "z153_ab_wave_2", "pair 2")
pair("stage3-cut2-head-rope", "z153_hr_off_1", "z153_hr_on_1", "pair 1, off then on")
pair("stage3-cut2-head-rope", "z153_hr_off_2", "z153_hr_on_2", "pair 2")
pair("stage3-cut3a-swiglu", "z153_sg_off_1", "z153_sg_on_1", "pair 1, on then off")
pair("stage3-cut3a-swiglu", "z153_sg_off_2", "z153_sg_on_2", "pair 2")
pair("stage3-cut3b-swiglu-acc", "z153_sg_c_off_1", "z153_sg_c_on_1", "pair 1, off then on")
pair("stage3-cut3b-swiglu-acc", "z153_sg_c_off_2", "z153_sg_c_on_2", "pair 2")
pair("stage2-fl2va-22f", "z153_s2_base22", "z153_s2_new22", "22 frames, base commit then the cut")
pair("stage2-fl2va-124f", "z153_s2_base124", "z153_s2_new124", "124 frames, same pair")

record = {
    "schema": "zethus.perf_record/1",
    "title": "Z-153 performance ladder, measured step times: FastH3 Omni (stage 3) and H3 FL2VA (stage 2)",
    "author": "Agent-Perf (ZCode Performance Engineer)",
    "date": "2026-10-30",
    "generated_by": "tools/ops/perf_record_z153.py",
    "status": "RECORD, NOT A BASELINE. The frozen workload records are tools/baselines/h3_fasth3_omni_short.json and "
              "tools/baselines/ltx25_uncensored_short.json; this file is the honest step-time evidence the ladder produced and "
              "moves nothing in them.",
    "method": {
        "metric": "steady_s is the mean of the last four of the eight denoise steps; last_s is step 8. Step 1 carries load and "
                  "weight staging, so it is reported but never used for a comparison.",
        "workload": "every arm in every group runs the same request: 832x480, 8 steps, seed 1234, bf16 activations, "
                    "attention 'auto'. The families' frozen resident fixtures are reused across arms.",
        "pairing": "each cut is measured as an off/on pair at the same workload, minutes apart, and the pairs are repeated. "
                   "A delta is only read inside a pair; no delta is read across groups.",
        "source": "outputs/receipts/*_z153_*_session.json; the arms list below is generated from the receipts by "
                  "tools/ops/perf_record_z153.py, so every figure can be re-derived.",
        "lineage_note": "the 'base' arms of the stage-2 pair were taken at commit 98281df96709 and the 'new' arms at "
                        "338a9a7e3c75, between which the only code commit is 5b1e213 (ABI 1.14 CONVERT_ROWS). The receipts "
                        "carry no per-arm flag, so the arm difference is a commit difference.",
    },
    "workloads": [
        {
            "id": "fasth3-omni-175f",
            "family": "h3_fasth3_omni",
            "model": "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot",
            "frames": 175,
            "resolution": "832x480",
            "steps": 8,
            "seed": 1234,
            "tokens": 20904,
            "attention": "auto -> VSA",
            "role": "stage 3's stress point: the longest shipped clip",
        },
        {
            "id": "h3-fl2va-22f",
            "family": "h3_fl2va",
            "model": "MiniMax-H3-FL2VA_int8_convrot",
            "frames": 22,
            "resolution": "832x480",
            "steps": 8,
            "seed": 1234,
            "attention": "auto -> dense flash (veda_predictor not_used; the sparse path stays behind the quality gate at "
                         "product length, 9.12 key tiles per video query tile over 140 video tiles)",
            "role": "stage 2's target size (the plan's 22-frame claim) and the product's usual clip",
        },
        {
            "id": "h3-fl2va-124f",
            "family": "h3_fl2va",
            "model": "MiniMax-H3-FL2VA_int8_convrot",
            "frames": 124,
            "resolution": "832x480",
            "steps": 8,
            "seed": 1234,
            "attention": "auto -> dense flash",
            "role": "stage 2's scale check: the same cut at 5.6x the tokens",
        },
    ],
    "current_state": {
        "as_of": "2026-10-30T14:12:50-0500, commit f8308045 (the same tree that produced fin22/fin124)",
        "h3_fl2va_22f_steady_s": steady("z153_s2_fin22"),
        "h3_fl2va_124f_steady_s": steady("z153_s2_fin124"),
        "h3_fasth3_omni_175f_steady_s": steady("z153_s2_fh3_dev_1"),
        "reproducibility": "the 22f cut reproduces inside 0.4% (new22 1.912, fin22 1.919 over runs 20 minutes apart) and the "
                           "124f cut inside 0.9% (new124 10.133, fin124 10.222).",
    },
    "targets": [
        {
            "rung": "stage 2 (MiniMax H3 FL2VA)",
            "target_s_per_step": 6.5,
            "measured_s_per_step": steady("z153_s2_fin22"),
            "verdict": "MET, 3.4x under the target, at the 22-frame size the plan names",
        },
        {
            "rung": "stage 3 (FastH3 Omni, 175 frames)",
            "target_s_per_step": 10.0,
            "measured_s_per_step": steady("z153_s2_fh3_dev_1"),
            "verdict": "NOT MET and not reachable with this checkpoint on this card: 8.4 s of the step is int8 GEMM at 86-106 "
                       "TOPS against a 101-109 TOPS instruction peak, so the floor is ~9.7 s with attention free and every "
                       "other pass free, which they cannot be. The restated end is ~11.3 s; the card is busy 99.4% of a "
                       "steady step, so the remaining gap is the arithmetic, not idle.",
        },
    ],
    "pairs": pairs,
    "arms": arms,
    "cancelled_runs": cancelled[:12],
    "caveats": [
        "Absolute levels drift between groups. Inside the stage-3 session the 'off' arm of cut 3a measured 12.246 s steady at "
        "10:24 and the 'off' arm of cut 3b measured 11.681 s at 10:44 - a 0.57 s difference with no committed code change "
        "between them - so the tree, not the code, moved the baseline between those arms. Only the within-pair deltas are "
        "usable, and a group's absolute number is only comparable to another arm taken in the same minutes.",
        "The cuts are not additive across groups. Taking the four paired stage-3 cuts (eight pairs, mean -0.376, -0.430, "
        "-0.080, -0.220 s) plus the two cuts reported by Cursor without a pair receipt in this set (ABI 1.13 VSA_SELECT "
        "-0.56 s, ABI 1.14 CONVERT_ROWS -0.09 s) and subtracting from the 08:52 baseline (13.05 s steady) predicts 11.29 s, "
        "against the 11.655 s measured at 14:12. It over-predicts because cut 3a's second pair reverses (+0.097 s, its 'on' "
        "arm slower than its 'off' arm) and because each cut's saving lands partly on a step already limited by something "
        "else, so the sum of the deltas is not the reduction of the level.",
        "The stage-2 cut's measured size (-1.925 s at 22f, -3.196 s at 124f) is far larger than the -0.09 s/step the same "
        "ABI 1.14 CONVERT_ROWS commit is credited with at 175 frames, and far larger than its own commit message (about 2 s "
        "a job, not 15.4 s a job). See open_questions.",
        "Memory side, for the record: the 175f FastH3 arm peaks at 10,506 MB dedicated in the core and 3,755 MB in the "
        "worker; the 124f FL2VA arm at 8,080 MB and 3,755 MB; the 22f arm at 3,172 MB and 2,958 MB. Every arm is far under "
        "the 20,876 MB cap. Raw shared readings on these native arms are 116 MB core / 215 MB worker, which is pinned "
        "staging under the rule-4 accounting, not spill; the judged spill on the receipts that carry the guard event is "
        "0.0 MB.",
    ],
    "open_questions": [
        {
            "question": "What produced the stage-2 cut's 2x at 22 frames?",
            "detail": "The base arms were taken on 98281df, the new arms three minutes later on 338a9a7, and the only code "
                      "between them is 5b1e213 (CONVERT_ROWS). Its commit message prices the host passes it removes at about "
                      "2 s a job (embed_s and head_s), while the measured saving is 15.4 s a job at 22 frames (1.925 s a "
                      "step x 8) and 25.6 s a job at 124 frames. The arithmetic does not close, so either the commit message "
                      "understates the pass it replaced, or the working tree carried something else when the 'new' arms ran.",
            "how_to_settle": "one clean tree-level A/B at 22 frames: stash the working tree, run twice, restore, run twice, "
                             "and compare steady_s. Until then the 2x is a measured property of '338a9a7 vs 98281df', not of "
                             "a named cut.",
            "owner": "Agent-Native-Core (Cursor) - the code and the reverted state are in that lane",
        },
        {
            "question": "Is the 175-frame FastH3 number affected by the stage-2 cut at all?",
            "detail": "No receipt pairs the 175f workload across 98281df -> f830804. fh3_dev_1 (11.626 last, 11.655 steady) "
                      "is a single arm at the new tree; the 11.5-11.65 s Cursor reported at 13:13 is the same range, so the "
                      "honest reading is 'unchanged as far as the receipts show', not 'unaffected - measured'.",
            "how_to_settle": "one 175f arm at 98281df for the pair.",
            "owner": "Agent-Native-Core (Cursor)",
        },
    ],
    "not_claimed": [
        "No speed claim on either frozen baseline. tools/baselines/h3_fasth3_omni_short.json and "
        "tools/baselines/ltx25_uncensored_short.json are workload and tolerance records; this file does not move them.",
        "No cumulative 'from 12.8 s to 11.5 s' figure is asserted as a sum of cuts; the receipt-backed statement is the set "
        "of paired deltas plus the current absolute arm.",
        "The stage-3 'sub-10 s' aspiration is not retracted by this record either - it is reported as not met, with the "
        "GEMM-ceiling argument that says why, and the restated end of ~11.3 s.",
    ],
    "provenance": {
        "arms_source": sorted({a["receipt"] for a in arms}),
        "generator": "tools/ops/perf_record_z153.py",
        "regenerate": "python tools/ops/perf_record_z153.py",
    },
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(record, fh, indent=2)
    fh.write("\n")
print("wrote", OUT, "|", len(arms), "arms,", len(pairs), "pairs,", len(cancelled), "cancelled runs")
for p in pairs:
    print(f"  {p['cut']:22} {p['off_steady_s']:8.3f} -> {p['on_steady_s']:8.3f}  {p['delta_s']:+7.3f} s  {p['pct']:+6.1f}%")
