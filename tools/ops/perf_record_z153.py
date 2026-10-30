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
        "mean_steps_2_8_s": round(sum(steps[1:]) / len(steps[1:]), 3),
        "last_s": round(steps[-1], 3),
        "first_step_s": round(steps[0], 3),
        "peak_dedicated_core_mb": (counters.get("core") or {}).get("peak_dedicated_mb"),
        "peak_dedicated_worker_mb": (counters.get("worker") or {}).get("peak_dedicated_mb"),
    }

GROUPS = [
    ("stage3-cut1-rownorm", ["z153_ab_block_1", "z153_ab_wave_1", "z153_ab_block_2", "z153_ab_wave_2"]),
    ("stage3-cut2-head-rope", ["z153_hr_off_1", "z153_hr_on_1", "z153_hr_off_2", "z153_hr_on_2"]),
    ("stage3-cut3a-swiglu", ["z153_sg_off_1", "z153_sg_on_1", "z153_sg_off_2", "z153_sg_on_2"]),
    ("stage3-cut3b-swiglu-acc", ["z153_sg_c_off_1", "z153_sg_c_on_1", "z153_sg_c_off_2", "z153_sg_c_on_2"]),
    ("stage3-cut3-four-way", ["z153_sg_b_off,on,off,on_1"]),
    ("stage2-fl2va-straddled", ["z153_s2_base22", "z153_s2_new22", "z153_s2_base124", "z153_s2_new124"]),
    ("stage2-fl2va-same-binary", ["z153_s2_off22_1", "z153_s2_on22_1", "z153_s2_off22_2", "z153_s2_on22_2",
                                  "z153_s2_off124_1", "z153_s2_on124_1", "z153_s2_off124_2", "z153_s2_on124_2"]),
    ("stage2-fl2va-current", ["z153_s2_fin22", "z153_s2_fin124", "z153_ft22b"]),
    ("stage3-current-175f", ["z153_s2_fh3_dev_1"]),
    ("staging-copy-check", ["z153_pf_off22_1", "z153_pf_on22_1", "z153_pf_off22_2", "z153_pf_on22_2"]),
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
for path in glob.glob(os.path.join(RECEIPTS, "*_z153_*_session.json")):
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


def pair(cut, off, on, note):
    a, b = steady(off), steady(on)
    if a is None or b is None:
        return
    pairs.append({
        "cut": cut,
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
pair("stage2-fl2va-22f-straddled", "z153_s2_base22", "z153_s2_new22", "straddles an uncommitted tree, see resolved (1)")
pair("stage2-fl2va-124f-straddled", "z153_s2_base124", "z153_s2_new124", "straddles an uncommitted tree, see resolved (1)")
pair("stage2-adaln-ahead-22f", "z153_s2_off22_1", "z153_s2_on22_1", "same binary, ZETHUS_H3_ADALN_AHEAD=0 vs default")
pair("stage2-adaln-ahead-22f", "z153_s2_off22_2", "z153_s2_on22_2", "same binary, pair 2")
pair("stage2-adaln-ahead-124f", "z153_s2_off124_1", "z153_s2_on124_1", "same binary, 124 frames")
pair("stage2-adaln-ahead-124f", "z153_s2_off124_2", "z153_s2_on124_2", "same binary, 124 frames, pair 2")
pair("staging-copy-22f", "z153_pf_off22_1", "z153_pf_on22_1", "in flight at 15:19-15:22, sign reverses in pair 2")
pair("staging-copy-22f", "z153_pf_off22_2", "z153_pf_on22_2", "pair 2")

record = {
    "schema": "zethus.perf_record/1",
    "title": "Z-153 performance ladder, measured step times: FastH3 Omni (stage 3) and H3 FL2VA (stage 2)",
    "author": "Agent-Perf (ZCode Performance Engineer)",
    "date": "2026-10-30",
    "revised": "2026-10-30T15:30-05:00, after e59fd44 and the same-binary pairs answered both open questions",
    "generated_by": "tools/ops/perf_record_z153.py",
    "status": "RECORD, NOT A BASELINE. The frozen workload records are tools/baselines/h3_fasth3_omni_short.json and "
              "tools/baselines/ltx25_uncensored_short.json; this file is the honest step-time evidence the ladder produced and "
              "moves nothing in them.",
    "method": {
        "metric": "steady_s is the mean of the last four of the eight denoise steps; mean_steps_2_8_s is the mean of steps "
                  "2-8 (the form the AdaLN pairs were reported in) and first_step_s is reported so nobody averages it in. "
                  "Step 1 carries load, table building and weight staging, so it is never used for a comparison.",
        "workload": "every arm in every group runs the same request: 832x480, 8 steps, seed 1234, bf16 activations, "
                    "attention 'auto'. The families' frozen resident fixtures are reused across arms.",
        "pairing": "each cut is measured as an off/on pair at the same workload, minutes apart, and the pairs are repeated. "
                   "A delta is only read inside a pair; no delta is read across groups.",
        "source": "outputs/receipts/*_z153_*_session.json; the arms list below is generated from the receipts by "
                  "tools/ops/perf_record_z153.py, so every figure can be re-derived.",
        "dirty_tree_trap": "a receipt's core.commit is the HEAD the build was made at and says NOTHING about a dirty tree. "
                           "The first pass of this record read the stage-2 'new' arms as straddling commit 5b1e213 when they "
                           "in fact straddled an uncommitted change (e59fd44). Pair receipts that share one commit and differ "
                           "only by an env flag are the only ones that cannot lie about this.",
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
            "role": "stage 2's scale check: the same cut at 5.6x the tokens, where the step becomes compute",
        },
    ],
    "current_state": {
        "as_of": "2026-10-30T15:22:33-0500 (newest arms of each workload)",
        "h3_fl2va_22f_steady_s": steady("z153_ft22b") or steady("z153_s2_fin22"),
        "h3_fl2va_22f_note": "1.914 (ft22b at 45d3d1e), 1.919 (fin22), and the pf pair's four arms span 1.931-2.011",
        "h3_fl2va_124f_steady_s": steady("z153_s2_fin124"),
        "h3_fl2va_124f_note": "10.222 steady last-4 (9.495-10.27 across the with-change arms, which is the drift Cursor "
                              "reports inside a single 124f job, 9.56 -> 10.17)",
        "h3_fasth3_omni_175f_steady_s": steady("z153_s2_fh3_dev_1"),
        "reproducibility": "the 22f level reproduces inside 0.4% over 40 minutes of separate jobs (new22 1.912, fin22 1.919, "
                           "ft22b 1.914) and the 124f level inside 0.9% (new124 10.133, fin124 10.222).",
    },
    "targets": [
        {
            "rung": "stage 2 (MiniMax H3 FL2VA)",
            "target_s_per_step": 6.5,
            "measured_s_per_step": steady("z153_ft22b") or steady("z153_s2_fin22"),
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
    "premise_correction": {
        "what_the_plan_said": "stage 2 was framed as eliminating a Veda tile-selection host round trip in the sparse path",
        "what_the_data_showed": "the h3_fl2va route runs DENSE FLASH by default (veda_predictor not_used; 'auto' keeps dense "
                                "attention until a visual-quality gate approves sparse at product length), so the sparse "
                                "selection never ran and could not have been the cost",
        "what_the_cost_was": "the weight stream: a block is 645 MB a step and 260 MB of it is the AdaLN layer, the one layer "
                             "of the block that is not W8A8, so a block carrying it cannot stream ahead and a step read "
                             "32.1 GB at ~8.5 GB/s with nothing overlapped - 3.75 s of a 3.87 s step at 22 frames",
        "the_fix": "e59fd44 makes each block's AdaLN products for every later step once, on the step whose weight is already "
                   "resident, and the other four layers stream ahead; the tables sit in host memory under a 2 GiB budget",
    },
    "pairs": pairs,
    "arms": arms,
    "cancelled_runs": cancelled[:12],
    "resolved_open_questions": [
        {
            "question": "What produced the stage-2 2x that the first pass of this record could not attribute?",
            "status": "RESOLVED by e59fd44 (Cursor, 14:58), and the answer was neither 5b1e213 nor 338a9a7",
            "answer": "The 'new' arms of the first pass straddled an UNCOMMITTED change in the working tree - the AdaLN "
                      "tables made once a job. A receipt's core.commit is the HEAD, not the tree, so the arms looked as if "
                      "they straddled 5b1e213 (CONVERT_ROWS) whose own price (~2 s a job) could not cover the 15.4 s a job "
                      "measured. The 8x arithmetic gap I flagged was the dirty tree, exactly as suspected.",
            "same_binary_pairs": "off/on at one commit, only ZETHUS_H3_ADALN_AHEAD differing: 22f 3.747 -> 1.907 and 3.747 -> "
                                 "1.925 (-49%); 124f 12.686 -> 9.495 and 12.495 -> 9.892 (-25%/-21%). Latents bit-identical "
                                 "to the pre-change digests in all 14 whole jobs, the off arms included.",
            "lesson_for_this_record": "pair receipts that share one commit and differ only by an env flag are the only ones "
                                      "that cannot lie about what ran; a delta across two commits supersedes nothing "
                                      "unless the tree is stated clean.",
        },
        {
            "question": "Is the 175-frame FastH3 number affected by the stage-2 change?",
            "status": "RESOLVED: unaffected, and now measured rather than argued",
            "answer": "By construction the plan is a no-op for a curves model (plan_steps returns before it stores one and "
                      "can_prefetch() is true for FastH3 as before; a unit test pins blocks-1 streamed ahead with the same "
                      "values). Measured: z153_s2_fh3_dev_1 11.655 s steady with the digests of the pinned native_w8a8_final "
                      "run, against 11.647 s for the mean of z153_cr_dev_{1,2}, the final stage-3 tree. Unchanged.",
        },
    ],
    "open_questions": [
        {
            "question": "Does a parallel copy into the pinned staging ring help at 22 frames?",
            "detail": "At 22 frames the step looks bound by the host's copy of the 19 GB the other four layers still stream: "
                      "~10 GB/s over 1.9 s of a 1.92 s step. The z153_pf_* arms (15:19-15:22) are that experiment and they do "
                      "NOT separate: off/on 2.011/1.934 then 1.931/1.940, and the two pairs disagree in sign, so the pair "
                      "delta is -0.077 and +0.009 s against an off-arm spread of 0.08 s. Their first steps span 4.999 to "
                      "47.442 s, which is load and staging, not the copy. Read: no measured win at 22 frames yet.",
            "how_to_settle": "more repetitions of the same-binary pair, or a kernel-level copy measurement (the host copy and "
                             "the GPU work are serialised in the step, so a win should show as a shorter step, not as a "
                             "higher copy throughput), and the first step kept out of every figure.",
            "owner": "Agent-Native-Core (Cursor)",
        },
    ],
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
        "Step 1 is not a step. In the same-binary pairs the first step runs 0.7-1.4 s longer on the AdaLN arm because it "
        "builds the tables, and in the pf arms it spans 4.999 to 47.442 s. Any mean that includes step 1 mixes load with "
        "work and must not be compared.",
        "Memory side, for the record: the 175f FastH3 arm peaks at 10,506 MB dedicated in the core and 3,755 MB in the "
        "worker; the 124f FL2VA arm at 8,080 MB and 3,755 MB; the 22f arm at 3,172 MB and 2,958 MB. Every arm is far under "
        "the 20,876 MB cap. The AdaLN tables cost +424 MB of core peak at 22f (2,748 -> 3,172) and the pinned staging ring "
        "takes the raw shared reading from 49.8 to 116.1 MB, under the 256 MiB runtime floor, so the judged spill stays "
        "0.0 MB.",
    ],
    "not_claimed": [
        "No speed claim on either frozen baseline. tools/baselines/h3_fasth3_omni_short.json and "
        "tools/baselines/ltx25_uncensored_short.json are workload and tolerance records; this file does not move them.",
        "No cumulative 'from 12.8 s to 11.5 s' figure is asserted as a sum of cuts; the receipt-backed statement is the set "
        "of paired deltas plus the current absolute arm.",
        "The stage-3 'sub-10 s' aspiration is not retracted by this record either - it is reported as not met, with the "
        "GEMM-ceiling argument that says why, and the restated end of ~11.3 s.",
        "No e2e_verified and no qualification file is claimed for any of this; the Z-148 latent-gate ruling is still open.",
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
    print(f"  {p['cut']:30} {p['off_steady_s']:8.3f} -> {p['on_steady_s']:8.3f}  {p['delta_s']:+7.3f} s  {p['pct']:+6.1f}%")
