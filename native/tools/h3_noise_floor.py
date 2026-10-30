#!/usr/bin/env python3
"""How far FastH3's latents move under noise no correct implementation can avoid (Z-148): the table behind the latent gate's calibration.

The gate of tools/baselines/h3_fasth3_omni_short.json asks the native core's latents to sit at video/audio cosine >= 0.95 from the
legacy engine's, with the std within 0.4% and the abs max within 7.4%. Those bounds were taken from FL2VA's dense pair (0.959). FastH3 runs a
90% sparse attention (VSA: the top 21 of 208 key tiles per query tile) inside an 8 step student, and the question this tool answers is how far
that function moves when the engine is run again with numerical noise of the size two correct implementations leave between them.

The perturbed runs come from the legacy session with the shim's noise on (native/tools/gateway_session/legacy_session.ps1 -EngineNoise <sigma>,
engine_attention_shim/sitecustomize.py): every block's output is multiplied by (1 + sigma N(0,1)) in float32 and rounded back to bf16. A stream
value is already a bf16 number, so noise under half an ulp (0.2 to 0.4% of the value) rounds back to it: at sigma 1e-4 and 2e-4 not one of the 112
million values of a block's stream moves and the run is bit-identical (measured on a unit normal stream, and the 1e-4 run is). At 4e-4 five values
per block move one ulp, about 250 in a whole forward, and the run is already in the noise floor's distribution; at 1.6e-3 (the size of one bf16
rounding) about one value in ten moves. One ulp, anywhere, is enough: every later rounding then differs a little, and the 8 step student with a
90% sparse attention turns that into the spread this tool tabulates.

Each --pair is LABEL CANDIDATE ANCHOR; a side is a legacy dump (.pt with 'video' and 'audio') or VIDEO.safetensors,AUDIO.safetensors. Everything is
measured with h3_latent_compare.measure, the function the gate's own receipt uses.

  python native/tools/h3_noise_floor.py --out native/tests/data/h3_fasth3_noise_floor.json \
      --pair "engine + noise 0.0016 seed 1" Temp/golden/h3_fasth3_legacy_noise0016_latents.pt Temp/golden/h3_fasth3_omni_short_latents.pt \
      --pair "native W8A8" Temp/golden/native_w8a8_final_video_latent.safetensors,Temp/golden/native_w8a8_final_audio_latent.safetensors Temp/golden/h3_fasth3_omni_short_latents.pt
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_latent_compare as compare  # noqa: E402

SCHEMA = "zethus.native.h3_noise_floor/1"
NOTE = ("FastH3 Omni, the frozen job (832x480, 175 frames, seed 1234, 8 steps). 'engine + noise' is the legacy engine re-run with a seeded relative "
        "noise (sigma) on every block's output, rounded back to bf16 (native/tools/gateway_session/legacy_session.ps1 -EngineNoise); sigma 1e-4 "
        "leaves every bf16 value as it was (bit-identical), 4e-4 moves about five values per block by one ulp, 1.6e-3 about one in ten. "
        "'VSA' pairs are held to the legacy VSA anchor (tools/baselines/h3_fasth3_omni_short.json), 'dense' pairs to the legacy engine forced "
        "to dense flash attention. The gate block is the bounds the baseline asks of the native core today.")


def load(spec: str) -> dict:
    if "," in spec:
        video, audio = spec.split(",", 1)
        return {"video": compare.read_safetensors(Path(video), "video", None)[0], "audio": compare.read_safetensors(Path(audio), "audio", None)[0]}
    return compare.read_anchor(Path(spec))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=3, action="append", metavar=("LABEL", "CANDIDATE", "ANCHOR"), required=True)
    ap.add_argument("--out", default="", help="write the numbers as JSON")
    args = ap.parse_args()

    rows = []
    anchors: dict[str, dict] = {}
    print(f"{'pair':<44} {'video cos':>9} {'audio cos':>9} {'video rel L2':>12} {'audio rel L2':>12} {'std rel dev':>11} {'abs max rel dev':>15}")
    for label, candidate_spec, anchor_spec in args.pair:
        anchor = anchors.setdefault(anchor_spec, load(anchor_spec))
        candidate = load(candidate_spec)
        t = compare.measure(candidate["video"], candidate["audio"], anchor)
        row = {"label": label, "candidate": candidate_spec, "anchor": anchor_spec,
               "cosine_video": t["latent_cosine_video"], "cosine_audio": t["latent_cosine_audio"],
               "rel_l2_video": t["latent_rel_l2_video"], "rel_l2_audio": t["latent_rel_l2_audio"],
               "std_rel_dev": t["latent_std_rel_dev"], "abs_max_rel_dev": t["latent_abs_max_rel_dev"],
               "identical": bool(t["digest_equal_video"] and t["digest_equal_audio"])}
        rows.append(row)
        print(f"{label:<44} {row['cosine_video']:>9.4f} {row['cosine_audio']:>9.4f} {row['rel_l2_video']:>12.4f} {row['rel_l2_audio']:>12.4f} "
              f"{row['std_rel_dev']:>11.5f} {row['abs_max_rel_dev']:>15.5f}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"schema": SCHEMA, "note": NOTE,
                                   "gate": {"cosine_floor": compare.COSINE_FLOOR, "std_rel_dev_bound": compare.STD_REL_DEV_BOUND,
                                            "abs_max_rel_dev_bound": compare.ABS_MAX_REL_DEV_BOUND},
                                   "pairs": rows}, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
