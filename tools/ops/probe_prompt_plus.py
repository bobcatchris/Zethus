"""GPU probe (text only, one process, nothing else on the card): what Prompt+ writes for a transparent cut-out.

Loads the Prompt+ language model once, then writes rewrites of the same requests under different writer
instructions and reports how much of each rewrite describes a setting (room, window, shelves, bokeh...) behind
the subject. A cut-out has no setting; a rewrite that invents one is drawn opaque by the image model, which
paints whatever the prompt describes (measured: a cafe interior came out 97 % opaque).

    python tools/ops/probe_prompt_plus.py [--seeds 1 2] [--variants generation appended target]

Rule 1: refuses to run while a Zethus gateway or worker is alive, and refuses when another process holds the
card (``tools/ops/gpu_lease.py status``). Receipt: outputs/receipts/prompt_plus_cutout_probe.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMP = ROOT / "Temp"
TEMP.mkdir(exist_ok=True)
for key in ("TEMP", "TMP", "TMPDIR"):
    os.environ[key] = str(TEMP)
os.environ.setdefault("PYTHONUNBUFFERED", "1")
sys.path.insert(0, str(ROOT / "backend"))

PROMPTS = [
    "a friendly robot barista pouring latte art",
    "a golden retriever puppy",
    "a cozy cabin in a snowy forest",
    "a vintage brass typewriter on a cluttered writing desk",
    "a wizard casting a fire spell",
    "a bowl of ramen with a soft egg",
]

# the instructions tried before the cut-out paragraph existed: the image model's own, with one rule appended
APPENDED_RULE = ("\nThis image is a CUT-OUT on a transparent background. Describe the subject and whatever it holds "
                 "or touches, with its materials, colors and lighting, and nothing around it: write no room, "
                 "scenery, ground, horizon, sky, backdrop or background figures, because everything behind the "
                 "subject is transparent.")

SETTING = re.compile(
    r"\b(caf[eé]s?|rooms?|scenery|landscapes?|windows?|walls?|floors?|ground|sky|horizon|shelf|shelves|tables?|"
    r"counters?|countertops?|desks?|bokeh|blurred|patrons|atmosphere|interiors?|streets?|forests?|gardens?|"
    r"kitchens?|studios?|backdrops?|surroundings?|environment)\b", re.IGNORECASE)
# phrases that are the cut-out itself, not a setting
ALLOWED = re.compile(r"(transparent|clear|empty|plain)\s+(background|backdrop)|background\s+(is|remains|stays)\s+"
                     r"(fully\s+|completely\s+)?transparent|no\s+(room|scenery|background|backdrop|ground|setting)"
                     r"[^.]*", re.IGNORECASE)


def zethus_processes() -> list[str]:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object "
         "{ $_.CommandLine -match 'uvicorn app\\.main|multiprocessing\\.spawn|app\\.engine' } | "
         "ForEach-Object { $_.ProcessId }"], capture_output=True, text=True).stdout.split()
    return out


def setting_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in SETTING.finditer(ALLOWED.sub(" ", text))]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--variants", nargs="+", default=["generation", "appended", "target"],
                        choices=["generation", "appended", "target"])
    parser.add_argument("--prompts", type=int, default=len(PROMPTS), help="how many of the built-in requests to use")
    args = parser.parse_args()

    live = zethus_processes()
    if live:
        print(f"[rule 1] a Zethus process is alive (pid {', '.join(live)}); stop it first")
        return 2
    lease = subprocess.run([sys.executable, str(HERE / "gpu_lease.py"), "status"],
                           capture_output=True, text=True)
    if lease.returncode == 3:   # a live lease or another process holds GPU memory
        print("[rule 1] the card is not free:")
        print(lease.stdout.strip() or lease.stderr.strip())
        return 2

    from app.engine import engine_bridge, prompt_plus
    engine_bridge.set_environment_defaults()
    engine_bridge.prepare_environment()
    from models.qwen21.enhancer import GENERATION

    texts = {"generation": GENERATION, "appended": GENERATION + APPENDED_RULE,
             "target": prompt_plus.instructions(cutout=True)}
    started = time.perf_counter()
    res = prompt_plus._load()
    model, manager = res[0], res[1]
    image_caption_model = res[2] if len(res) > 2 else None
    print(f"[load] language model ready in {time.perf_counter() - started:.1f} s")
    rows = []
    try:
        for variant in args.variants:
            for prompt in PROMPTS[:args.prompts]:
                for seed in args.seeds:
                    tokens_reported = [0]
                    def on_progress(done, total, title):
                        tokens_reported[0] = done
                    t0 = time.perf_counter()
                    written = prompt_plus._write(model, engine_bridge.rgba_prompt(prompt), seed, texts[variant],
                                                 on_progress=on_progress)
                    dt = time.perf_counter() - t0
                    words = setting_words(written)
                    tok_s = round(tokens_reported[0] / dt, 1) if dt > 0 and tokens_reported[0] > 0 else 0.0
                    row = {"variant": variant, "prompt": prompt, "seed": seed, "seconds": round(dt, 2),
                           "words": len(written.split()), "tokens": tokens_reported[0], "tok_per_s": tok_s,
                           "setting_words": words,
                           "opens_trained": written.startswith(engine_bridge.RGBA_LEAD),
                           "closes_trained": written.endswith(engine_bridge.RGBA_TAIL), "text": written}
                    rows.append(row)
                    print(f"[{variant:10s}] seed {seed} {row['words']:3d} words ({tokens_reported[0]} tokens, {tok_s} tok/s in {dt:.2f}s) "
                          f"setting words {len(words):2d} {sorted(set(words))}  | {prompt}")
    finally:
        prompt_plus._release(model, manager, image_caption_model)

    print("\nsummary (mean setting words per rewrite, mean length, mean throughput, opens/closes with the trained lines):")
    for variant in args.variants:
        mine = [r for r in rows if r["variant"] == variant]
        if not mine:
            continue
        print(f"  {variant:10s} setting words {sum(len(r['setting_words']) for r in mine) / len(mine):5.2f} | "
              f"words {sum(r['words'] for r in mine) / len(mine):6.1f} | "
              f"tok/s {sum(r.get('tok_per_s', 0) for r in mine) / len(mine):5.1f} | "
              f"open {sum(r['opens_trained'] for r in mine)}/{len(mine)} close {sum(r['closes_trained'] for r in mine)}/{len(mine)}")
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    path = receipts / "prompt_plus_cutout_probe.json"
    path.write_text(json.dumps({"seeds": args.seeds, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"receipt: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
