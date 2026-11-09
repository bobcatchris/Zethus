# NOT RUN: this is a GPU test (Z-692 row 10). Run it only inside a GPU window on the board's lease.
#
# Question: on the LTX hybrid native route (ltx25_distilled), does a job with Prompt+ (prompt_enhancer) on
# get its rewrite applied by the engine, or is it dropped silently?
#
# Pass: the receipt says prompt_enhancer_applied is true and a rewritten prompt is present, OR the Studio's
#       route note for Prompt+ is shown (the run was sent to the worker with a reason).
# Fail: the receipt says prompt_enhancer_applied is false with no note (a silent drop).
#
# Fields to confirm against frontend/src/lib/gateway.ts before the run: the generate route, `prompt_enhancer`,
# and the receipt keys. The Studio's Prompt+ worker line is the `promptPlusRunsOnWorker` decision in
# frontend/src/lib/routeLimits.ts; for ltx25_distilled that decision is false, so the pass must come from the
# receipt, not from the note.
import json
import os
import sys
import urllib.request

GATEWAY = os.environ.get("ZETHUS_GATEWAY", "http://127.0.0.1:8000")
MODEL_ID = os.environ.get("ZETHUS_PROBE_MODEL", "ltx25_distilled")


def generate(payload: dict) -> dict:
    req = urllib.request.Request(
        f"{GATEWAY}/api/v1/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60 * 30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    payload = {
        "model_id": MODEL_ID,
        "prompt": "a red kite over a grey harbour, slow pan",
        "prompt_enhancer": True,
        "kind": "video",
    }
    receipt = generate(payload)
    applied = bool(receipt.get("prompt_enhancer_applied"))
    rewritten = receipt.get("prompt_used") or receipt.get("rewritten_prompt")
    notes = receipt.get("notes") or []
    print(json.dumps({"prompt_enhancer_applied": applied, "has_rewrite": bool(rewritten), "notes": notes}, indent=2))
    if applied and rewritten:
        print("PASS  Prompt+ applied on the LTX hybrid route")
        return 0
    if notes:
        print("PASS  Prompt+ not applied, but the run says why (route note present)")
        return 0
    print("FAIL  Prompt+ dropped silently on the LTX hybrid route")
    return 1


if __name__ == "__main__":
    sys.exit(main())
