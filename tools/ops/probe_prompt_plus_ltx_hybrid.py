# NOT RUN: this is a GPU test (Z-692 row 10). Run it only inside a GPU window on the board's lease.
#
# Question: on the LTX hybrid native route (ltx25_distilled), does a job with Prompt+ on get its rewrite applied by the
# engine, or is it served without it and say nothing?
#
# How the gateway answers (checked against the code, not guessed):
#   - Port: config.API_PORT = ZETHUS_PORT, default 31100 (backend/app/config.py:552). Not 8000.
#   - POST /api/v1/generate starts a job. Its reply is {"job_id": ..., "status": "queued"} (gateway.ts dispatchGenerate
#     reads job_id from it). It is NOT the receipt.
#   - The outcome is read from GET /api/v1/jobs/{job_id} (main.py job_detail; gateway.ts readJobRecord). The record's
#     `result` object carries the engine's outcome (engine_bridge.py 882-891 builds prompt_enhancer_applied,
#     prompt_used, notes). gateway.ts types `result` as an open record, so these three keys are confirmed from the engine
#     side, not from the gateway's types.
#   - Prompt+ on the wire: `prompt_enhancer: "T"` (gateway.ts dispatchGenerate), a string, not a boolean.
#
# Pass (only one of these):
#   1. result.prompt_enhancer_applied is true AND result.prompt_used is a string that differs from the typed prompt; or
#   2. the job's notes include a note that names Prompt+ (the Prompt+ note itself), so the run says it did not apply it.
# Fail: anything else, including a non-empty notes list that does not name Prompt+ (a silent drop with other notes).
import json
import os
import sys
import time
import urllib.error
import urllib.request

PORT = os.environ.get("ZETHUS_PORT", "31100")
GATEWAY = os.environ.get("ZETHUS_GATEWAY", f"http://127.0.0.1:{PORT}")
MODEL_ID = os.environ.get("ZETHUS_PROBE_MODEL", "ltx25_distilled")
PROMPT = "a red kite over a grey harbour, slow pan"
TERMINAL_WAIT_S = 60 * 40
POLL_S = 5


def _call(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{GATEWAY}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def submit() -> str:
    body = {
        "model_id": MODEL_ID,
        "prompt": PROMPT,
        "negative_prompt": "",
        "steps": 0,
        "cfg": 0,
        "denoising_strength": 1.0,
        "teacache": False,
        "prompt_enhancer": "T",
    }
    reply = _call("POST", "/api/v1/generate", body)
    job_id = reply.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise RuntimeError(f"the generate reply names no job_id: {reply}")
    return job_id


def wait_for_record(job_id: str) -> dict:
    deadline = time.time() + TERMINAL_WAIT_S
    while True:
        record = _call("GET", f"/api/v1/jobs/{job_id}")
        status = str(record.get("status", ""))
        if status not in ("queued", "running", "started", ""):
            return record
        if time.time() > deadline:
            raise TimeoutError(f"job {job_id} did not finish in {TERMINAL_WAIT_S}s (last status {status!r})")
        time.sleep(POLL_S)


def verdict(record: dict) -> tuple[bool, str]:
    result = record.get("result") or {}
    applied = result.get("prompt_enhancer_applied") is True
    rewritten = result.get("prompt_used")
    notes = result.get("notes") or []
    if record.get("status") not in (None, "completed", "done", "succeeded"):
        return False, f"the job did not complete (status {record.get('status')!r}, error {record.get('error')!r})"
    if applied and isinstance(rewritten, str) and rewritten != PROMPT:
        return True, "PASS  Prompt+ applied on the LTX hybrid route (the rewrite differs from the typed prompt)"
    prompt_note = [n for n in notes if isinstance(n, str) and "Prompt+" in n]
    if prompt_note:
        return True, f"PASS  Prompt+ not applied, and the run's own note says so: {prompt_note[0]!r}"
    return False, "FAIL  Prompt+ dropped silently on the LTX hybrid route (no applied rewrite and no Prompt+ note)"


def main() -> int:
    try:
        job_id = submit()
        record = wait_for_record(job_id)
    except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
        print(f"FAIL  the probe could not finish: {exc}")
        return 1
    ok, text = verdict(record)
    summary = {
        "job_id": job_id,
        "status": record.get("status"),
        "prompt_enhancer_applied": (record.get("result") or {}).get("prompt_enhancer_applied"),
        "notes": (record.get("result") or {}).get("notes"),
    }
    print(json.dumps(summary, indent=2))
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
