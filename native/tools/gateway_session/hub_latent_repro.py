"""CPU-only repro of Z-137: a latent_frame event that names a file path kills the telemetry hub's pump.

Uses the repo's own decoder (messages.event_to_dict) and the repo's own TelemetryHub.ingest; no GPU, no core.
The first line shows what the native core used to send (a path payload; core fixed in c9b02c4), the second what
the hub can show (an inline WebP). The hub's pump awaits ingest with no guard, so the first line ends the pump."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from app.engine.ipc import messages  # noqa: E402
from app.ws.telemetry import TelemetryHub  # noqa: E402

for label, payload in (("path payload (what the core sent)", {"path": r"outputs\jobs\x\latent_stage1.safetensors"}),
                       ("inline WebP (what the hub can show)", {"inline_bytes": b"RIFF\x00\x00\x00\x00WEBPVP8 x"})):
    decoded = messages.event_to_dict({"name": "latent_frame", "job_id": "job-x",
                                      "latent_frame": {"step": 8, "frame_idx": 0, "payload": payload}})
    print(f"{label}: decoded event keys = {sorted(decoded)}")
    try:
        asyncio.run(TelemetryHub().ingest(decoded))
        print("   hub.ingest: ok")
    except Exception as exc:  # noqa: BLE001
        print(f"   hub.ingest RAISES {type(exc).__name__}: {exc}  -> TelemetryHub.pump has no guard: the pump task ends here")
