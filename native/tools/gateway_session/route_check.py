"""CPU-only: what the gateway's own routing says, given the core that is actually answering the pipe.

Run while a core is up. Uses the repo's code as it is (no shim): connected_core_capabilities() is the same
handshake the dispatch seam calls per job, and route_for() is the same decision. Exit 0 only when the
decision is the hybrid route for the frozen model.

    python route_check.py                                    # the LTX 2.5 distilled model of the Z-094 ratification
    python route_check.py --model MiniMax-H3-FL2VA_int8_convrot   # the H3 model of the Z-147 exit pair

The route table is the repository's, unless ZETHUS_NATIVE_ROUTES names another (provisional_routes.py writes one)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from app.engine import engine_bridge as eb  # noqa: E402

DEFAULT_MODEL = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
HARDWARE = {"backend": "rocm", "device": "AMD Radeon RX 7900 XTX", "gpu": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--model", default=DEFAULT_MODEL, help="the model id whose route to check")
args = parser.parse_args()
MODEL = args.model

caps = eb.connected_core_capabilities(timeout_s=3.0, refresh=True) if hasattr(eb, "connected_core_capabilities") else None
if caps is None:
    from app.engine.ipc import connected_core_capabilities
    caps = connected_core_capabilities(timeout_s=3.0, refresh=True)
print("core capabilities (model.*):", json.dumps({k: v for k, v in (caps or {}).items() if k.startswith("model.")}))
family = eb.resolve_family(MODEL)
decision = eb.route_for(MODEL, family, hardware=HARDWARE, core_capabilities=caps)
print("route decision:", json.dumps(decision.as_dict()))
ok = decision.mode == "hybrid"
print("ROUTE CHECK:", "hybrid, as promoted" if ok else f"NOT hybrid ({decision.mode}): {decision.reason}")
sys.exit(0 if ok else 1)
