"""RED-LIGHT: Prompt+ (the prompt designer) must actually execute on the native core when one is
connected. worker.py checked `client.peer_capabilities`, but ZethusCoreClient exposes `.capabilities`;
the AttributeError was swallowed and every enhance job silently ran the Python worker instead.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def main() -> int:
    worker = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    check("A  worker reads the command list from client.capabilities",
          'client.capabilities.get("commands", "")' in worker and "client.peer_capabilities" not in worker)
    engine = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8")
    q9 = (ROOT / "native" / "core" / "src" / "qwen9b_text.cpp").read_text(encoding="utf-8")
    q9_test = (ROOT / "native" / "tests" / "core" / "qwen9b_text_test.cpp").read_text(encoding="utf-8")
    check("B  native core advertises enhance_prompt only with the checkpoint, pinned by the oracle test",
          (('add("commands", prompt_enhancer_carried' in engine
            and '"generate,cancel,settings,ping,shutdown,enhance_prompt"' in engine)
           or ('if (prompt_enhancer_carried) cmds += ",enhance_prompt";' in engine
               and 'add("commands", std::move(cmds));' in engine))
          and '"generate,cancel,settings,ping,shutdown"' in engine)
    check("B  the advertisement rides the prompt.enhancer claim (receipts ladder)",
          "qualification_for(kPromptEnhancerStageName)" in engine)
    check("B  qwen9b now loads the Q4_K_M GGUF (real weights, not fabricated)",
          "GgufFile::open" in q9 and "Q4_K_M" in q9 and "dequantize_q4_k" in q9)
    check("B  the decoder runs real hybrid layers, not a PRNG",
          "rng() % 1000" not in q9 and "forward_token" in q9 and "ssm_out" in q9)
    check("B  parity with the real engine is pinned: the ORACLE prefill test exists and gates",
          "ORACLE_prefill_matches_the_real_engine" in q9_test and "cos_hidden > 0.99" in q9_test
          and "nat_top.front().second == ref_top.front().second" in q9_test)

    client_src = (ROOT / "backend" / "app" / "engine" / "ipc" / "native_client.py").read_text(encoding="utf-8")
    check("C  ZethusCoreClient exposes .capabilities from the events channel",
          "self.capabilities" in client_src and "self.capabilities: dict[str, str] = dict(events.peer_capabilities" in client_src)
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
