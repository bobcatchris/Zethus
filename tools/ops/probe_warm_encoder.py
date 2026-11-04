"""The warm text encoder (CUDA, opt-in with ZETHUS_WARM_ENCODER=1): a cold text encode that keeps its encoder instead of spawning a child.

The cold encode of a hybrid job runs in a child process because the HIP runtime keeps an encoder's committed segments
until the process exits (Z-343). The CUDA runtime does not, so on a CUDA worker that was asked for it (``ZETHUS_WARM_ENCODER=1``;
off on every host without it, the owner's call of msg-16) the encoder stays in the worker between jobs and a new prompt costs
its forward pass. What has to hold, and what this probe pins on the CPU with a stand-in for torch and for the encoder:

  * it is off unless ``ZETHUS_WARM_ENCODER`` says on, on every host OS, and it is never taken on a HIP runtime or without a
    CUDA device;
  * the encoder is built once and reused for every later prompt (and its load share reads 0.0 after the first);
  * the card is handed back after every encode (the memory manager's ``unload_all``, the allocator's ``empty_cache``);
  * a changed memory profile builds it again, a second family replaces the first, a resident pipeline loading releases it;
  * the idle timer releases it, a busy encoder is never released from under its pass, a failed pass is not kept;
  * a host short of memory, or an encode already running, takes the child (the dispatch falls to ``_encode_text_via_child``).

    python tools/ops/probe_warm_encoder.py
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class Calls:
    def __init__(self) -> None:
        self.builds = 0
        self.releases = 0
        self.unloads = 0
        self.empty_cache = 0
        self.encodes = 0


def fake_torch(calls: Calls, *, cuda: bool = True, hip: str | None = None):
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip=hip)
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda, synchronize=lambda: None,
                                       empty_cache=lambda: setattr(calls, "empty_cache", calls.empty_cache + 1))
    torch.get_default_device = lambda: "cpu"
    torch.set_default_device = lambda _device: None

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False
    torch.no_grad = _NoGrad
    return torch


class FakeOffload:
    def __init__(self, calls: Calls) -> None:
        self.calls = calls

    def release(self) -> None:
        self.calls.releases += 1

    def unload_all(self) -> None:
        self.calls.unloads += 1


def main() -> int:
    from app import config
    from app.engine import engine_bridge as eb

    calls = Calls()
    saved_env = {k: os.environ.get(k) for k in ("ZETHUS_WARM_ENCODER", "ZETHUS_WARM_ENCODER_IDLE_S",
                                                "ZETHUS_WARM_ENCODER_MIN_AVAILABLE_GIB")}
    saved_modules = {"torch": sys.modules.get("torch")}
    sys.modules["torch"] = fake_torch(calls)
    family = "ltx25_uncensored_v1.1-Q6_K"

    gate = threading.Event()
    hold = {"on": False, "fail": False}

    def build(family_name: str, note=None):
        calls.builds += 1
        return object(), FakeOffload(calls), 5000.0 + calls.builds

    def encode_raw(encoder, prompt, negative, family_name, load_ms):
        calls.encodes += 1
        if hold["on"]:
            gate.wait(5.0)
        if hold["fail"]:
            raise RuntimeError("the pass failed")
        return {"text_hidden_states": prompt, "family": family_name, "encoder_load_ms": load_ms}

    eb._build_text_only_encoder = build
    eb._encode_raw_states = encode_raw
    eb._host_available_gib = lambda: 40.0
    eb.prepare_environment = lambda: {}                          # the heavy kernel/quant wiring is not under test
    eb.FAMILY_SPECS.setdefault(family, {"kind": "video", "files": {"text_encoder": "x"}})

    try:
        # A. opt-in on every host OS (msg-16): off unless the variable says on; never on HIP; never without a device
        saved_platform = sys.platform
        try:
            for host in ("linux", "win32"):
                sys.platform = host
                os.environ.pop("ZETHUS_WARM_ENCODER", None)
                check(f"A1. the warm encoder is off by default on a CUDA runtime ({host})", eb.warm_encoder_wanted() is False)
                for off in ("0", "off", "false", "no", " OFF ", "maybe", ""):
                    os.environ["ZETHUS_WARM_ENCODER"] = off
                    check(f"A1b. ZETHUS_WARM_ENCODER={off!r} is off ({host})", eb.warm_encoder_wanted() is False)
                for on in ("1", "on", "true", "yes", " ON "):
                    os.environ["ZETHUS_WARM_ENCODER"] = on
                    check(f"A2. ZETHUS_WARM_ENCODER={on!r} asks for it on a CUDA runtime ({host})", eb.warm_encoder_wanted() is True)
        finally:
            sys.platform = saved_platform
        sys.platform = "linux"
        try:
            sys.modules["torch"] = fake_torch(calls, hip="6.4")
            os.environ["ZETHUS_WARM_ENCODER"] = "1"
            check("A3. a HIP runtime never takes it, whatever the variable says", eb.warm_encoder_wanted() is False)
            os.environ.pop("ZETHUS_WARM_ENCODER", None)
            check("A3b. nor does it by default", eb.warm_encoder_wanted() is False)
            sys.modules["torch"] = fake_torch(calls, cuda=False)
            check("A4. no CUDA device never takes it", eb.warm_encoder_wanted() is False)
        finally:
            sys.platform = saved_platform
        sys.modules["torch"] = fake_torch(calls)
        sys.platform = "linux"                                        # B..J run on a Linux CUDA runtime, whatever the host
        os.environ["ZETHUS_WARM_ENCODER"] = "1"
        os.environ["ZETHUS_WARM_ENCODER_IDLE_S"] = "0"            # no timer in B..G; H sets its own

        # B. built once, reused for every later prompt; the load share reads zero after the first
        first = eb._encode_text_warm(family, "a fox on a hill", "", None)
        second = eb._encode_text_warm(family, "a gull over a bay", "", None)
        third = eb._encode_text_warm(family, "a train in snow", "", None)
        check("B1. the encoder is built once for three prompts", calls.builds == 1, f"builds {calls.builds}")
        check("B2. the first encode carries the load share, the later ones read 0.0",
              first["encoder_load_ms"] > 0.0 and second["encoder_load_ms"] == 0.0 and third["encoder_load_ms"] == 0.0,
              f"{first['encoder_load_ms']} / {second['encoder_load_ms']} / {third['encoder_load_ms']}")
        check("B3. each encode saw its own prompt", (first["text_hidden_states"], third["text_hidden_states"]) ==
              ("a fox on a hill", "a train in snow"))
        state = eb.warm_encoder_state()
        check("B4. the state names the family, the profile and 3 encodes",
              state.get(family, {}).get("encodes") == 3 and state[family]["busy"] is False, str(state))

        # C. the card is handed back after every encode
        check("C1. unload_all ran after every encode", calls.unloads == 3, f"unloads {calls.unloads}")
        check("C2. the allocator's cache was emptied after every encode", calls.empty_cache >= 3, f"empty_cache {calls.empty_cache}")
        check("C3. nothing was released while the encoder is kept", calls.releases == 0, f"releases {calls.releases}")

        # D. a changed memory profile builds it again
        config.set_memory_profile(2)
        eb._encode_text_warm(family, "p", "", None)
        check("D1. a changed memory profile builds the encoder again (and drops the old one)",
              calls.builds == 2 and calls.releases == 1, f"builds {calls.builds}, releases {calls.releases}")
        config.set_memory_profile(None)
        eb._encode_text_warm(family, "p", "", None)
        check("D2. putting the profile back builds it again, once", calls.builds == 3, f"builds {calls.builds}")

        # E. a second family replaces the first: one warm encoder at a time
        other = "ltx23_distilled"
        eb.FAMILY_SPECS.setdefault(other, {"kind": "video", "files": {"text_encoder": "y"}})
        releases_before = calls.releases
        eb._encode_text_warm(other, "q", "", None)
        check("E1. a second family's encoder replaces the first",
              list(eb.warm_encoder_state()) == [other] and calls.releases == releases_before + 1,
              str(list(eb.warm_encoder_state())))

        # F. a resident pipeline loading releases it
        class _Cache(eb.PipelineCache):
            pass
        cache = _Cache()
        eb._LOADERS[family] = lambda note, adapters=None: {"pipe": {}, "offloadobj": None}
        eb._LOADERS[other] = eb._LOADERS[family]
        before = calls.releases
        cache.ensure(other)
        check("F1. PipelineCache.ensure releases the warm encoder before it loads a pipeline",
              eb.warm_encoder_state() == {} and calls.releases == before + 1, str(eb.warm_encoder_state()))
        cache.release()

        # G. busy is never released; a failed pass is not kept
        hold["on"] = True
        started = threading.Event()
        box: dict = {}

        def slow() -> None:
            started.set()
            box["result"] = eb._encode_text_warm(family, "slow", "", None)
        worker = threading.Thread(target=slow)
        worker.start()
        started.wait(2.0)
        time.sleep(0.2)
        dropped = eb.release_warm_encoders()
        second_while_busy = eb._encode_text_warm(family, "second", "", None)
        check("G1. a release while the pass runs drops nothing", dropped == 0 and family in eb.warm_encoder_state(),
              f"dropped {dropped}")
        check("G2. an encode asked while one is running takes the child (None)", second_while_busy is None)
        gate.set()
        worker.join(5.0)
        hold["on"] = False
        check("G3. the pass that was running finishes and keeps the encoder",
              box.get("result", {}).get("text_hidden_states") == "slow" and family in eb.warm_encoder_state())
        hold["fail"] = True
        raised = False
        try:
            eb._encode_text_warm(family, "boom", "", None)
        except RuntimeError:
            raised = True
        hold["fail"] = False
        check("G4. a failed pass raises and the encoder is not kept", raised and eb.warm_encoder_state() == {},
              str(eb.warm_encoder_state()))

        # H. the idle timer releases it; use resets it
        os.environ["ZETHUS_WARM_ENCODER_IDLE_S"] = "0.6"
        eb._encode_text_warm(family, "idle", "", None)
        time.sleep(0.3)
        eb._encode_text_warm(family, "idle again", "", None)       # resets the timer
        time.sleep(0.35)
        kept = family in eb.warm_encoder_state()
        time.sleep(0.8)
        gone = eb.warm_encoder_state() == {}
        check("H1. use resets the idle timer; after the idle time the encoder is released", kept and gone,
              f"kept at 0.65 s: {kept}, gone at 1.45 s: {gone}")
        os.environ["ZETHUS_WARM_ENCODER_IDLE_S"] = "0"

        # I. a host short of memory takes the child; an encoder already kept does not need the memory again
        eb._host_available_gib = lambda: 4.0
        builds_before = calls.builds
        low = eb._encode_text_warm(family, "low", "", None)
        check("I1. under the memory floor a new encoder is not built (None: the child)", low is None and calls.builds == builds_before)
        eb._host_available_gib = lambda: 40.0
        eb._encode_text_warm(family, "again", "", None)
        eb._host_available_gib = lambda: 4.0
        kept_run = eb._encode_text_warm(family, "kept", "", None)
        check("I2. an encoder already kept keeps serving when the host gets tight", kept_run is not None
              and kept_run["text_hidden_states"] == "kept")
        eb._host_available_gib = lambda: 40.0
        eb.release_warm_encoders()

        # J. the dispatch: warm when asked and the worker has no pipeline, the child otherwise
        sentinel = {"via": "child"}
        eb._encode_text_via_child = lambda *a, **k: sentinel
        job = {"model_id": family, "prompt": "dispatch", "job_id": "j1"}
        eb.resolve_family = lambda _model: family
        for cache_instance in list(eb.PipelineCache._instances):
            cache_instance.key = None
            cache_instance.handle = None
        warm = eb._encode_text_hidden_states_worker(job, None)
        check("J1. the dispatch takes the warm encoder when it is wanted and no pipeline is resident",
              warm.get("text_hidden_states") == "dispatch", str(warm)[:100])
        os.environ["ZETHUS_WARM_ENCODER"] = "0"
        off = eb._encode_text_hidden_states_worker(job, None)
        check("J2. with ZETHUS_WARM_ENCODER=0 the dispatch takes the child, as before", off is sentinel)
        os.environ.pop("ZETHUS_WARM_ENCODER", None)
        eb.release_warm_encoders()
        builds_before = calls.builds
        unset = eb._encode_text_hidden_states_worker(job, None)
        check("J2b. with the variable unset (the default) the dispatch takes the child too and builds no encoder",
              unset is sentinel and calls.builds == builds_before and eb.warm_encoder_state() == {})
        os.environ["ZETHUS_WARM_ENCODER"] = "1"
        eb._host_available_gib = lambda: 4.0
        eb.release_warm_encoders()
        short = eb._encode_text_hidden_states_worker(job, None)
        check("J3. a host short of memory falls to the child through the dispatch", short is sentinel)
    finally:
        sys.platform = saved_platform
        eb.release_warm_encoders()
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if saved_modules["torch"] is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_modules["torch"]

    failed = [r for r in results if not r["pass"]]
    print(f"\n{len(results) - len(failed)}/{len(results)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
