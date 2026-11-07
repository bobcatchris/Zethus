"""Probe (Z-426 and the attention half of Z-436, option A): a finished job's receipt says the attention that RAN, never the Studio's pick.

Before: ``engine_bridge`` set ``result["attention_resolved"]`` to the core's report, else the pre-stage's wire mode, else
``config.attention_for(family)``, which is the Studio's explicit choice for every family. On the hybrid ``ltx25_distilled`` route the core reports none
and its manifest declares ``sdpa`` only, so a receipt after a Veda pick said ``veda`` (W4: 20261103-085841_w4_g9_attention_veda_ltx_pass.json) and
the legacy engine's jobs carried no attention at all (Z-426). Now ``attention_that_ran`` takes, in order, the core's report, the wire mode, (a
legacy job) the engine's own state ``offload.shared_state["_attention"]``, the family manifest's declared modes, and only then the Studio's resolution,
and every result also names its ``attention_source``.

What this proves (CPU, no card, nothing started; the engine module the worker prepares is replaced by a stand-in with a ``shared_state``):
  A  hybrid LTX (manifest declares sdpa only), the core reporting none: the receipt says sdpa under auto, under a flash pick and under a Veda pick,
     source manifest; a family that declares the pick keeps it (h3_fl2va with flash)
  B  the core's own report wins over everything (a Veda pick, the core says flash: flash, source core); the wire mode wins over the manifest
  C  a legacy job carries the engine's state on its result: flash while the Studio picked sdpa (the pick did not reach the legacy engine), veda when
     the loader set veda; with no engine state and no manifest list the Studio's resolution is named as such (source studio)
  D  the G9 judge (tools/ops/proof_gates/g09_settings_labels.py, run on real fixtures) reads GREEN on the Studio's sdpa pick with a receipt that says
     sdpa, GREEN on auto resolving to sdpa, and RED on a Veda pick whose receipt says sdpa (what was set is not what ran: the honest reading)
  E  stamp_attention_record leaves a result that already carries attention_resolved alone, and the gateway stays torch-free
  F  mutants turn it red: the old fallback restored (A, D), the core's report ignored (B), the engine state ignored on a legacy job (C), the source
     not named (A)

Run with backend/.venv/Scripts/python.exe.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app import config                                           # noqa: E402
from app.engine import engine_bridge as eb                        # noqa: E402

failures = 0


def check(ok: bool, label: str, detail: str = "", quiet: bool = False) -> bool:
    global failures
    if not quiet:
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""), flush=True)
    return bool(ok)


LTX = "ltx25_distilled"
FL2VA = "h3_fl2va"
LEGACY = "wan22"


def pick(mode: str) -> None:
    config.set_attention_mode(mode)


class _Offload:
    def __init__(self, value):
        self.shared_state = {"_attention": value} if value is not None else {}


def with_engine(value):
    eb._modules["offload"] = _Offload(value)


def ran(family, result=None, staged=None, legacy=False):
    return eb.attention_that_ran(family, result if result is not None else {}, staged, legacy=legacy)


def old_fallback(family, result=None, staged=None, *, legacy=False):
    """The behaviour before Z-426: the core's report, else the wire mode, else the Studio's resolution."""
    core = (result or {}).get("attention") or {}
    value = (core.get("ran") if isinstance(core, dict) else None) or (staged or {}).get("attention_mode") or config.attention_for(family)
    return value, "studio"


def section_a(fn, quiet=False) -> bool:
    ok = True
    for mode in ("auto", "flash", "veda", "sdpa"):
        pick(mode)
        value, source = fn(LTX)
        ok &= check(value == "sdpa" and source == "manifest", f"A. hybrid LTX, Studio {mode}, the core reports none: the receipt says sdpa (manifest)",
                    f"{value} / {source}", quiet)
    pick("flash")
    value, source = fn(FL2VA)
    ok &= check(value == "flash" and source == "manifest", "A. a family that declares the pick keeps it (h3_fl2va, flash)", f"{value} / {source}", quiet)
    return bool(ok)


def section_b(fn, quiet=False) -> bool:
    pick("veda")
    value, source = fn(FL2VA, {"attention": {"ran": "flash"}})
    ok = check(value == "flash" and source == "core", "B. the core's own report wins over a Veda pick", f"{value} / {source}", quiet)
    value, source = fn(FL2VA, {}, {"attention_mode": "sdpa"})
    ok &= check(value == "sdpa" and source == "wire", "B. the wire mode wins over the manifest when the core reports none", f"{value} / {source}", quiet)
    return bool(ok)


def section_c(fn, quiet=False) -> bool:
    pick("sdpa")
    with_engine("flash")
    value, source = fn(LEGACY, {}, None, legacy=True)
    ok = check(value == "flash" and source == "engine", "C. a legacy job reports the engine's state (flash) though the Studio picked sdpa",
               f"{value} / {source}", quiet)
    with_engine("veda")
    value, source = fn(LEGACY, {}, None, legacy=True)
    ok &= check(value == "veda" and source == "engine", "C. ...and veda when the loader set veda", f"{value} / {source}", quiet)
    eb._modules.pop("offload", None)
    value, source = fn(LEGACY, {}, None, legacy=True)
    ok &= check(value == "sdpa" and source == "studio", "C. no engine state and no manifest list: the Studio's resolution, named as such",
                f"{value} / {source}", quiet)
    return bool(ok)


def judge_reads(put_mode: str, family: str, fn) -> tuple[str, str]:
    from tools.ops.proof_gates import g09_settings_labels as g09
    from tools.ops.proof_gates.context import make_context
    pick(put_mode)
    value, _ = fn(family)
    receipts = [g09.LTX, g09.H3, g09.PUT_P,
                g09._put("20261103-080300_w4_settings_put.json", "2026-11-03T08:03:00Z", {"attention": put_mode}, "job_a1"),
                g09.GEN_P,
                g09._gen("20261103-080500_w4_g9_override_att.json", "2026-11-03T08:05:00Z", "job_a1", att=value)]
    res = g09.judge(make_context(receipt_items=receipts, since=g09.FREEZE_STAMP, shared_root=ROOT, console_log=None, console_path_lines=None))
    row = next(c for c in res["criteria"] if str(c["name"]).startswith("Attention override"))
    return str(row["verdict"]), value


def section_d(fn, quiet=False) -> bool:
    ok = True
    verdict, value = judge_reads("sdpa", LTX, fn)
    ok &= check(verdict == "GREEN" and value == "sdpa", "D. the G9 judge reads GREEN: Studio sdpa, the receipt says sdpa", f"{verdict} / {value}", quiet)
    verdict, value = judge_reads("auto", LTX, fn)
    ok &= check(verdict == "GREEN" and value == "sdpa", "D. the G9 judge reads GREEN: Studio auto, the receipt says sdpa (a concrete mode)", f"{verdict} / {value}", quiet)
    verdict, value = judge_reads("veda", LTX, fn)
    ok &= check(verdict == "RED" and value == "sdpa", "D. the G9 judge reads RED: Studio veda, the receipt says sdpa (what was set is not what ran)",
                f"{verdict} / {value}", quiet)
    return bool(ok)


def section_g(fn, quiet=False, worker_src=None) -> bool:
    """job_started keeps attention_resolved and names it as the Studio's resolution (Argon msg-262)."""
    pick("sdpa")
    got = fn(LTX, 17)
    ok = check(got == {"attention_resolved": "sdpa", "attention_source": "studio"},
               "G. job_started carries attention_resolved with attention_source studio beside it", str(got), quiet)
    ok &= check(fn(None, 17) == {}, "G. no family: no attention field on job_started", str(fn(None, 17)), quiet)
    src = worker_src if worker_src is not None else (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    ok &= check("**engine_bridge.job_started_attention(job_family, job.get(\"frames\"))" in src and src.count('"job_started"') >= 1,
                "G. the worker's job_started event is built from job_started_attention", "", quiet)
    return bool(ok)


print("== Z-426 / Z-436 (A): the receipt says the attention that ran ==")
section_a(ran)
section_b(ran)
section_c(ran)
section_d(ran)
section_g(eb.job_started_attention)

# -- E ----------------------------------------------------------------------------------------------------
pick("veda")
with_engine("flash")
already = {"attention_resolved": "flash", "attention_source": "core"}
eb.stamp_attention_record(already, LTX)
check(already == {"attention_resolved": "flash", "attention_source": "core"}, "E. a result that already carries attention_resolved is left alone", str(already))
fresh = eb.stamp_attention_record({}, LTX)
check(fresh == {"attention_resolved": "sdpa", "attention_source": "manifest"}, "E. stamp_attention_record writes the value and its source", str(fresh))
legacy_result = eb.stamp_attention_record({}, LEGACY, legacy=True)
check(legacy_result.get("attention_resolved") == "flash" and legacy_result.get("attention_source") == "engine",
      "E. the seam the worker calls (legacy=True) stamps the engine's state", str(legacy_result))
check("torch" not in sys.modules, "E. the gateway side stays torch-free")

# -- F ----------------------------------------------------------------------------------------------------
print("-- mutants: each must turn its section red --")
check(not section_a(old_fallback, quiet=True), "F. MUTANT [the old fallback restored: the Studio's pick as what ran] turns A red")
check(not section_d(old_fallback, quiet=True), "F. MUTANT [the old fallback restored] turns D red too (the judge reads the false veda as GREEN)")


def ignores_core(family, result=None, staged=None, *, legacy=False):
    return eb.attention_that_ran(family, {}, None, legacy=legacy)


check(not section_b(ignores_core, quiet=True), "F. MUTANT [the core's report and the wire mode ignored] turns B red")


def ignores_engine(family, result=None, staged=None, *, legacy=False):
    return eb.attention_that_ran(family, result, staged, legacy=False)


check(not section_c(ignores_engine, quiet=True), "F. MUTANT [the engine's state ignored on a legacy job] turns C red")


def no_source(family, result=None, staged=None, *, legacy=False):
    return eb.attention_that_ran(family, result, staged, legacy=legacy)[0], None


check(not section_a(no_source, quiet=True), "F. MUTANT [the source not named] turns A red")

check(not section_g(lambda family, frames=None: ({"attention_resolved": config.attention_for(family, frames=frames)} if family else {}), quiet=True),
      "F. MUTANT [job_started without its source] turns G red")
check(not section_g(eb.job_started_attention, quiet=True,
                    worker_src=(ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8").replace(
                        "**engine_bridge.job_started_attention(job_family", "**dict(job_family=(job_family")),
      "F. MUTANT [the worker no longer uses it] turns G red")

config.set_attention_mode("auto")
print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
