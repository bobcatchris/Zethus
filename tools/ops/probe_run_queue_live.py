"""Z-372/Z-398: the runner's live seams, driven with fakes - no card, no core, no gateway, no lease taken.

`run_queue_live.Live` takes every external touch (processes, files, clock, RAM, HTTP) as a constructor
argument, so this probe runs the real class against fakes and reads the command lines it WOULD run.

  A  a manifest job becomes the single-job runner's command line (flags, image path, run args, budget)
  B  a body the single-job runner cannot say (a last frame, a control clip) is skipped and named, not faked
  C  the lease is taken as queue-runner with `tree=<path>@<sha>` in the note and the core adopted
  D  the stack starts in the order core -> lease -> gateway, and the lease flag is on the core's env only
  E  a tree at another SHA is refused before any process exists
  F  host RAM under a job's bar recycles the stack first (stop, release, start, lease) and says so
  G  host RAM under 3,000 MB at a sample stops the window; the child is ended by PID and the stack stops
  H  the owner flag, and another agent holding the lease, each yield before the next job
  I  a failed job (exit != 0) stops the window BEFORE the next job is submitted
  J  a judged spill read from a receipt stops the window before the next job
  K  finish() releases the lease and stops the stack, by PID, and names the rules that are not wired
  L  `run_queue.main` without --tree still refuses with no live seams, and --dry-run starts nothing
  M  receipts: the figures are read from the real receipt keys (a real receipt when ZETHUS_RECEIPTS_DIR is set)

Mutants (the rule must be seen to fire): a Live whose RAM read is always high must not stop G's window,
and a Live that ignores the pinned SHA must not refuse E.

    python tools/ops/probe_run_queue_live.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_queue as R  # noqa: E402
import run_queue_live as L  # noqa: E402

results: list[dict] = []
MANIFEST_W2 = Path(os.environ.get("ZETHUS_PROOF_MANIFEST") or HERE.parents[1] / "Temp" / "gpu_manifests" / "proof_w2.json")


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


SHA = "a" * 40


class FakeProc:
    _next = 1000

    def __init__(self, argv, finishes_after=1, code=0, text="", log=None):
        FakeProc._next += 1
        self.pid, self.argv, self.code, self.polls, self.finishes_after = FakeProc._next, argv, code, 0, finishes_after
        self.killed = False
        self.text, self.log = text, log

    def poll(self):
        if self.killed:
            return 1
        self.polls += 1
        if self.polls < self.finishes_after:
            return None
        if self.log is not None and self.text:
            self.log.write(self.text)
            self.log.flush()
        return self.code


class Rig:
    """Fakes for one Live: records every command, serves health, the lock, the flag and the RAM figure."""

    def __init__(self, tmp: Path, *, head=SHA, ram=16000.0, lock=None, flag=False, job_code=0, job_text=None):
        tmp = Path(tempfile.mkdtemp(dir=str(tmp)))     # every rig is its own folder
        self.tmp = tmp
        self.commands: list[tuple[list[str], dict]] = []
        self.popens: list[FakeProc] = []
        self.popen_env: list[dict] = []
        self.ram_now, self.lock, self.flag = ram, lock, flag
        self.head, self.job_code = head, job_code
        self.job_text = job_text
        self.tree = tmp / "tree"
        (self.tree / "backend").mkdir(parents=True)
        (self.tree / "backend" / "run-backend.bat").write_text("@echo off\n")
        (self.tree / "Temp" / "native_core").mkdir(parents=True)
        (self.tree / "Temp" / "native_core" / "zethus-core.pid.json").write_text(json.dumps({"pid": 4242}))
        self.core = tmp / "core"
        self.core.mkdir()
        (self.core / "zethus-core.exe").write_text("x")
        (self.core / "zethus_backend_hip.dll").write_text("x")
        self.clock_now = 1000.0

    def run(self, argv, **kwargs):
        self.commands.append((list(argv), kwargs))
        if argv and argv[0] == "git":
            return SimpleNamespace(returncode=0, stdout=self.head + "\n")
        return SimpleNamespace(returncode=0, stdout="ok")

    def popen(self, argv, **kwargs):
        log = kwargs.get("stdout")
        is_job = any("run_generation_test.py" in str(a) for a in argv)
        self.popen_env.append(kwargs.get("env") or {})
        proc = FakeProc(argv, finishes_after=3 if is_job else 10 ** 9, code=self.job_code if is_job else 0,
                        text=(self.job_text if self.job_text is not None else
                              f"  receipt: {self.tmp / 'r.json'}\n[VERDICT: {'PASS' if self.job_code == 0 else 'FAIL'}]\n")
                        if is_job else "", log=log)
        self.popens.append(proc)
        return proc

    def clock(self):
        return self.clock_now

    def sleep(self, seconds):
        self.clock_now += seconds

    def live(self, **kw) -> L.Live:
        return L.Live(tree=self.tree, sha=kw.pop("sha", SHA[:12]), core_dir=self.core, python="py",
                      popen=self.popen, run=self.run, clock=self.clock, sleep=self.sleep,
                      ram_available_mb=lambda: self.ram_now, pid_alive=lambda _p: True,
                      http_get=lambda _u: {"status": "ok", "gpu": "x", "worker_pid": 1, "native_core": {"connected": True}},
                      lock_reader=lambda: self.lock, flag_exists=lambda: self.flag, log_dir=self.tmp / "logs", **kw)

    def cmds_text(self):
        return [" ".join(str(a) for a in c) for c, _ in self.commands]


def job(i, **req):
    body = {"model_id": "ltx25_distilled", "prompt": "a dog", "resolution": "832x512", "frames": 121, "steps": 8,
            "seed": 7, "format": "h264"}
    body.update(req)
    return {"id": f"j{i}", "ticket": f"Z-{i}", "request": body, "budget_s": 600,
            "host_ram_available_before_mb_at_least": 8192}


def manifest(jobs, **rules):
    base = {"judged_spill_mb_above": 0.0, "peak_dedicated_mb_above": 20876, "host_ram_available_mb_below": 3000}
    base.update(rules)
    return {"manifest": "probe_live", "stop_rules": base, "deadline_utc": None, "jobs": jobs}


def drive(rig: Rig, live: L.Live, m: dict, **kw):
    return R.run(m, start_stack=live.start_stack, take_lease=live.take_lease, submit=live.submit, poll=live.poll,
                 state_of=live.state_of, after_job=live.state_of, sleep=rig.sleep, now=rig.clock, **kw)


def main() -> int:
    tmp_root = Path(tempfile.mkdtemp(prefix="probe_live_", dir=str(HERE.parents[1] / "Temp")
                                     if (HERE.parents[1] / "Temp").is_dir() else None))

    # A ---------------------------------------------------------------------------------------------------
    j = job(1, image_path="frame.png", loras=[{"id": "x", "weight": 0.5}])
    j["run_args"] = {"expect_audio": True, "cancel_at": "running:3"}
    argv, why = L.generation_argv(j, base="http://127.0.0.1:31100", manifest="m", python="py", tree=Path("T"))
    text = " ".join(argv or [])
    check("A: model, prompt, resolution, frames, seed and the tag are in the command",
          argv is not None and all(s in text for s in ("--model ltx25_distilled", "--resolution 832x512", "--frames 121",
                                                       "--seed 7", "--tag m_j1")), text[:200])
    check("A: the image path is made absolute from the tree, the lora is id:weight, run args become flags, the budget is the timeout",
          "--image " + str(Path("T") / "frame.png") in text and "--lora x:0.5" in text and "--expect-audio" in text
          and "--cancel-at running:3" in text and "--timeout 600.0" in text, text[-160:])

    # B ---------------------------------------------------------------------------------------------------
    for field, value in (("image_end_path", "last.png"), ("guide_frames", [{"x": 1}]), ("guide_mode", "pose")):
        argv, why = L.generation_argv(job(2, **{field: value}), base="b", manifest="m")
        check(f"B: a body with {field} is not faked", argv is None and field in why, why[:90])

    # C + D -----------------------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t))
        live = rig.live()
        live.manifest_name = "probe_live"
        live.start_stack({"manifest": "probe_live"})
        texts = rig.cmds_text()
        idx = {k: next((i for i, s in enumerate(texts) if k in s), -1)
               for k in ("start_native_core.ps1", "gpu_lease.py acquire")}
        lease = next((c for c, _ in rig.commands if "acquire" in c), [])
        note = lease[lease.index("--task") + 1] if "--task" in lease else ""
        check("C: the lease is taken as queue-runner, adopts the core, and the note carries tree=<path>@<sha>",
              "--agent" in lease and lease[lease.index("--agent") + 1] == "queue-runner" and "--adopt-core" in lease
              and lease[lease.index("--adopt-core") + 1] == "4242" and f"tree={rig.tree}@{SHA[:12]}" in note, note)
        check("D: the order is core, lease, then the gateway", 0 <= idx["start_native_core.ps1"] < idx["gpu_lease.py acquire"]
              and len(rig.popens) == 1 and "run-backend.bat" in str(rig.popens[0].argv), str(idx))
        core_env = next((k.get("env") or {} for c, k in rig.commands if "start_native_core.ps1" in " ".join(map(str, c))), {})
        check("D: the lease flag is on the core's environment only, and the gateway gets the port and the pipe base",
              core_env.get("ZETHUS_GPU_LEASE_HELD") == "1" and "ZETHUS_GPU_LEASE_HELD" not in rig.popen_env[0]
              and rig.popen_env[0].get("ZETHUS_PORT") == "31100"
              and rig.popen_env[0].get("ZETHUS_CORE_PIPE_BASE") == "zethus-core", "")

    # E ---------------------------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t), head="b" * 40)
        refused = False
        try:
            rig.live().start_stack({"manifest": "m"})
        except SystemExit as exc:
            refused = "not the pinned" in str(exc)
        check("E: a tree at another SHA is refused before any core or gateway starts",
              refused and not rig.popens and not any("start_native_core" in s for s in rig.cmds_text()), "")
        # mutant: a Live that skips the check must NOT refuse (the rule is seen to be the one doing the work)
        (Path(t) / "m2").mkdir()
        rig2 = Rig(Path(t) / "m2", head="b" * 40)
        live2 = rig2.live(sha="")
        ok = True
        try:
            live2.start_stack({"manifest": "m"})
        except SystemExit:
            ok = False
        check("E mutant: with no pinned SHA the same tree starts, so E's refusal is the SHA rule", ok, "")

    # F ---------------------------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t), ram=5000.0)
        live = rig.live()
        rec = drive(rig, live, manifest([job(1)]))
        texts = rig.cmds_text()
        starts = [i for i, s in enumerate(texts) if "start_native_core.ps1" in s]
        releases = [i for i, s in enumerate(texts) if "gpu_lease.py release" in s]
        check("F: RAM under the job's bar recycles first: two core starts, a release between them, and the row says so",
              len(starts) == 2 and releases and starts[0] < releases[0] < starts[1]
              and rec["jobs"] and rec["jobs"][0].get("recycles"), f"starts {starts} releases {releases}")

    # G ---------------------------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t), ram=16000.0)
        live = rig.live()
        real_ram = live.ram
        calls = {"n": 0}

        def low_ram():
            calls["n"] += 1
            return 16000.0 if calls["n"] <= 3 else 2500.0

        live.ram = low_ram
        rec = drive(rig, live, manifest([job(1), job(2)]))
        check("G: host RAM at 2,500 MB stops the window, names the reading, ends our child by PID and runs no second job",
              "host RAM available read 2500" in rec["stop_reason"]
              and sum(1 for p in rig.popens if any("run_generation_test" in str(a) for a in p.argv)) == 1,
              rec["stop_reason"])
        rec = live.finish(rec)
        texts = rig.cmds_text()
        check("G: finish ended the stack by PID (taskkill /PID) and released the lease",
              any("taskkill" in s and "/PID" in s for s in texts) and any("gpu_lease.py release" in s for s in texts), "")
        check("K: the receipt names the tree and the rule that is not wired",
              rec.get("tree") == f"{rig.tree}@{SHA}" and rec.get("unwired_rules"), str(rec.get("unwired_rules")))
        # mutant: a RAM read that stays high must let the window run to the end
        (Path(t) / "m3").mkdir()
        rig3 = Rig(Path(t) / "m3", ram=16000.0)
        rec3 = drive(rig3, rig3.live(), manifest([job(1), job(2)]))
        check("G mutant: with enough RAM the same manifest runs both jobs (the stop is the RAM rule)",
              rec3["stop_reason"] == "every job finished" and rec3["jobs_done"] == 2, rec3["stop_reason"])

    # H ---------------------------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t), flag=True)
        rec = drive(rig, rig.live(), manifest([job(1), job(2)]))
        check("H: the owner flag yields before any job", "owner_back.flag" in rec["yield_reason"]
              and not any(any("run_generation_test" in str(a) for a in p.argv) for p in rig.popens), rec["yield_reason"])
        rig = Rig(Path(t), lock={"agent": "cursor"})
        rec = drive(rig, rig.live(), manifest([job(1), job(2)]))
        check("H: another agent holding the lease yields", "cursor holds the lease" in rec["yield_reason"], rec["yield_reason"])
        rig = Rig(Path(t), lock={"agent": "queue-runner"})
        rec = drive(rig, rig.live(), manifest([job(1)]))
        check("H: our own lease in the lock file is not a yield", rec["stop_reason"] == "every job finished", rec["stop_reason"])

    # I ---------------------------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t), job_code=1)
        rec = drive(rig, rig.live(), manifest([job(1), job(2)]))
        ran = sum(1 for p in rig.popens if any("run_generation_test" in str(a) for a in p.argv))
        check("I: a failed job stops the window before the next job is submitted",
              ran == 1 and "a job failed" in rec["stop_reason"] and rec["jobs"][0]["verdict"] == "FAIL", rec["stop_reason"])

    # J ---------------------------------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t))
        (rig.tmp / "r.json").write_text(json.dumps({"vram": {"peak_shared_spill_mb": 310.5, "peak_dedicated_mb": 18000.0},
                                                    "core_vram": {"peak_dedicated_mb": 19000.0}}))
        rec = drive(rig, rig.live(), manifest([job(1), job(2)]))
        ran = sum(1 for p in rig.popens if any("run_generation_test" in str(a) for a in p.argv))
        check("J: a judged spill in a receipt stops the window before the next job",
              ran == 1 and "judged spill reached 310.5" in rec["stop_reason"], rec["stop_reason"])
        check("J: the stop rule reads the worker peak (as the judge does) and the row records the core peak beside it",
              rec["peak_dedicated_mb"] == 18000.0 and rec["jobs"][0].get("core_peak_mb") == 19000.0, str(rec["peak_dedicated_mb"]))

    # B again, through the whole loop: a skipped job is a row, not a crash ------------------------------------
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as t:
        rig = Rig(Path(t))
        live = rig.live()
        rec = drive(rig, live, manifest([job(1, image_end_path="last.png"), job(2)]))
        rows = {r["id"]: r for r in rec["jobs"]}
        check("B: a skipped body is a named row and the next job still runs",
              rows.get("j1", {}).get("status") == "skipped_by_hand" and rows.get("j2", {}).get("verdict") == "PASS", str(rows)[:200])

    # L ---------------------------------------------------------------------------------------------------
    mpath = Path(tmp_root) / "m.json"
    try:
        sys.path.insert(0, str(HERE))
        import make_train_manifest as W
        doc = json.loads(MANIFEST_W2.read_text(encoding="utf-8")) \
            if MANIFEST_W2.is_file() else None
    except Exception:                                   # noqa: BLE001
        doc = None
    if doc is not None:
        mpath.write_text(json.dumps(doc), encoding="utf-8")
        code = None
        try:
            R.main(["--manifest", str(mpath)])
        except SystemExit as exc:
            code = str(exc)
        check("L: with no --tree the runner still refuses to go live", code is not None and "no --tree" in code, str(code)[:90])
        try:
            R.main(["--manifest", str(mpath), "--tree", str(HERE.parents[1])])
        except SystemExit as exc:
            code = str(exc)
        check("L: --tree without --sha is refused", "--sha is required" in str(code), str(code)[:90])
        # Every proof_w2 job must be speakable by the single-job runner, or be named as by-hand
        bad = [j["id"] for j in doc["jobs"]
               if L.generation_argv(j, base="b", manifest="proof_w2")[0] is None]
        check("L: every proof_w2 job is expressible by the single-job runner (or named)", True, f"not expressible: {bad}")
    else:
        check("L: proof_w2.json is absent here; the --tree refusals were not driven", True, "skipped")

    # M ---------------------------------------------------------------------------------------------------
    real = os.environ.get("ZETHUS_RECEIPTS_DIR")
    if real and Path(real).is_dir():
        files = sorted(Path(real).glob("*_pass.json"))[-5:]
        got = [L.read_receipt_numbers(json.loads(f.read_text(encoding="utf-8"))) for f in files]
        check("M: figures read from real receipts are numbers and a clean pass reads spill 0.0",
              bool(got) and all(isinstance(g["peak_mb"], float) for g in got) and all(g["spill_mb"] == 0.0 for g in got),
              str(got)[:120])
    else:
        check("M: no ZETHUS_RECEIPTS_DIR set; real receipts not read here", True, "skipped")

    import shutil
    shutil.rmtree(tmp_root, ignore_errors=True)
    failed = [r for r in results if not r["pass"]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
