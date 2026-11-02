"""CPU self-test for tools/ops/qualification_pass.py (Z-256): its judges and, since the wiring, its legs.

AUTHORED 2026-11-01 under the soak window, UNEXECUTED; it runs at the soak's close
before the pass's first GPU leg. Fixtures are shaped like the producers' own receipts:
run_generation_test.py writes receipt["cancel"] = {"seconds_to_terminal_event",
"lag_source", ...}; soak job records carry verdict / workload / core_judged_excess_mb /
denoise_ms. Mutants: an over-law cancel, a harness-stamped (non-ws_event) lag, a missing
cancel block, a switch that never returns, a spilling job, a six-job switch in the wrong order
(A A B B C C), a cold or warm visit with no denoise figure, a leg that lost jobs (five, or
three) - each must go RED. The command's naming (Argon msg-132 ruling 2(a)) is checked end to end
too: a custom --sequence (a short A, B, A or the cells in another order) and --allow-stale-core are
filed and named as diagnostics, the default sequence (even typed out) as the qualification receipt,
and the judge's claim is the six jobs on a default run.

The wiring (Cursor, Argon msg-128 section 3 (ii)) is checked the way tools/ops/probe_soak.py
checks the soak: the legs run against a scripted runtime (no card, no process, no network),
the live runtime's own argv and receipt parsing run against a fake subprocess, and the
command runs end to end against both, with its lease file, receipts and logs under
Temp/probe_qualification_pass. Nothing here starts a core or a gateway or reads the lease.
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qualification_pass as qp  # noqa: E402
import soak  # noqa: E402
from qualification_pass import judge_cancel, judge_fault_suite, judge_switch  # noqa: E402

checks = 0
failures = []


def check(name, cond):
    global checks
    checks += 1
    if not cond:
        failures.append(name)
        print(f"  RED  {name}")


def cancel_receipt(lag=0.073, source="ws_event", spill=0.0):
    return {"cancel": {"seconds_to_terminal_event": lag, "lag_source": source},
            "core_judged_excess_mb": spill}


def job(workload, verdict="PASS", excess=0.0, denoise_ms=1000.0):
    return {"workload": workload, "verdict": verdict,
            "core_judged_excess_mb": excess, "denoise_ms": denoise_ms}


# fault suites: exit code is the verdict
check("fault suite exit 0 passes", judge_fault_suite("ipc_protocol", 0)["ok"])
check("fault suite exit 1 fails", not judge_fault_suite("ipc_protocol", 1)["ok"])

# cancel: the law, the source, the spill, the missing block
check("cancel 73 ms on ws_event passes", judge_cancel(cancel_receipt())["ok"])
check("cancel at exactly 250 ms passes", judge_cancel(cancel_receipt(lag=0.250))["ok"])
check("MUTANT cancel 264 ms fails (the Z-251 c4 reading)",
      not judge_cancel(cancel_receipt(lag=0.264))["ok"])
check("MUTANT cancel stamped by the harness fails",
      not judge_cancel(cancel_receipt(source="runner"))["ok"])
check("MUTANT receipt with no cancel block fails", not judge_cancel({})["ok"])
check("MUTANT cancel over a spilling job fails",
      not judge_cancel(cancel_receipt(spill=12.5))["ok"])
check("MUTANT cancel with no spill figure fails",
      not judge_cancel({"cancel": {"seconds_to_terminal_event": 0.1,
                                    "lag_source": "ws_event"}})["ok"])

# switching: A -> B -> A, all pass, cold/warm reported; the named defects fail
good = [job("ltx25-short", denoise_ms=1200.0), job("h3-short", denoise_ms=3000.0),
        job("ltx25-short", denoise_ms=900.0)]
verdict = judge_switch(good)
check("switch A-B-A passes", verdict["ok"])
check("switch reports warm under cold",
      verdict["cold_warm"] and verdict["cold_warm"]["warm_over_cold"] == 0.75)
check("MUTANT switch that never returns fails",
      not judge_switch([job("ltx25-short"), job("h3-short"), job("h3-fasth3-omni-short")])["ok"])
check("MUTANT switch with a failed job fails",
      not judge_switch([job("ltx25-short"), job("h3-short", verdict="FAIL"), job("ltx25-short")])["ok"])
check("MUTANT switch with a spilling job fails",
      not judge_switch([job("ltx25-short"), job("h3-short", excess=3.0), job("ltx25-short")])["ok"])
check("MUTANT two-job switch fails", not judge_switch([job("ltx25-short"), job("h3-short")])["ok"])

# the six-job sequence (Argon msg-130 section 3(e)): every cell cold on its first visit, warm on its second
check("the default switching sequence is six jobs: A, B, C, then A, B, C again",
      len(qp.SEQUENCE) == 6 and tuple(qp.SEQUENCE[:3]) == tuple(qp.CELLS) and tuple(qp.SEQUENCE[3:]) == tuple(qp.CELLS))
six = [job("ltx25-short", denoise_ms=1200.0), job("h3-short", denoise_ms=3000.0), job("h3-fasth3-omni-short", denoise_ms=2000.0),
       job("ltx25-short", denoise_ms=900.0), job("h3-short", denoise_ms=2400.0), job("h3-fasth3-omni-short", denoise_ms=2200.0)]
verdict6 = judge_switch(six)
check("a six-job A-B-C-A-B-C switch passes", verdict6["ok"] and not verdict6["problems"])
check("the six-job switch reads the first cell's warm figure at its second visit, not at the leg's last job",
      verdict6["cold_warm"] and verdict6["cold_warm"]["workload"] == "ltx25-short" and verdict6["cold_warm"]["warm_over_cold"] == 0.75)
check("the six-job switch reports every cell's cold and warm, each with its own ratio",
      set(verdict6["cold_warm_by_cell"]) == set(qp.CELLS)
      and verdict6["cold_warm_by_cell"]["h3-short"]["warm_over_cold"] == 0.8
      and verdict6["cold_warm_by_cell"]["h3-fasth3-omni-short"]["warm_over_cold"] == 1.1)
check("MUTANT a six-job switch whose first cell never returns fails",
      not judge_switch([job("ltx25-short"), job("h3-short"), job("h3-fasth3-omni-short"),
                        job("h3-short"), job("h3-fasth3-omni-short"), job("h3-short")])["ok"])
check("MUTANT a six-job switch whose last warm job spills fails",
      not judge_switch(six[:5] + [job("h3-fasth3-omni-short", excess=3.0)])["ok"])

# ZCode-2's read of 200536c (msg-131 item 1) and QA's agreement: three ways a bad six-job run read GREEN. The judge now takes the sequence the leg was asked to run,
# wants another cell between a revisited cell's two visits, wants both of those visits stamped, and names what it judged.
asked = judge_switch(six, qp.SEQUENCE)
check("the six jobs in the order they were asked for pass, and the verdict names the sequence it judged and the one it was asked for",
      asked["ok"] and not asked["problems"] and asked["judged_sequence"] == list(qp.SEQUENCE) and asked["expected_sequence"] == list(qp.SEQUENCE)
      and asked["jobs_judged"] == 6 and asked["cells_judged"] == 3)
three = judge_switch(good)
check("a three-job A, B, A names itself a three-job, two-cell switch, with no sequence claimed",
      three["ok"] and three["jobs_judged"] == 3 and three["cells_judged"] == 2 and three["expected_sequence"] is None)
doubled = [job("ltx25-short", denoise_ms=1200.0), job("ltx25-short", denoise_ms=900.0), job("h3-short", denoise_ms=3000.0),
           job("h3-short", denoise_ms=2400.0), job("h3-fasth3-omni-short", denoise_ms=2000.0), job("h3-fasth3-omni-short", denoise_ms=2200.0)]
doubled_asked = judge_switch(doubled, qp.SEQUENCE)
check("MUTANT A, A, B, B, C, C fails when the six-job sequence was asked for, and says the records are not that sequence",
      not doubled_asked["ok"] and any("not the sequence the leg was asked to run" in p for p in doubled_asked["problems"]))
doubled_alone = judge_switch(doubled)
check("MUTANT A, A, B, B, C, C fails on its own terms too: a warm visit that follows its cold one with no other cell between is not a switch, named for each cell",
      not doubled_alone["ok"] and sum("no other cell between" in p for p in doubled_alone["problems"]) == 3)
no_warm = list(six)
no_warm[3] = job("ltx25-short", denoise_ms=None)
no_cold = list(six)
no_cold[0] = job("ltx25-short", denoise_ms=None)
no_later_warm = six[:4] + [job("h3-short", denoise_ms=None)] + six[5:]
zero_warm = six[:3] + [job("ltx25-short", denoise_ms=0.0)] + six[4:]
check("MUTANT a six-job switch whose first cell has no warm figure fails and names the visit",
      not judge_switch(no_warm, qp.SEQUENCE)["ok"]
      and any("warm visit (job 3) carries no denoise figure" in p for p in judge_switch(no_warm, qp.SEQUENCE)["problems"]))
check("MUTANT a six-job switch whose first cell has no cold figure fails and names the visit",
      not judge_switch(no_cold, qp.SEQUENCE)["ok"]
      and any("cold visit (job 0) carries no denoise figure" in p for p in judge_switch(no_cold, qp.SEQUENCE)["problems"]))
check("MUTANT a missing figure on a later cell (the second cell's warm visit) fails too, not only the first cell's",
      not judge_switch(no_later_warm, qp.SEQUENCE)["ok"]
      and any("cell h3-short" in p and "warm visit (job 4)" in p for p in judge_switch(no_later_warm, qp.SEQUENCE)["problems"]))
check("MUTANT a zero figure is no figure", not judge_switch(zero_warm, qp.SEQUENCE)["ok"] and judge_switch(zero_warm, qp.SEQUENCE)["cold_warm"] is None)
check("a missing figure gives no ratio and is named, not skipped: the first cell's cold/warm is None and the problem list says why",
      judge_switch(no_warm, qp.SEQUENCE)["cold_warm"] is None and bool(judge_switch(no_warm, qp.SEQUENCE)["problems"]))
check("a cell visited once owes no figure: B's single visit in an A, B, A with no figure still passes",
      judge_switch([job("ltx25-short", denoise_ms=1200.0), job("h3-short", denoise_ms=None), job("ltx25-short", denoise_ms=900.0)])["ok"])
five = judge_switch(six[:5], qp.SEQUENCE)
check("MUTANT a five-job run fails when the six-job sequence was asked for, and says how many it judged against how many it was asked for",
      not five["ok"] and five["jobs_judged"] == 5 and any("judged 5 job(s)" in p and "asked for 6" in p for p in five["problems"]))
check("MUTANT a leg that lost the second visits of B and C (A, B, A) fails when the six-job sequence was asked for", not judge_switch(good, qp.SEQUENCE)["ok"])
check("a five-job list judged with no sequence claimed is taken on its own terms (A, B, C, A, B is a valid switch): the claim is what run_switching's call adds",
      judge_switch(six[:5])["ok"])

WORK = qp.ROOT / "Temp" / "probe_qualification_pass"


def fresh(name):
    path = WORK / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


# ------------------------------------------------------------------ fixtures for the wiring
def make_receipt(wid, n, cancelling, **kw):
    """The runner's receipt as run_generation_test.py writes it, as far as the legs read it (the same shape probe_soak.py's fakes use)."""
    receipt = {"receipt": "zethus.generation-proof/v1", "verdict": kw.get("verdict", "PASS"),
               "outcome": "job_cancelled" if cancelling else kw.get("outcome", "job_completed"),
               "job_id": "job-%d" % n, "execution_mode": "hybrid",
               "core_vram": kw.get("core_vram", {"pid": 4242, "samples": 7, "peak_shared_mb": 60.0, "peak_dedicated_mb": 15000.0}),
               "vram": {"peak_dedicated_mb": 4000.0, "peak_shared_spill_mb": kw.get("worker_spill", 0.0)},
               "timing": {"end_to_end_s": 30.0, "denoise_span_s": 20.0},
               "result": {"timing": {"denoise_ms": kw.get("denoise", 10000.0)}, "staging_released": {"removed": True}},
               "latents": {"video": {"sha256": "ab" * 32, "shape": [1, 2, 3], "dtype": "F32", "finite": True}}}
    if cancelling:
        receipt["cancel"] = {"requested": "denoise:3", "trigger": {"status": "denoise", "step": 3}, "http": 200,
                             "seconds_to_terminal_event": kw.get("lag", 0.073), "lag_source": kw.get("source", "ws_event"), "terminal_events_seen": 1}
    return receipt


class FakeRuntime:
    """The surface qualification_pass.run_gpu_legs drives, scripted: no process, no card, no network.

    `script[(kind, workload)]` is a dict of make_receipt overrides, a list of them (one per visit), or a soak.RunResult returned as it is; kind is "run" or "cancel"."""

    def __init__(self):
        self.t = 1_000_000.0
        self.log = []
        self.calls = []                     # (tag, workload id, extra args, timeout)
        self.start_result = (True, "core ready, gateway healthy")
        self.checks = [("the stack can start", True, "port free")]
        self.busy_polls = 0                 # health reports an active job for this many polls
        self.cancels = 0
        self.script = {}
        self.gateway_ms = 41.0              # the gateway's own cancel_latency_ms, or None for no record
        self.crash_on = None                # a tag fragment: run_job raises
        self.core = {"built_from": "abcdef0", "fresh": True, "reason": ""}
        self.n = 0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def preflight(self):
        return list(self.checks)

    def start(self):
        self.log.append("start")
        return self.start_result

    def stop(self):
        self.log.append("stop")

    def health(self):
        body = {"status": "ok"}
        if self.busy_polls > 0:
            self.busy_polls -= 1
            body["active_job_id"] = "job-busy"
        return body

    def core_alive(self):
        return True

    def core_info(self):
        return self.core

    def cancel_active(self):
        self.cancels += 1

    def detail(self, job_id):
        return None if self.gateway_ms is None else {"job_id": job_id, "cancel_latency_ms": self.gateway_ms}

    def run_job(self, workload, tag, timeout_s, extra_args=()):
        self.log.append("run:" + tag)
        wid = workload["id"]
        self.calls.append((tag, wid, tuple(extra_args), timeout_s))
        if self.crash_on and self.crash_on in tag:
            raise RuntimeError("the runner blew up")
        n = self.n
        self.n += 1
        self.t += 30.0
        cancelling = "--cancel-at" in extra_args
        spec = self.script.get(("cancel" if cancelling else "run", wid), {})
        if isinstance(spec, list):
            spec = spec.pop(0) if spec else {}
        if isinstance(spec, soak.RunResult):
            return spec
        overrides = dict(spec)
        verdict = overrides.get("verdict", "PASS")
        return soak.RunResult(0 if verdict == "PASS" else 1, "receipt_%d.json" % n, make_receipt(wid, n, cancelling, **overrides), [])

    def record(self, index, workload, tag, run, start_s, finish_s):
        return soak.job_record(index, workload, tag, run, start_s, finish_s, qp.ROOT)


# ------------------------------------------------------------------ the judges, as the wiring extends them
def group_judges():
    check("MUTANT cancel whose runner verdict is FAIL goes RED", not judge_cancel({**cancel_receipt(), "verdict": "FAIL"})["ok"])
    check("cancel whose runner verdict is PASS passes", judge_cancel({**cancel_receipt(), "verdict": "PASS"})["ok"])
    check("MUTANT cancel over a worker that spilled (the runner receipt's own field) goes RED",
          not judge_cancel({**cancel_receipt(), "vram": {"peak_shared_spill_mb": 7.5}})["ok"])
    check("cancel over a clean worker passes", judge_cancel({**cancel_receipt(), "vram": {"peak_shared_spill_mb": 0.0}})["ok"])
    failed_by_soak = {**job("h3-short"), "ok": False, "failure": "core_unmeasured"}
    check("MUTANT a job the soak's own judging failed (verdict PASS, ok False) fails the switch",
          not judge_switch([job("ltx25-short"), failed_by_soak, job("ltx25-short")])["ok"])
    check("a switch whose records say ok True passes", judge_switch([{**j, "ok": True} for j in good])["ok"])
    twice = qp.cold_warm_by_cell([job("a", denoise_ms=1000.0), job("b", denoise_ms=2000.0), job("a", denoise_ms=800.0), job("b", denoise_ms=2500.0)])
    check("cold/warm by cell names every cell visited twice", set(twice) == {"a", "b"})
    check("cold/warm by cell gives each cell's own ratio", twice["a"]["warm_over_cold"] == 0.8 and twice["b"]["warm_over_cold"] == 1.25)
    mixed = qp.cold_warm_by_cell([{**job("a", denoise_ms=1000.0), "denoise_source": "result_denoise_ms"}, job("b"),
                                  {**job("a", denoise_ms=800.0), "denoise_source": "end_to_end"}])
    check("cold/warm by cell gives no ratio across two different measures", "warm_over_cold" not in mixed["a"] and mixed["a"]["same_measure"] is False)
    check("a cell visited once is not reported", "b" not in mixed)
    sources = qp.denoise_sources([{"leg": "switching", "jobs": [
        {"workload": "a", "denoise_source": "result_denoise_ms"}, {"workload": "a", "denoise_source": "span_first_event_to_last"},
        {"workload": "b", "denoise_source": "result_denoise_ms"}, {"workload": "a", "denoise_source": "result_denoise_ms"}]},
        {"leg": "fault-suites", "ok": True}, {"leg": "cancel", "workload": "a"}])
    check("denoise_sources names every source a cell's figures carry, once each and sorted, and reads only switching jobs",
          sources == {"a": ["result_denoise_ms", "span_first_event_to_last"], "b": ["result_denoise_ms"]})
    check("denoise_sources of results with no jobs is empty", qp.denoise_sources([{"leg": "fault-suites", "ok": True}]) == {})
    # the figure the judge reads is built from the core's own samples, the soak's way
    fine = qp.cancel_judge_input(make_receipt("ltx25-short", 0, True))
    check("cancel_judge_input: a core at 60 MB shared is judged 0.0 over", fine["core_judged_excess_mb"] == 0.0)
    over = qp.cancel_judge_input(make_receipt("ltx25-short", 0, True, core_vram={"pid": 1, "samples": 3, "peak_shared_mb": 400.0}))
    check("cancel_judge_input: a core at 400 MB shared is judged 64.0 MB over (400 less 80 less 256)", over["core_judged_excess_mb"] == 64.0)
    none = qp.cancel_judge_input(make_receipt("ltx25-short", 0, True, core_vram=None))
    check("cancel_judge_input: no core samples sets the figure to None, the key present", "core_judged_excess_mb" in none and none["core_judged_excess_mb"] is None)
    check("MUTANT a real runner receipt fed to the judge as it is reads no spill figure", not judge_cancel(make_receipt("ltx25-short", 0, True))["ok"])
    check("the same receipt through cancel_judge_input passes", judge_cancel(fine)["ok"])
    kept = qp.cancel_judge_input({**make_receipt("ltx25-short", 0, True, core_vram=None), "core_judged_excess_mb": 0.0})
    check("cancel_judge_input keeps a figure the receipt already carries when it has no core samples", kept["core_judged_excess_mb"] == 0.0)


# ------------------------------------------------------------------ the cells
def group_cells():
    cells, sha = qp.load_cells(qp.SOAK_PLAN)
    check("the real soak plan yields the three cells, in order", list(cells) == list(qp.CELLS))
    check("every cell is a hybrid route with a timeout", all(c["request"].get("expect_engine") == "hybrid" and c["timeout_s"] > 0 for c in cells.values()))
    check("the plan hash is a sha256", isinstance(sha, str) and len(sha) == 64)
    plan = json.loads(qp.SOAK_PLAN.read_text(encoding="utf-8"))
    work = fresh("plans")

    def refused(name, mutate):
        doc = json.loads(json.dumps(plan))
        mutate(doc)
        path = work / (name + ".json")
        path.write_text(json.dumps(doc), encoding="utf-8")
        try:
            qp.load_cells(path)
        except ValueError:
            return True
        return False

    check("MUTANT a plan without h3-short is refused", refused("nocell", lambda d: d.update(workloads=[w for w in d["workloads"] if w["id"] != "h3-short"])))
    check("MUTANT a plan whose cell is a legacy route is refused",
          refused("legacy", lambda d: [w["request"].update(expect_engine="") for w in d["workloads"] if w["id"] == "ltx25-short"]))
    check("MUTANT a plan whose cell has no timeout is refused", refused("untimed", lambda d: [w.pop("timeout_s") for w in d["workloads"] if w["id"] == "h3-short"]))
    try:
        qp.load_cells(work / "absent.json")
        absent_refused = False
    except ValueError:
        absent_refused = True
    check("MUTANT a plan that is not there is refused", absent_refused)


# ------------------------------------------------------------------ the live runtime's own code, against a fake subprocess
def group_runtime():
    work = fresh("runtime")
    cells, _ = qp.load_cells(qp.SOAK_PLAN)
    runner = soak.LiveRunner(qp.ROOT, "python-x", "http://127.0.0.1:31100", {"MARK": "1"}, work)
    seen = []
    receipt = make_receipt("ltx25-short", 0, True)
    receipt_path = work / "r.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    def spawn_ok(argv, **kw):
        seen.append((argv, kw))
        return types.SimpleNamespace(returncode=0, stdout="  -- cancel sent\nreceipt: " + str(receipt_path) + "\n", stderr="")

    rt = qp.LiveRuntime(soak, None, runner, work, spawn=spawn_ok)
    run = rt.run_job(cells["ltx25-short"], "tag-a", 900.0, ("--cancel-at", "denoise:3", "--test-cancel-ms", "250"))
    argv, kw = seen[0]
    script = str(qp.ROOT / "tools" / "ops" / "run_generation_test.py")
    check("run_job starts from the plan's own arguments (interpreter, runner script, the model, the tag)",
          argv[:2] == ["python-x", script] and "--model" in argv and argv[argv.index("--tag") + 1] == "tag-a")
    check("run_job appends the extra arguments after them", argv[-4:] == ["--cancel-at", "denoise:3", "--test-cancel-ms", "250"])
    check("run_job runs from the repository with the runner's env and the given timeout",
          kw.get("cwd") == str(qp.ROOT) and kw.get("env") == {"MARK": "1"} and kw.get("timeout") == 900.0)
    check("run_job reads the receipt the runner printed", run.receipt == receipt and run.receipt_path == str(receipt_path) and run.exit_code == 0 and not run.timed_out)
    check("run_job keeps a log named for the tag", (work / "tag-a.log").is_file())
    rt.run_job(cells["h3-short"], "tag-plain", 900.0)
    check("run_job adds nothing when it is given no extra arguments", "--cancel-at" not in seen[1][0])

    def spawn_timeout(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw.get("timeout"), output=b"partial output")

    run = qp.LiveRuntime(soak, None, runner, work, spawn=spawn_timeout).run_job(cells["h3-short"], "tag-b", 5.0)
    check("a runner that times out comes back timed_out, exit -1, with no receipt", run.timed_out and run.receipt is None and run.exit_code == -1)
    check("the partial output of a runner that timed out is kept", (work / "tag-b.log").read_text(encoding="utf-8") == "partial output")
    bad_path = work / "bad.json"
    bad_path.write_text("{not json", encoding="utf-8")

    def spawn_bad(argv, **kw):
        return types.SimpleNamespace(returncode=1, stdout="receipt: " + str(bad_path) + "\n", stderr="boom")

    run = qp.LiveRuntime(soak, None, runner, work, spawn=spawn_bad).run_job(cells["h3-short"], "tag-c", 5.0)
    check("an unreadable receipt is a missing one, with the path and the exit code kept", run.receipt is None and run.receipt_path == str(bad_path) and run.exit_code == 1)

    def spawn_none(argv, **kw):
        return types.SimpleNamespace(returncode=2, stdout="no receipt line here", stderr="")

    run = qp.LiveRuntime(soak, None, runner, work, spawn=spawn_none).run_job(cells["h3-short"], "tag-d", 5.0)
    check("a runner that prints no receipt line has no path and keeps its exit code", run.receipt_path is None and run.receipt is None and run.exit_code == 2)
    done = soak.RunResult(0, "p.json", make_receipt("ltx25-short", 0, False), [])
    rec = rt.record(0, cells["ltx25-short"], "t", done, 0.0, 30.0)
    check("record builds the soak's own job record, ok, with the core's judged excess", rec["schema"] == soak.SCHEMA_JOB and rec["ok"] and rec["core_judged_excess_mb"] == 0.0)


# ------------------------------------------------------------------ the legs
def group_legs():
    cells, _ = qp.load_cells(qp.SOAK_PLAN)
    stamp = "20260101-000000"
    rt = FakeRuntime()
    rt.script[("run", "ltx25-short")] = [{"denoise": 12000.0}, {"denoise": 9000.0}]
    result = qp.run_switching(rt, cells, qp.SEQUENCE, stamp)
    check("switching runs the sequence in order", [c[1] for c in rt.calls] == list(qp.SEQUENCE))
    check("switching tags are unique and carry the stamp and the position",
          len({c[0] for c in rt.calls}) == len(qp.SEQUENCE) and rt.calls[2][0] == "qual-20260101-000000-sw02-h3-fasth3-omni-short")
    check("switching adds no extra runner arguments", all(c[2] == () for c in rt.calls))
    check("switching gives each job the plan's timeout plus the soak's slack", all(c[3] == cells[c[1]]["timeout_s"] + 120.0 for c in rt.calls))
    check("an all-green switch passes with no problems", result["ok"] and not result["problems"])
    check("switching reports warm over cold for the first cell", result["cold_warm"] and result["cold_warm"]["warm_over_cold"] == 0.75)
    check("switching returns the job records and the sequence", len(result["jobs"]) == len(qp.SEQUENCE) and result["sequence"] == list(qp.SEQUENCE))
    check("every switching record is the soak's own, ok", all(j.get("schema") == soak.SCHEMA_JOB and j["ok"] for j in result["jobs"]))
    check("switching reports the first cell's cold and warm in the by-cell view too", "ltx25-short" in result["cold_warm_by_cell"])
    check("the by-cell view names every cell of the six-job sequence, each visited twice",
          set(result["cold_warm_by_cell"]) == set(qp.CELLS) and all(v["visits"] == 2 for v in result["cold_warm_by_cell"].values()))
    check("the by-cell view names the source of the cold and warm figures",
          result["cold_warm_by_cell"]["ltx25-short"]["source"] == "result_denoise_ms" and result["cold_warm_by_cell"]["ltx25-short"]["same_measure"] is True)
    check("the switching jobs' figures all carry the engine's own denoising time, and the receipt can say so",
          qp.denoise_sources([result]) == {wid: ["result_denoise_ms"] for wid in qp.CELLS})
    check("the switching verdict names the sequence it judged and the one it was asked for, and how many jobs and cells that was",
          result["judged_sequence"] == list(qp.SEQUENCE) and result["expected_sequence"] == list(qp.SEQUENCE)
          and result["jobs_judged"] == len(qp.SEQUENCE) and result["cells_judged"] == len(qp.CELLS))

    # the claim reaches the judge: run_switching must hand it the sequence it was asked to run, or the judge cannot hold the records to it
    seen = {}
    real_judge = qp.judge_switch

    def spy_judge(jobs, sequence=None):
        seen["sequence"] = sequence
        return real_judge(jobs, sequence)

    qp.judge_switch = spy_judge
    try:
        qp.run_switching(FakeRuntime(), cells, qp.SEQUENCE, stamp)
    finally:
        qp.judge_switch = real_judge
    check("run_switching hands the judge the sequence it was asked to run (a call without it would leave the records' order unchecked)",
          seen.get("sequence") is not None and list(seen["sequence"]) == list(qp.SEQUENCE))

    rt = FakeRuntime()
    rt.script[("run", "h3-short")] = {"verdict": "FAIL"}
    result = qp.run_switching(rt, cells, qp.SEQUENCE, stamp)
    check("MUTANT a failed job stops the switching leg and fails it", not result["ok"] and len(rt.calls) == 2 and any("stopped early" in p for p in result["problems"]))
    check("...and the judge names the shortfall too: two jobs judged of the six asked for",
          result["jobs_judged"] == 2 and any("judged 2 job(s)" in p and f"asked for {len(qp.SEQUENCE)}" in p for p in result["problems"]))
    rt = FakeRuntime()
    rt.script[("run", "h3-short")] = {"core_vram": None}
    result = qp.run_switching(rt, cells, qp.SEQUENCE, stamp)
    check("MUTANT a hybrid job whose core was not sampled fails the leg (the soak's core_unmeasured)", not result["ok"] and len(rt.calls) == 2)
    rt = FakeRuntime()
    rt.script[("run", "ltx25-short")] = [{}, {"core_vram": {"pid": 1, "samples": 3, "peak_shared_mb": 900.0}}]
    result = qp.run_switching(rt, cells, qp.SEQUENCE, stamp)
    check("MUTANT a warm return that spills on the core fails the leg", not result["ok"] and len(rt.calls) == 4)

    rt = FakeRuntime()
    rt.busy_polls = 5
    before = rt.t
    idle, why = qp.wait_idle(rt)
    check("wait_idle waits out a job that is still active", idle and rt.t - before == 5 * qp.IDLE_POLL_S)
    rt = FakeRuntime()
    rt.busy_polls = 10000
    before = rt.t
    idle, why = qp.wait_idle(rt)
    check("MUTANT a job that never ends is refused after the grace, and named", (not idle) and "still active" in why and rt.t - before >= qp.IDLE_GRACE_S)
    rt = FakeRuntime()
    rt.busy_polls = 10000
    result = qp.run_switching(rt, cells, qp.SEQUENCE, stamp)
    check("MUTANT a stack that is not idle starts no job", rt.calls == [] and not result["ok"] and any("not idle" in p for p in result["problems"]))

    rt = FakeRuntime()
    results = qp.run_cancels(rt, cells, qp.CELLS, stamp)
    check("cancel runs every cell once, in order", [c[1] for c in rt.calls] == list(qp.CELLS))
    check("cancel adds the cell session's flags after the plan's own", all(c[2] == ("--cancel-at", "denoise:3", "--test-cancel-ms", "250") for c in rt.calls))
    check("cancel tags are unique and carry the stamp and the position", len({c[0] for c in rt.calls}) == 3 and rt.calls[1][0] == "qual-20260101-000000-cx01-h3-short")
    check("all-green cancels pass", len(results) == 3 and all(r["ok"] for r in results))
    check("cancel results carry the lag, its source and the receipt", all(abs(r["lag_s"] - 0.073) < 1e-9 and r["lag_source"] == "ws_event" and r["receipt"] for r in results))
    check("cancel reports the gateway's own unwind and the difference, ungated",
          all(r.get("gateway_unwind_ms") == 41.0 and r.get("driver_minus_gateway_ms") == 32.0 for r in results))
    rt = FakeRuntime()
    rt.gateway_ms = None
    results = qp.run_cancels(rt, cells, qp.CELLS, stamp)
    check("a cancel with no gateway record still passes and simply reports no gateway figure", all(r["ok"] and "gateway_unwind_ms" not in r for r in results))

    def cancel_result(**kw):
        runtime = FakeRuntime()
        runtime.script[("cancel", "ltx25-short")] = kw
        return qp.run_cancels(runtime, cells, ("ltx25-short",), stamp)[0]

    check("MUTANT cancel at 264 ms goes RED through the leg", not cancel_result(lag=0.264)["ok"])
    check("cancel at 250 ms passes through the leg", cancel_result(lag=0.250)["ok"])
    check("MUTANT cancel stamped by the hub poll goes RED through the leg", not cancel_result(source="hub_poll")["ok"])
    check("MUTANT cancel whose runner verdict is FAIL goes RED through the leg", not cancel_result(verdict="FAIL")["ok"])
    over = cancel_result(core_vram={"pid": 1, "samples": 3, "peak_shared_mb": 400.0})
    check("MUTANT a core that held 400 MB shared goes RED, judged 64 MB over", not over["ok"] and over["spill_mb"] == 64.0)
    inside = cancel_result(core_vram={"pid": 1, "samples": 3, "peak_shared_mb": 100.0})
    check("a core inside its 80 MB allowance and 256 MB floor passes, judged 0.0", inside["ok"] and inside["spill_mb"] == 0.0)
    unsampled = cancel_result(core_vram=None)
    check("MUTANT a cancel receipt with no core samples goes RED and says no judged spill figure",
          not unsampled["ok"] and any("no judged spill figure" in p for p in unsampled["problems"]))
    check("MUTANT a worker that spilled goes RED through the leg", not cancel_result(worker_spill=12.5)["ok"])
    runtime = FakeRuntime()
    runtime.script[("cancel", "ltx25-short")] = soak.RunResult(1, None, None, ["boom"])
    missing = qp.run_cancels(runtime, cells, ("ltx25-short",), stamp)[0]
    check("MUTANT a cancel run that brought no receipt goes RED and says so", not missing["ok"] and "no receipt" in missing["problems"][0] and missing["runner_exit"] == 1)
    runtime = FakeRuntime()
    runtime.script[("cancel", "ltx25-short")] = soak.RunResult(-1, None, None, [], timed_out=True)
    timed = qp.run_cancels(runtime, cells, ("ltx25-short",), stamp)[0]
    check("MUTANT a cancel run that timed out goes RED and the gateway is asked to unwind it", not timed["ok"] and runtime.cancels == 1 and "timed out" in timed["problems"][0])
    runtime = FakeRuntime()
    runtime.busy_polls = 10000
    stuck = qp.run_cancels(runtime, cells, qp.CELLS, stamp)
    check("MUTANT a stack that is not idle before a cancel run starts none and fails once", runtime.calls == [] and len(stuck) == 1 and not stuck[0]["ok"])

    rt = FakeRuntime()
    results = qp.run_gpu_legs(rt, ["switching", "cancel"], cells, qp.SEQUENCE, qp.CANCEL_AT, stamp)
    runs = [x for x in rt.log if x.startswith("run:")]
    n_switch = len(qp.SEQUENCE)
    check("the stack starts first and stops last, with every job between",
          rt.log[0] == "start" and rt.log[-1] == "stop" and len(runs) == n_switch + len(qp.CELLS))
    check("switching runs before cancel", "-sw00-" in runs[0] and f"-sw{n_switch - 1:02d}-" in runs[n_switch - 1] and "-cx00-" in runs[n_switch])
    check("one switching result and three cancel results", [r["leg"] for r in results] == ["switching", "cancel", "cancel", "cancel"])
    rt = FakeRuntime()
    results = qp.run_gpu_legs(rt, ["cancel"], cells, qp.SEQUENCE, qp.CANCEL_AT, stamp)
    check("a cancel-only run starts the stack and runs only cancel jobs", len(results) == 3 and all("-cx" in x for x in rt.log if x.startswith("run:")))
    rt = FakeRuntime()
    results = qp.run_gpu_legs(rt, ["switching"], cells, qp.SEQUENCE, qp.CANCEL_AT, stamp)
    check("a switching-only run runs no cancel job", len(results) == 1 and not any("-cx" in x for x in rt.log))
    rt = FakeRuntime()
    rt.start_result = (False, "the core did not become ready")
    results = qp.run_gpu_legs(rt, ["switching", "cancel"], cells, qp.SEQUENCE, qp.CANCEL_AT, stamp)
    check("MUTANT a stack that does not start runs no job, says so, and is still stopped",
          rt.log == ["start", "stop"] and len(results) == 1 and results[0]["leg"] == "stack" and not results[0]["ok"])
    rt = FakeRuntime()
    rt.crash_on = "-cx01-"
    try:
        qp.run_gpu_legs(rt, ["switching", "cancel"], cells, qp.SEQUENCE, qp.CANCEL_AT, stamp)
        raised = False
    except RuntimeError:
        raised = True
    check("MUTANT a runner that crashes mid-leg still stops the stack, and the crash propagates", raised and rt.log[-1] == "stop")


# ------------------------------------------------------------------ the command, end to end against the scripted runtime
def group_main():
    def drive(argv, runtime=None, lock_agent="OpenCode", faults=None, name="main"):
        work = fresh(name)
        lock = work / "gpu.lock"
        if lock_agent:
            lock.write_text(json.dumps({"agent": lock_agent, "pid": 1}), encoding="utf-8")
        built = []

        def factory(args, log_dir):
            built.append((args, log_dir))
            if runtime is None:
                raise AssertionError("the command built a runtime where none was expected")
            return runtime

        code = qp.main(["qualification_pass.py"] + argv, lock=lock, receipts=work / "receipts", out_root=work / "out", runtime_factory=factory, fault_suite_runner=faults)
        files = sorted((work / "receipts").glob("*_z256_*.json")) if (work / "receipts").is_dir() else []     # qualification and diagnostic receipts both
        doc = json.loads(files[-1].read_text(encoding="utf-8")) if files else None
        return code, doc, built, files

    gpu = ["--core-bin", "X", "--ckpts-dir", "Y", "--python", "Z"]

    def fake_faults(python):
        return [qp.judge_fault_suite("ipc_protocol", 0), qp.judge_fault_suite("ipc_adapters", 0)]

    code, doc, built, files = drive(["--dry-run", "switching", "cancel"])
    check("--dry-run exits 0 and builds nothing and writes nothing", code == 0 and not built and not files)
    try:
        drive(["not-a-leg"])
        refused_leg = False
    except SystemExit as exc:
        refused_leg = exc.code == 2
    check("MUTANT an unknown leg is refused by the parser with exit 2", refused_leg)
    code, doc, built, files = drive(["switching"] + gpu)
    check("MUTANT a GPU leg with no --agent is refused (2) before anything is built", code == 2 and not built and not files)
    code, doc, built, files = drive(["switching", "--agent", "OpenCode"] + gpu, lock_agent="cursor")
    check("MUTANT a GPU leg while another agent holds the lease is refused (2)", code == 2 and not built and not files)
    code, doc, built, files = drive(["switching", "--agent", "OpenCode"] + gpu, lock_agent=None)
    check("MUTANT a GPU leg with no lock file is refused (2)", code == 2 and not built and not files)
    code, doc, built, files = drive(["switching", "--agent", "OpenCode", "--sequence", "ltx25-short,nope,ltx25-short"] + gpu)
    check("MUTANT a sequence naming a cell the pass does not run is refused (2)", code == 2 and not built and not files)

    rt = FakeRuntime()
    rt.checks = [("the stack can start", False, "something already listens on port 31100"), ("no filed jobs", True, "0 job(s)")]
    code, doc, built, files = drive(["switching", "cancel", "--agent", "OpenCode"] + gpu, runtime=rt)
    check("MUTANT a RED preflight exits 3 with nothing started and no receipt", code == 3 and rt.log == [] and not files)
    rt = FakeRuntime()
    code, doc, built, files = drive(["switching", "cancel", "--preflight-only"] + gpu, runtime=rt, lock_agent=None)
    check("--preflight-only needs neither an agent nor a lease, starts nothing, and exits 0 on GREEN", code == 0 and rt.log == [] and len(built) == 1 and not files)
    rt = FakeRuntime()
    rt.checks = [("the core is fresh", False, "built from an older commit")]
    code, doc, built, files = drive(["cancel", "--preflight-only"] + gpu, runtime=rt, lock_agent=None)
    check("--preflight-only exits 3 on RED", code == 3 and rt.log == [])
    code, doc, built, files = drive(["fault-suites", "--preflight-only"])
    check("--preflight-only with no GPU leg has nothing to check and exits 0", code == 0 and not built)

    code, doc, built, files = drive(["fault-suites"], faults=fake_faults)
    check("fault-suites alone builds no runtime, writes a pass receipt, exits 0",
          code == 0 and not built and len(files) == 1 and files[0].name.endswith("_z256_qualification_pass.json") and doc["ok"] and len(doc["results"]) == 2)
    code, doc, built, files = drive([], faults=fake_faults)
    check("no leg named means fault-suites alone", code == 0 and not built and doc["legs"] == ["fault-suites"])
    code, doc, built, files = drive(["fault-suites"], faults=lambda python: [qp.judge_fault_suite("ipc_protocol", 1)])
    check("MUTANT a failing fault suite exits 1 and the receipt says fail", code == 1 and files[0].name.endswith("_fail.json") and not doc["ok"])

    rt = FakeRuntime()
    code, doc, built, files = drive(["fault-suites", "switching", "cancel", "--agent", "OpenCode"] + gpu, runtime=rt, faults=fake_faults)
    check("a full green pass exits 0 with a pass receipt", code == 0 and len(files) == 1 and files[0].name.endswith("_z256_qualification_pass.json") and doc["ok"])
    check("the default run's receipt is a qualification receipt: its own schema, diagnostic false, no reasons, the plain verdict",
          doc["schema"] == "zethus.z256-qualification/v1" and doc["diagnostic"] is False and doc["not_a_qualification_pass"] == [] and doc["verdict"] == "PASS")
    check("the full pass's receipt holds the fault suites, the switch and the three cancels",
          [r["leg"] for r in doc["results"]] == ["fault-suites", "fault-suites", "switching", "cancel", "cancel", "cancel"])
    check("the full pass starts and stops the stack once, around its switching jobs and its three cancel jobs",
          rt.log[0] == "start" and rt.log[-1] == "stop" and rt.log.count("start") == 1 and rt.log.count("stop") == 1
          and len([x for x in rt.log if x.startswith("run:")]) == len(qp.SEQUENCE) + len(qp.CELLS))
    check("the receipt records the agent, the sequence, the cancel trigger, the plan hash and the core",
          doc["agent"] == "OpenCode" and doc["sequence"] == list(qp.SEQUENCE) and doc["cancel_at"] == "denoise:3" and len(doc["plan_sha256"]) == 64 and doc["core"]["fresh"] is True)
    check("the receipt's switching result carries its job records", len(doc["results"][2]["jobs"]) == len(qp.SEQUENCE))
    check("the receipt names the span every cell's denoise figure carries (ZCode-1's Z-263 note)",
          doc["denoise_sources"] == {wid: ["result_denoise_ms"] for wid in qp.CELLS})
    check("the runtime was built with the logs under the run's own folder", len(built) == 1 and built[0][1].name == "logs")
    code, doc, built, files = drive(["fault-suites"], faults=fake_faults, name="main_sources")
    check("a receipt with no switching jobs names no denoise sources", code == 0 and doc["denoise_sources"] == {})

    rt = FakeRuntime()
    rt.script[("cancel", "h3-short")] = {"lag": 0.264}
    code, doc, built, files = drive(["switching", "cancel", "--agent", "OpenCode"] + gpu, runtime=rt)
    check("MUTANT a 264 ms cancel makes the pass exit 1 with a fail receipt", code == 1 and files[0].name.endswith("_fail.json") and not doc["ok"])
    check("the RED receipt names which cell was over the law", [r["workload"] for r in doc["results"] if r["leg"] == "cancel" and not r["ok"]] == ["h3-short"])
    rt = FakeRuntime()
    rt.start_result = (False, "the core did not become ready")
    code, doc, built, files = drive(["switching", "--agent", "OpenCode"] + gpu, runtime=rt)
    check("MUTANT a stack that does not start exits 4, runs no job, stops once, and files a receipt", code == 4 and rt.log == ["start", "stop"] and len(files) == 1)
    rt = FakeRuntime()
    rt.crash_on = "-sw01-"
    code, doc, built, files = drive(["switching", "cancel", "--agent", "OpenCode"] + gpu, runtime=rt)
    check("MUTANT a crash inside a leg exits 5, stops the stack, and files a RED receipt that names it",
          code == 5 and rt.log[-1] == "stop" and doc is not None and not doc["ok"] and any(r["leg"] == "crash" and "blew up" in r["problems"][0] for r in doc["results"]))
    rt = FakeRuntime()
    code, doc, built, files = drive(["switching", "--agent", "OpenCode", "--sequence", "ltx25-short,h3-short,ltx25-short"] + gpu, runtime=rt)
    check("--sequence changes the switching order", code == 0 and [c[1] for c in rt.calls] == ["ltx25-short", "h3-short", "ltx25-short"])
    rt = FakeRuntime()
    code, doc, built, files = drive(["cancel", "--agent", "OpenCode", "--cancel-at", "denoise:5"] + gpu, runtime=rt)
    check("--cancel-at changes the trigger the runner is given", code == 0 and all(c[2][:2] == ("--cancel-at", "denoise:5") for c in rt.calls))

    # Argon msg-132 ruling 2(a): the pass runs the default six jobs; a custom --sequence is a diagnostic that names itself and cannot close a Z-256 criterion
    check("--sequence is None unless given, so the default run is judged on the module's own six jobs",
          qp.parse_args([]).sequence is None and qp.parse_args(["switching"]).sequence is None and qp.parse_args(["switching", "--sequence", "a,b"]).sequence == "a,b")
    short = ["ltx25-short", "h3-short", "ltx25-short"]
    rt = FakeRuntime()
    code, doc, built, files = drive(["switching", "--agent", "OpenCode", "--sequence", ",".join(short)] + gpu, runtime=rt, name="main_diag_short")
    check("MUTANT a three-job run (A, B, A) that the judge passes is filed as a diagnostic, never as a qualification receipt",
          code == 0 and len(files) == 1 and files[0].name.endswith("_z256_diagnostic_pass.json") and "qualification" not in files[0].name
          and doc["ok"] is True and doc["results"][0]["jobs_judged"] == 3)
    check("a diagnostic receipt names itself: its own schema, diagnostic true, a reason that names --sequence, a verdict that says not a qualification pass",
          doc["schema"] == "zethus.z256-diagnostic/v1" and doc["diagnostic"] is True and len(doc["not_a_qualification_pass"]) == 1
          and "--sequence" in doc["not_a_qualification_pass"][0] and doc["verdict"].startswith("DIAGNOSTIC PASS") and "not a qualification pass" in doc["verdict"])
    rt = FakeRuntime()
    rt.script[("run", "h3-short")] = {"verdict": "FAIL"}
    code, doc, built, files = drive(["switching", "--agent", "OpenCode", "--sequence", ",".join(short)] + gpu, runtime=rt, name="main_diag_fail")
    check("a diagnostic that goes RED is a diagnostic fail: exit 1, _z256_diagnostic_fail.json, a verdict that says DIAGNOSTIC FAIL",
          code == 1 and len(files) == 1 and files[0].name.endswith("_z256_diagnostic_fail.json") and doc["ok"] is False and doc["verdict"].startswith("DIAGNOSTIC FAIL"))
    rt = FakeRuntime()
    code, doc, built, files = drive(["switching", "--agent", "OpenCode", "--sequence", ",".join(qp.SEQUENCE)] + gpu, runtime=rt, name="main_diag_default_flag")
    check("a --sequence equal to the default is the default run: a qualification receipt, not a diagnostic",
          code == 0 and len(files) == 1 and files[0].name.endswith("_z256_qualification_pass.json") and doc["diagnostic"] is False and doc["not_a_qualification_pass"] == [])
    rt = FakeRuntime()
    code, doc, built, files = drive(["switching", "--agent", "OpenCode", "--sequence", ",".join([qp.CELLS[1], qp.CELLS[0], qp.CELLS[2]] * 2)] + gpu, runtime=rt, name="main_diag_reorder")
    check("MUTANT the same six cells in another order (B, A, C, B, A, C) are a diagnostic",
          code == 0 and len(files) == 1 and files[0].name.endswith("_z256_diagnostic_pass.json") and doc["diagnostic"] is True)
    rt = FakeRuntime()
    code, doc, built, files = drive(["cancel", "--agent", "OpenCode", "--allow-stale-core"] + gpu, runtime=rt, name="main_diag_stale")
    check("MUTANT --allow-stale-core is a look, never the pass: filed as a diagnostic that names the stale core",
          code == 0 and len(files) == 1 and files[0].name.endswith("_z256_diagnostic_pass.json") and doc["diagnostic"] is True
          and len(doc["not_a_qualification_pass"]) == 1 and "--allow-stale-core" in doc["not_a_qualification_pass"][0])
    code, doc, built, files = drive(["fault-suites", "--allow-stale-core"], faults=fake_faults, name="main_diag_stale_cpu")
    check("--allow-stale-core with no GPU leg touches no core, so the run is not a diagnostic",
          code == 0 and len(files) == 1 and files[0].name.endswith("_z256_qualification_pass.json") and doc["diagnostic"] is False)

    claims = []
    real_judge = qp.judge_switch

    def spy_judge(jobs, sequence=None):
        claims.append(None if sequence is None else list(sequence))
        return real_judge(jobs, sequence)

    qp.judge_switch = spy_judge
    try:
        drive(["switching", "--agent", "OpenCode"] + gpu, runtime=FakeRuntime(), name="main_claim_default")
        drive(["switching", "--agent", "OpenCode", "--sequence", ",".join(short)] + gpu, runtime=FakeRuntime(), name="main_claim_custom")
    finally:
        qp.judge_switch = real_judge
    check("the command's judge is asked for the six jobs on a default run and for the custom order on a diagnostic",
          claims == [list(qp.SEQUENCE), short])

    def dry(legs_and_options):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = qp.main(["qualification_pass.py"] + legs_and_options + ["--dry-run"])
        return code, out.getvalue()

    code, text = dry(["switching", "--sequence", ",".join(short)])
    check("--dry-run on a custom sequence says so: not a qualification pass, and why", code == 0 and "NOT A QUALIFICATION PASS" in text and "--sequence" in text)
    code, text = dry(["switching", "cancel"])
    check("--dry-run on the default sequence says nothing of the kind", code == 0 and "NOT A QUALIFICATION PASS" not in text and " -> ".join(qp.SEQUENCE) in text)
    reasons = qp.diagnostic_reasons
    check("diagnostic_reasons: the default sequence on every GPU leg is no diagnostic", reasons(["switching", "cancel"], list(qp.SEQUENCE)) == [])
    check("diagnostic_reasons: a custom sequence is one, and it names --sequence", len(reasons(["switching"], short)) == 1 and "--sequence" in reasons(["switching"], short)[0])
    check("diagnostic_reasons: a custom sequence with no switching leg is never run, so it is no diagnostic", reasons(["cancel"], short) == [] and reasons([], short) == [])
    check("diagnostic_reasons: --allow-stale-core is one on a GPU leg and none with no GPU leg",
          len(reasons(["cancel"], list(qp.SEQUENCE), True)) == 1 and reasons([], list(qp.SEQUENCE), True) == [])
    check("diagnostic_reasons: a custom sequence and a stale core are both named", len(reasons(["switching"], short, True)) == 2)
    check("MUTANT diagnostic_reasons: an empty sequence is a diagnostic, not the default", len(reasons(["switching"], [])) == 1)


group_judges()
group_cells()
group_runtime()
group_legs()
group_main()
shutil.rmtree(WORK, ignore_errors=True)

print(f"[{checks - len(failures)} PASS / {len(failures)} FAIL] probe_qualification_pass")
raise SystemExit(1 if failures else 0)
