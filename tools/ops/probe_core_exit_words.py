"""Z-810: the gateway's words for a dead zethus-core.

When the core ends abnormally the gateway used to read a bare number ("native core
event channel closed (core exit code 3221226505)") with nothing to say what the
number means. This slice declares ``kExitTerminate = 70`` in the core's CLI header
and gives the gateway client the table that turns the number into words.

CPU only, torch-free, no card, no gateway, writes nothing (it reads
``backend/app/engine/ipc/native_client.py`` and ``native/core/include/zethus/core/cli.hpp``).

Cases:
  C1..C6   the exit-words table: 3, 0xC0000409 (the fast-fail), 70 (the declared
           terminate exit), and the unmapped codes that carry no words
  C7       the signed/unsigned mask: every table key maps its negative spelling to
           the same words (Windows statuses are unsigned 32-bit; a signed read of
           0xC0000409 is -1073740791)
  C8..C10  ``_with_exit_code``'s three branches: a known code appends its words, an
           unknown code appends the number alone, and no reader - or a reader
           without a code - leaves the words alone or says the code is unavailable
  C11      the header pin: cli.hpp declares ``inline constexpr int kExitTerminate = 70;``
           beside the three CLI exits (0, 1, 2)

Mutants M1..M6 re-run the whole case suite against a mutated copy of
``native_client.py`` executed in a sandbox namespace (a corrupted word, a lost key,
a dropped mask, a drifted constant, a wording-less formatter); M7 and M8 re-run it
against mutated header texts (a wrong value, the line gone). Every mutant must turn
at least one case red - a suite that stays green under a mutation pins nothing.

Exit 0 = ``ALL PASS (11 cases, 8 mutants caught, 0 skipped)``.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
NC_PATH = BACKEND / "app" / "engine" / "ipc" / "native_client.py"
HEADER_PATH = ROOT / "native" / "core" / "include" / "zethus" / "core" / "cli.hpp"

ABORT = "the runtime's abort ended the core"
FASTFAIL = "the runtime's fast-fail ended the core (an exception nothing caught, abort, or a failed stack check)"
TERMINATE = "the core ended through std::terminate or abort() (an exception nothing caught, or an abort call)"
DEATH_WORDS = "native core event channel closed"

TERMINATE_PIN = re.compile(r"inline\s+constexpr\s+int\s+kExitTerminate\s*=\s*70\s*;")
CLI_EXIT_PIN = re.compile(r"inline\s+constexpr\s+int\s+kExit(?:Ok\s*=\s*0|Failure\s*=\s*1|Usage\s*=\s*2)\s*;")


def header_pin_ok(text: str) -> bool:
    """C11's rule: the terminate exit is declared with its value 70, and the three CLI
    exits (0, 1, 2) still stand beside it."""
    return bool(TERMINATE_PIN.search(text)) and len(CLI_EXIT_PIN.findall(text)) == 3


def bare(nc):
    """A ``ZethusCoreClient`` with no channels: ``_with_exit_code`` reads only
    ``_exit_code``, so an instance built without ``__init__`` exercises it fully."""
    return nc.ZethusCoreClient.__new__(nc.ZethusCoreClient)


class _Namespace:
    """Attribute view over an exec'd module namespace: ``case_results`` reads the
    subject's members the same way it reads the real module."""

    def __init__(self, ns: dict):
        self.__dict__ = ns


def exec_client_source(src: str, tag: str) -> _Namespace:
    """The (mutated) ``native_client.py`` source, compiled and run in a sandbox namespace
    as a member of the imported ipc package, so its relative imports resolve."""
    ns: dict = {"__name__": f"z810_{tag}", "__package__": "app.engine.ipc",
                "__file__": str(NC_PATH), "__doc__": None}
    exec(compile(src, f"{NC_PATH}#{tag}", "exec"), ns)  # noqa: S102 - the probe's own subject, read from the tree
    return _Namespace(ns)


def case_results(nc, header_text: str) -> list[tuple[str, bool, str]]:
    """C1..C11 against one ``native_client`` namespace and one cli.hpp text. Returns
    (name, ok, detail) and prints nothing: the real run prints each line, a mutant's
    red is summarized by the cases that caught it."""
    out: list[tuple[str, bool, str]] = []
    words_table = nc.CORE_EXIT_WORDS

    out.append(("C1 exit 3 is named (the runtime's abort)",
                nc.core_exit_words(3) == ABORT, repr(nc.core_exit_words(3))))
    out.append(("C2 exit 3221226505 (0xC0000409) is named (the fast-fail)",
                nc.core_exit_words(3221226505) == FASTFAIL, repr(nc.core_exit_words(3221226505))))
    out.append(("C3 the signed spelling -1073740791 says the same words",
                nc.core_exit_words(-1073740791) == FASTFAIL, repr(nc.core_exit_words(-1073740791))))
    ok4 = (nc.CORE_TERMINATE_EXIT_CODE == 70
           and nc.core_exit_words(70) == TERMINATE
           and nc.core_exit_words(nc.CORE_TERMINATE_EXIT_CODE) == TERMINATE)
    out.append(("C4 exit 70 is the declared terminate exit with its words", ok4,
                f"const={nc.CORE_TERMINATE_EXIT_CODE!r} words={nc.core_exit_words(70)!r}"))
    unmapped = {c: nc.core_exit_words(c) for c in (0, 1, 2, 42, 259, -9, 0xDEADBEEF)}
    out.append(("C5 unmapped codes carry no words (the number stands alone)",
                all(w == "" for w in unmapped.values()), repr(unmapped)))
    out.append(("C6 the table holds exactly the three declared keys",
                set(words_table) == {3, 0xC0000409, 70}, repr(sorted(hex(k) for k in words_table))))
    drifted = [hex(k) for k in words_table if nc.core_exit_words(k - (1 << 32)) != words_table[k]]
    out.append(("C7 every key's signed spelling maps to the same words (the mask)",
                not drifted, repr(drifted)))

    client = bare(nc)
    client._exit_code = lambda: 3221226505
    got = client._with_exit_code(DEATH_WORDS)
    out.append(("C8 a known code appends its words",
                got == f"{DEATH_WORDS} (core exit code 3221226505: {FASTFAIL})", repr(got)))
    client._exit_code = lambda: 42
    got = client._with_exit_code(DEATH_WORDS)
    out.append(("C9 an unknown code appends the number alone (no bogus text)",
                got == f"{DEATH_WORDS} (core exit code 42)", repr(got)))

    def gone():
        raise RuntimeError("the core is gone, its code with it")

    no_reader = bare(nc)                     # nothing set on the instance: the class default None reads
    none_reader = bare(nc)
    none_reader._exit_code = lambda: None
    raise_reader = bare(nc)
    raise_reader._exit_code = gone
    got_no = no_reader._with_exit_code(DEATH_WORDS)
    got_none = none_reader._with_exit_code(DEATH_WORDS)
    got_raise = raise_reader._with_exit_code(DEATH_WORDS)
    ok10 = (got_no == DEATH_WORDS
            and got_none == f"{DEATH_WORDS} (core exit code not available)"
            and got_raise == f"{DEATH_WORDS} (core exit code not available)")
    out.append(("C10 no reader leaves the words; a reader without a code says so", ok10,
                f"absent={got_no!r} none={got_none!r} raise={got_raise!r}"))

    out.append(("C11 cli.hpp declares kExitTerminate = 70 beside the CLI exits",
                header_pin_ok(header_text), TERMINATE_PIN.pattern))
    return out


def suite(nc, header_text: str) -> list[tuple[str, bool, str]]:
    """The case suite, exception-safe: a subject that cannot even run is red, never a crash."""
    try:
        return case_results(nc, header_text)
    except Exception as exc:                 # noqa: BLE001 - a suite that cannot run is a failing case
        return [("C-suite", False, f"the case suite itself failed: {type(exc).__name__}: {exc}")]


# Each source mutant is (tag, what changed, the anchor it rewrites, the rewrite). The anchor
# must stand in native_client.py byte for byte; a drifted anchor is a hole, not a skip.
SOURCE_MUTANTS = (
    ("M1", "the abort entry's words corrupted (it now says the fast-fail)",
     '    3: "the runtime\'s abort ended the core",',
     '    3: "the runtime\'s fast-fail ended the core (an exception nothing caught, abort, or a failed stack check)",'),
    ("M2", "the fast-fail key corrupted (0xC0000408, off by one)",
     '    0xC0000409: "the runtime\'s fast-fail ended the core (an exception nothing caught, abort, or a failed stack check)",',
     '    0xC0000408: "the runtime\'s fast-fail ended the core (an exception nothing caught, abort, or a failed stack check)",'),
    ("M3", "the signed/unsigned mask dropped",
     '    return CORE_EXIT_WORDS.get(int(code) & 0xFFFFFFFF, "")',
     '    return CORE_EXIT_WORDS.get(int(code), "")'),
    ("M4", "the terminate constant drifted to 71",
     "CORE_TERMINATE_EXIT_CODE = 70",
     "CORE_TERMINATE_EXIT_CODE = 71"),
    ("M5", "the terminate words corrupted (they say a clean end)",
     '    CORE_TERMINATE_EXIT_CODE: "the core ended through std::terminate or abort() (an exception nothing caught, or an abort call)",',
     '    CORE_TERMINATE_EXIT_CODE: "the core ended cleanly",'),
    ("M6", "_with_exit_code drops the translated words",
     '''        return f"{words} (core exit code {int(code)}{': ' + said if said else ''})"''',
     '''        return f"{words} (core exit code {int(code)})"'''),
)

# The header mutants run the suite against a mutated copy of cli.hpp's text: a wrong
# value, and the declaration gone. The pin must reject both.
HEADER_MUTANTS = (
    ("M7", "the header declares kExitTerminate = 71",
     "inline constexpr int kExitTerminate = 70;",
     "inline constexpr int kExitTerminate = 71;"),
    ("M8", "the header's kExitTerminate line is gone",
     "inline constexpr int kExitTerminate = 70;",
     ""),
)


def judge_mutant(name: str, what: str, results: list[tuple[str, bool, str]],
                 failures: list[str]) -> bool:
    """True when at least one case went red under the mutation."""
    reds = [n for n, ok, _ in results if not ok]
    if reds:
        print(f"PASS {name} {what}: red on {'; '.join(reds)}")
        return True
    print(f"FAIL {name} {what}: the suite stayed green under the mutation")
    failures.append(name)
    return False


def main() -> int:
    header = HEADER_PATH.read_text(encoding="utf-8")
    sys.path.insert(0, str(BACKEND))
    import app.engine.ipc.native_client as nc

    failures: list[str] = []
    results = suite(nc, header)
    for name, ok, detail in results:
        print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
        if not ok:
            failures.append(name)
    cases = len(results)

    src = NC_PATH.read_text(encoding="utf-8")
    caught = 0
    for name, what, old, new in SOURCE_MUTANTS:
        if old not in src:
            print(f"FAIL {name} {what}: the mutation's anchor is gone from native_client.py "
                  "(a drifted anchor is a hole, not a skip)")
            failures.append(f"{name} anchor")
            continue
        caught += int(judge_mutant(name, what, suite(exec_client_source(src.replace(old, new, 1), name), header),
                                   failures))
    for name, what, old, new in HEADER_MUTANTS:
        if old not in header:
            print(f"FAIL {name} {what}: the mutation's anchor is gone from cli.hpp "
                  "(a drifted anchor is a hole, not a skip)")
            failures.append(f"{name} anchor")
            continue
        caught += int(judge_mutant(name, what, suite(nc, header.replace(old, new, 1)), failures))

    if failures:
        print(f"FAILED {len(failures)}: " + "; ".join(failures))
        return 1
    print(f"ALL PASS ({cases} cases, {caught} mutants caught, 0 skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
