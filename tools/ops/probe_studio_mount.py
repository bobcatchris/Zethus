"""Z-015: the gateway serves the built studio only when asked, and then without disturbing anything else.

The desktop window opens the studio from the gateway's own port (same origin as the API), so there is no
dev server and no proxy. That mount must be

* off by default: with ZETHUS_SERVE_STUDIO unset, the gateway has no `/` page and every route behaves as
  before (the browser workflow goes through the dev server and never needs it);
* on with ZETHUS_SERVE_STUDIO=1: `/` is the built page, hashed assets are cached for a year, the entry page
  is revalidated on every load (a rebuild renames every asset), and every API route, the output files and
  the live socket keep precedence over the page;
* inert when the studio has not been built (no `frontend/dist/index.html`).

CPU only: each scenario runs in its own interpreter against the ASGI app through a test client that never
enters the lifespan, so no engine worker starts and the GPU is not touched (safe next to a running gateway).

    python tools/ops/probe_studio_mount.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
DIST = ROOT / "frontend" / "dist"
VENV_PYTHON = Path(os.environ.get("ZETHUS_PYTHON") or r"G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe")
MARK = "CHECK "


def _child(scenario: str) -> None:
    sys.path.insert(0, str(BACKEND))
    from app import config
    if scenario == "no-dist":
        scratch = ROOT / "Temp"
        scratch.mkdir(exist_ok=True)
        config.STUDIO_DIST = Path(tempfile.mkdtemp(prefix="studio-empty-", dir=scratch))
    from app.main import app
    from fastapi.testclient import TestClient

    client = TestClient(app)      # not entered as a context manager: no lifespan, no engine worker
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    studio = [r for r in app.routes if getattr(r, "name", "") == "studio"]
    names = [getattr(r, "name", "") for r in app.routes]
    root = client.get("/")

    if scenario in ("off", "no-dist"):
        check("no studio route", not studio, f"routes: {names[-3:]}")
        check("GET / has no page (404)", root.status_code == 404, f"got {root.status_code}")
    else:
        index_html = (DIST / "index.html").read_text(encoding="utf-8")
        check("studio route exists", len(studio) == 1)
        check("studio is the last route (everything else matches first)", names[-1] == "studio", f"last: {names[-1]}")
        ws_at = next((i for i, r in enumerate(app.routes) if getattr(r, "path", "") == config.WS_PATH), -1)
        check("live socket route comes before the studio", 0 <= ws_at < len(names) - 1, f"ws at {ws_at}")
        check("GET / is the built page", root.status_code == 200 and "text/html" in root.headers.get("content-type", "")
              and root.text == index_html, f"{root.status_code} {root.headers.get('content-type')}")
        check("entry page is always revalidated", root.headers.get("cache-control") == "no-cache",
              str(root.headers.get("cache-control")))
        etag = root.headers.get("etag", "")
        again = client.get("/", headers={"If-None-Match": etag}) if etag else None
        check("entry page revalidates to 304 with its ETag", again is not None and again.status_code == 304,
              f"etag {etag!r} -> {None if again is None else again.status_code}")
        explicit = client.get("/index.html")
        check("GET /index.html also answers", explicit.status_code == 200 and explicit.text == index_html)
        assets = sorted((DIST / "assets").glob("*.js"))
        check("the build has a script asset", bool(assets))
        if assets:
            asset = client.get(f"/assets/{assets[0].name}")
            check("hashed asset is served as script", asset.status_code == 200 and "javascript" in asset.headers.get("content-type", ""),
                  f"{asset.status_code} {asset.headers.get('content-type')}")
            check("hashed asset is cached for a year", "max-age=31536000" in asset.headers.get("cache-control", "")
                  and "immutable" in asset.headers.get("cache-control", ""), str(asset.headers.get("cache-control")))
        check("an unknown path is still 404", client.get("/no-such-file.txt").status_code == 404)
        check("a path outside the build is refused", client.get("/..%2f..%2fconfig.py").status_code in (400, 404))
        check("unknown /outputs file is 404 (not the page)", client.get("/outputs/none.mp4").status_code == 404)
        jobs = client.get("/api/v1/jobs/nope")
        check("unknown job is the API's 404, not the page", jobs.status_code == 404 and "unknown job_id" in jobs.text, jobs.text[:80])

    health = client.get("/api/v1/system/health")
    check("health answers", health.status_code == 200 and "status" in health.json(), str(health.status_code))
    presets = client.get("/api/v1/presets")
    check("presets answer", presets.status_code == 200 and "presets" in presets.json(), str(presets.status_code))
    models = client.get("/api/v1/models")
    check("models answer", models.status_code == 200 and "models" in models.json(), str(models.status_code))
    outputs = client.get("/api/v1/outputs")
    check("outputs listing answers", outputs.status_code == 200 and "outputs" in outputs.json(), str(outputs.status_code))

    for name, ok, detail in results:
        print(MARK + json.dumps({"scenario": scenario, "name": name, "ok": ok, "detail": detail}))


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        _child(sys.argv[2])
        return 0
    if not VENV_PYTHON.is_file():
        print(f"python not found at {VENV_PYTHON} (set ZETHUS_PYTHON)")
        return 2
    if not (DIST / "index.html").is_file():
        print(f"frontend/dist is not built ({DIST}); run `npm run build` in frontend first")
        return 2
    scenarios = (("off", {}), ("on", {"ZETHUS_SERVE_STUDIO": "1"}), ("no-dist", {"ZETHUS_SERVE_STUDIO": "1"}))
    total = failed = 0
    for scenario, extra in scenarios:
        env = {k: v for k, v in os.environ.items() if k != "ZETHUS_SERVE_STUDIO"}
        env.update(extra)
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run([str(VENV_PYTHON), str(Path(__file__).resolve()), "--child", scenario],
                              cwd=str(BACKEND), env=env, capture_output=True, text=True, timeout=180)
        rows = [json.loads(line[len(MARK):]) for line in proc.stdout.splitlines() if line.startswith(MARK)]
        if proc.returncode != 0 or not rows:
            print(f"[{scenario}] child failed (exit {proc.returncode})\n{proc.stdout[-1500:]}\n{proc.stderr[-2500:]}")
            return 1
        print(f"--- scenario: {scenario} " + {"off": "(ZETHUS_SERVE_STUDIO unset)", "on": "(ZETHUS_SERVE_STUDIO=1)",
                                              "no-dist": "(ZETHUS_SERVE_STUDIO=1, nothing built)"}[scenario])
        for row in rows:
            total += 1
            failed += 0 if row["ok"] else 1
            print(f"  [{'PASS' if row['ok'] else 'FAIL'}] {row['name']}" + ("" if row["ok"] else f"  <- {row['detail']}"))
    print(f"\n{total - failed}/{total} checks passed")
    print("ALL PASS" if not failed else "FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
