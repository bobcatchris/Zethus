# Desktop window: the studio in its own app window

`desktop\Zethus Studio.exe` opens the studio in a native window and looks after the engine for you: it
finds the engine if it is running, starts it if it is not, and stops it again when you close the window.
It is optional. `npm run dev`, the browser workflow, the phone companion and the gateway defaults are
unchanged, and nothing in `frontend/` knows the window exists.

## Build it

Needs the Rust toolchain (`stable-x86_64-pc-windows-msvc`, with Visual Studio's C++ build tools) and the
WebView2 runtime that ships with Windows 11. No Tauri CLI is needed.

```
powershell -File tools\ops\build_desktop.ps1            # builds the studio if needed, then the exe (a few minutes the first time)
powershell -File tools\ops\build_desktop.ps1 -Studio    # rebuild the studio (npm run build) first
```

The result is `desktop\Zethus Studio.exe` (3.4 MB, gitignored). Every build artifact stays on S:
(cargo's registry and output go to `Temp\cargo-home` and `Temp\cargo-target`); nothing is written to C:.

**The exe does not contain the studio.** The engine serves `frontend\dist`, so after a UI change
`npm run build` in `frontend/` is enough and the exe needs no rebuild.

## What happens when you open it

The window appears at once on a start page that says what it is doing, then moves on to the studio.

| Situation | What the window does |
|---|---|
| An engine already answers on port 31100 | Attaches to it. If the engine serves the studio (started by this window, or with `ZETHUS_SERVE_STUDIO=1`) the window shows that address. If not, it falls back to the dev server on 31101 when that is running. |
| Nothing answers | Starts the engine with `tools\ops\start_backend.ps1` (the same script you would run by hand), waits up to four minutes (the first start after a reboot loads the models), then opens the studio. |
| A Zethus process is alive but not answering yet | Waits for it. It never starts a second engine and never restarts one (the one-GPU-process rule is enforced by the script, and CI checks that the window cannot pass `-Restart`). |
| Neither the engine's own page nor the dev server is available | Shows what is missing and the command that fixes it, instead of a blank window. |

A second launch brings the first window forward instead of starting another.

**Closing.** If this window started the engine, closing it stops the engine (`tools\ops\stop_backend.ps1`),
so the GPU is released. If it attached to an engine that was already running, that engine is left alone.
If a generation is running on an engine the window started, closing asks first: **Close anyway** cancels
the job and stops the engine, **Keep working** returns to the studio.

## Settings

All optional, set in the environment before opening the exe.

| Variable | Default | Effect |
|---|---|---|
| `ZETHUS_ROOT` | the folder the exe was built in, else the first folder above it that has `tools\ops\start_backend.ps1` | Where the repo is. |
| `ZETHUS_PORT` | `31100` | The engine's port. |
| `ZETHUS_FRONTEND_PORT` | `31101` | The dev server used as the fallback page. |
| `ZETHUS_KEEP_ENGINE` | off | `1`: closing the window leaves an engine it started running. |
| `ZETHUS_PYTHON` | the project's Python | Passed to `start_backend.ps1`. |
| `ZETHUS_SERVE_STUDIO` | off | `1` makes the **gateway** serve `frontend\dist` on its own port, same origin as the API. The window sets it when it starts the engine. Off, the gateway behaves exactly as before; the page is mounted after every route, so no API path, `/outputs` or the live socket is affected. |

The window keeps its own saved settings (theme, session) in `Temp\desktop-profile`. Delete that folder to
reset them. The last launch attempt's output is in `backend\logs\desktop-launch.log`; the engine's own log
is `backend\logs\backend-31100.log`.

The window grants no native capability to the page it shows: the studio cannot call into the app (the window
probe checks this), and CI rejects a capability granted to a remote page.

## What it is not

- **Not a self-contained package.** The exe is the window plus an engine supervisor. The repo, the Python
  environment, the models and `frontend\dist` must be on the machine. There is no installer
  (`bundle.active` stays false: installer tools would download to the system drive).
- **Windows only**, and **unsigned**: SmartScreen may warn the first time.
- **Killing the exe from Task Manager leaves the engine running.** Stop it with
  `powershell -File tools\ops\stop_backend.ps1`.
- An engine started by hand without `ZETHUS_SERVE_STUDIO=1` has no page of its own. The window then uses
  the dev server if it is running and otherwise says so. Stop that engine with `stop_backend.ps1` and open
  the window again: it starts the engine itself.
- The studio's page still loads its monospace font (JetBrains Mono) from Google Fonts, as it does in the
  browser. That is how the studio already behaved; the window does not change it.

## Checks

```
powershell -File tools\ops\build_desktop.ps1 -Test      # the exe's unit tests (engine probing, launcher output, close rules)
python tools\ops\probe_studio_mount.py                  # the gateway with the studio off, on, and with nothing built
python tools\ops\probe_desktop_guard.py                 # the CI stage that keeps this folder isolated
node tools\ops\probe_desktop_window.mjs --port 9333 --expect http://127.0.0.1:31100/   # a running window (see the script header)
```

`tools\ops\run_ci.bat` runs the isolation stage on every build (stage 5): the studio sources and
`frontend/package.json` do not mention the wrapper, the gateway only serves the studio when asked and
registers it last, the window never passes `-Restart`, no installer bundle, no remote capability, and the
build pins its output under `Temp`.

`probe_desktop_window.mjs` drives a running window over the browser debugging port
(`WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=9333` when starting the exe).

## Not covered

The window was run against: an engine that was already up, an engine the window started (and stopped on
close), an engine another process was still starting, a single-instance relaunch, each failure screen,
and a close during a running job with both answers. Dragging a photo from Explorer onto the stage in the
window was not exercised end to end: the native drag handler is switched off so the page's own drop
handling receives the file, which was confirmed in the source, but no real drag was performed. The
launcher's failure text was unit-tested, not re-photographed after the last wording change.

## Remove it

Delete `src-tauri\` and `desktop\`. Nothing else depends on them (the CI stage passes when `src-tauri\` is
absent). `backend\app\main.py` keeps its opt-in studio mount, which does nothing unless asked.
