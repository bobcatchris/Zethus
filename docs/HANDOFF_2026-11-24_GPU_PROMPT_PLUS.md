# HANDOFF — 2026-11-24 — Prompt+ must run on the GPU (unfinished)

## 0. The one thing to know first

Prompt+ still runs on the **CPU** (~3 s/token, ~23 min per full rewrite). The GPU work was started but
**never actually executed**: every attempt to test it was blocked by the launcher's plugin-freshness
guard, so the last measured enhance (1423 s) used the old host-scalar core. Do not claim the GPU path
works. Do not tell the owner it works.

## 1. What is landed (local `main` only; nothing pushed)

- `9d9834e94` — the whole all-native chain (Z-843/844/845): Prompt+ native + `prompt.enhancer`
  e2e_verified, pictures.h3 e2e_verified for image_refs, judged receipts, desktop launcher wired to
  `S:\Zethus`. Card Z-845 is in Ready to Land.
- `54ad77129` — ABI 1.24 `ZETHUS_OP_Q4_K_GEMV` (kind 38): packed Q4_K blocks stay in device memory,
  a fused device dot dequantizes on the fly. Files: `native/abi/include/zethus/abi/backend.h`,
  `native/abi/check/abi_c_check.c`, `native/backends/common/include/zethus/backend/ops.hpp`,
  `native/backends/common/src/ops.cpp`, `native/backends/common/src/host_ops.cpp`,
  `backend/app/kernels/src/zethus_ops_kernels.hip`, `backend/app/kernels/src/zethus_ops_hip.cpp`,
  `backend/app/kernels/src/zethus_ops_cuda.cpp`, `native/core/src/qwen9b_text.cpp`,
  `native/core/src/ipc_engine.cpp`.
  `qwen9b_text.cpp` uploads each Q4_K weight once, calls the op per token, keeps the host cache only
  for the Q6_K output head and legacy backends; `ipc_engine.cpp` finally gives the enhance job a real
  backend context.
- `8f0c0f29e`, `035de95b2` — diagnostics: on load the core writes
  `[qwen9b] Q4_K_GEMV device path ON` or the exact refusal to stderr **and**
  `Temp/q9b_device_probe.txt`.

## 2. Why no measurement exists

The desktop launcher refuses to start when the HIP plugin file is older than the core file. I rebuilt
only the core after the last ABI change, so the launcher printed:

```
stale plugin zethus_backend_hip.dll: built 08:54:42Z, 10 minutes before the core (09:04:57Z)
nothing is left running: the core and the gateway this script started are being stopped
```

`Temp/q9b_device_probe.txt` does not exist. Port 31100 is free. That is the whole reason the owner
still sees the 23-minute CPU behaviour.

## 3. Exact next steps (copy/paste; do not skip a step)

```powershell
cd S:\Zethus
powershell -File native/tools/build.ps1 -Preset windows-msvc-release
powershell -File native/tools/build.ps1 -Preset windows-msvc-hip-release
Copy-Item Temp\build\windows-msvc-release\bin\zethus-core.exe        Temp\cores\hip-main\ -Force
Copy-Item Temp\build\windows-msvc-release\bin\zethus_backend_mock.dll Temp\cores\hip-main\ -Force
Copy-Item Temp\build\windows-msvc-hip-release\bin\zethus_backend_hip.dll Temp\cores\hip-main\ -Force
```

Then, for a short test, start the desktop launcher with the token budget cut (the env is inherited by
the core):

```powershell
$env:ZETHUS_QWEN9B_MAX_TOKENS = "8"
Start-Process powershell -ArgumentList "-NoProfile","-ExecutionPolicy","Bypass",`
  "-File","C:\Users\Christian\Desktop\Start-Zethus.ps1","-NoBrowser"
```

Fire one enhance (`POST /api/v1/prompt/enhance`, `prompt: "a fox in the snow"`, `mode: "text"`,
`model_id: "qwen-image-2.1-turbo-int8-convrot"`) and read:

1. `Temp/q9b_device_probe.txt` — must say `Q4_K_GEMV device path ON`. If it names a refusal, the
   cause is in the op registration (`zethus_ops_hip.cpp` kernel name / `supports`) or the ABI minor
   check in the freshly copied plugin.
2. The job's seconds. ON should be orders of magnitude faster than 1423 s. Actually ~3 s/token
   means the op is still not being called from `q9b_matmul`.

## 4. Known remaining work after the probe is ON

- The GGUF's `output.weight` is Q6_K, not Q4_K, so the 248k-vocab lm head still uses the host bf16
  cache (~1 s/token). Add a device path for it (reuse `DEQUANT_Q6_K` + the existing GEMM op, or a
  fused Q6_K GEMV) before quoting any tokens/s.
- Upload of ~5 GB of packed blocks is one-time but slow; measure it separately and report it as load
  time, not per-token time.
- Re-run `tools/ops/ci_check.py` and `tools/ops/native_suite.py` after the ABI bump — they have NOT
  been re-run since `54ad77129`. `qualification_test` has pre-existing receipt-path failures from
  other lanes' receipts missing in this worktree.
- Add a native test that checks the Q4_K GEMV device result against the host op (abi 1.24) before
  raising any claim or moving the card to Done.

## 5. Owner state

Angry and waiting for a working GPU enhancer; do not spend time on launcher auto-restart tricks —
the owner can launch the server personally. Keep changes local until he asks to push. Z-845 stays in
Ready to Land; the owner moves cards to Done.
