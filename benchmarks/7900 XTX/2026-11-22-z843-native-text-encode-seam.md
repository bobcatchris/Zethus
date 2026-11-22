# 7900 XTX (M4) — native text-encode seam timing (Z-843)

Commit `fix/nw1-silent-death-and-load-wedge` (post `525f41a22`), 2026-11-22, lease-held runs,
`dit2d_gpu_test` on `Temp/build/windows-msvc-hip-release`, HIP plugin, Profile 4.

| GPU/SKU | Quant | Family | Steps | Lora(s) | Attention | Resolution | Seconds | Elapsed Time |
|---|---|---|---|---|---|---|---|---|
| 7900 XTX | bf16 (8B text encode alone) | qwen21_turbo | - | none | sdpa | 32-token prompt | 2.6 | 2026-11-22 20:52 |
| 7900 XTT | quanto_bf16_int8 (4B text encode alone) | krea2_raw | - | none | sdpa | 49-token prompt | 0.8 | 2026-11-22 20:56 |
| 7900 XTX | int8_convrot (encode + 2 steps) | qwen21_turbo | 2 | none | sdpa | 64x64 | 69.3 | 2026-11-22 21:07 |
| 7900 XTX | quanto_bf16_int8 (encode + 2 steps) | krea2_raw | 2 | none | sdpa | 64x64 | 222.8 | 2026-11-22 21:11 |
| 7900 XTX | quanto_bf16_int8 (gateway job, end to end) | krea2_raw | 4 | none | auto | 1280x704 | ~450 | 2026-11-22 15:52 |

Typo guard: row 2 SKU is 7900 XTX. The "encode alone" rows time `h3::encode_text_from_ids`
(the seam Z-843 ported to the device); before the fix the host-scalar runner took **169 s for
three tokens** (receipt below) and scales with the prompt, so a gateway conditioning never
finished — that was NW-1's "Loading model…" forever.

- The three-token scalar measurement: `Temp/nw1_repro/gpu_test.out.log` (first run of
  `qwen21_encodes_a_real_prompt_on_the_device`, 169.21 s, commit `37b07a750`'s scalar path).
- The gateway end-to-end receipt: job `zethus_job_578379c7b51`, PNG 1280x704 on disk, dedicated
  peak 14,464 MB, first core reading shared 23.1 MB (inside the 256 MiB floor), Profile 4
  (model layer).
- `dit2d_gpu` suite: 9/9 PASS in 724.6 s (the six staged families unchanged, both real-prompt
  encodes new).
