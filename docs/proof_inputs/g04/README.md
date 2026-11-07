# G4 source pictures (a proof input, kept on a tracked path)

The G4 judge (`tools/ops/proof_gates/g04_conditioned.py`) compares the first frame of each image-conditioned clip with the
picture the job was given. It reads the picture from the path in the leg manifest (`Temp/gpu_manifests/proof_w4.json` names
`S:\Zethus\Temp\proof_w2\first_frame.png` and `last_frame.png`) and refuses when the file on disk is not the one whose sha256
the receipt printed. All 14 similarity legs of W2 to W4 were conditioned on these two files.

On 2026-11-04 both files were found missing (`Temp/proof_w2/` and `Temp/proof_w1/` were gone; no log names who removed them;
they were intact on 2026-11-03). They were rebuilt bit for bit the same day (Argon, 20:0x) and are kept here so that a sweep
of `Temp/` cannot take them again. If `Temp/proof_w2/` is ever gone again, copy these two files back to it; the judge accepts
them because the bytes are the ones the receipts printed.

| File | Bytes | sha256 | Printed in the receipts as |
|---|---|---|---|
| `first_frame.png` | 267,365 | `a0793d61a78075f68ed8eabf11dbfb78cfb5cde6b04c6b562444706ea580b986` | `<first_frame.png: 267365 bytes, sha256 a0793d61a780>` (31 receipts) |
| `last_frame.png` | 297,548 | `e3000ea7319004f91eb2038d7d3cd50b884f8a6afa28a3db762c7380ef6e9f5d` | `<last_frame.png: 297548 bytes, sha256 e3000ea73190>` (10 receipts) |

## How they were rebuilt (every input survives)

1. Frame 0 of `outputs/videos/20261103-074419_91992a2eb2e_audio.mp4` (W1's smoke clip, 1,078,779 bytes) with
   `ffmpeg -i <clip> -frames:v 1 w1_first.png`: 268,266 bytes, sha256 `506e5c21565e`, the file W1 used (three W1 receipts print it).
   Five different ffmpeg command lines gave the same bytes.
2. `first_frame.png` is that picture through Pillow 11.3.0 (Python 3.12.0): `Image.open(w1_first.png).convert("RGB").save(...)`.
3. `last_frame.png` is `ImageEnhance.Brightness(ImageEnhance.Color(ImageOps.mirror(first)).enhance(1.25)).enhance(0.9)` saved
   the same way, the recipe of `Temp/zc1/make_proof_w2.py`.

Both results match the printed size and sha256 prefix of the receipts exactly. The rebuild script is `Temp/argon_recover_g04.py`
(not tracked).

## What the judge reads on them (proof pack dry run, 2026-11-04, `Temp/argon_pack_g4_restored.txt`)

11 of the 14 similarity legs clear all three bars (SSIM 0.95, cosine 0.995, PSNR 30 dB). Three legs do not:
`ltx25_uncensored` first frame (0.9020, 0.9711, 17.73 dB), `h3_eros` first frame (0.9913, 0.9974, 27.84 dB: only PSNR is short)
and `h3_eros` first and last frame (0.0996, 0.7006, 8.24 dB). Those are the model's output, not a measuring fault: the same
pictures give 0.9969 to 0.9996 on the other families.
