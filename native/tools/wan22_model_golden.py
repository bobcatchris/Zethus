import argparse
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch
import torch.nn.functional as functional

ROOT = Path(__file__).resolve().parents[2]
DIM, HEADS, HD, FFN, TEXT_DIM, TEXT_TOKENS, FREQ = 256, 2, 128, 512, 8, 5, 8


def gen(n, offset):
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 37 + offset * 101) % 200) - 100).float() / 1000.0


def linear(x, output, woff, boff):
    return functional.linear(x, gen(output * x.shape[-1], woff).reshape(output, x.shape[-1]), gen(output, boff))


def norm(x, affine=False):
    return functional.layer_norm(x, [DIM], 1 + gen(DIM, 11) if affine else None, gen(DIM, 12) if affine else None, 1e-6)


def rms(x, offset):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * (1 + gen(DIM, offset))


def rope(x, grid):
    axes = torch.meshgrid(*(torch.arange(size, dtype=torch.float64) for size in grid), indexing='ij')
    angles = torch.cat([axis.flatten()[:, None] * 10000.0 ** (-2 * torch.arange(width // 2, dtype=torch.float64) / width)
                        for axis, width in zip(axes, [44, 42, 42])], dim=1)
    pairs = x.reshape(-1, HEADS, HD // 2, 2)
    real, imaginary = pairs[..., 0].clone(), pairs[..., 1].clone()
    cosine, sine = angles.cos().float()[:, None], angles.sin().float()[:, None]
    pairs[..., 0] = real * cosine - imaginary * sine
    pairs[..., 1] = real * sine + imaginary * cosine
    return pairs.reshape(-1, HEADS, HD)


def attention(q, k, v):
    scores = torch.einsum('ihd,jhd->hij', q, k) / HD ** 0.5
    probabilities = scores.softmax(-1)
    return torch.einsum('hij,jhd->ihd', probabilities, v).reshape(-1, DIM)


def block(x, embedding, context, grid):
    e0, e1, e2, e3, e4, e5 = (embedding + gen(6 * DIM, 27).reshape(6, DIM))
    y = norm(x) * (1 + e1) + e0
    q = rope(rms(linear(y, DIM, 1, 2), 9).reshape(-1, HEADS, HD), grid)
    k = rope(rms(linear(y, DIM, 3, 4), 10).reshape(-1, HEADS, HD), grid)
    v = linear(y, DIM, 5, 6).reshape(-1, HEADS, HD)
    x = x + e2 * linear(attention(q, k, v), DIM, 7, 8)
    q = rms(linear(norm(x, True), DIM, 13, 14), 21).reshape(-1, HEADS, HD)
    k = rms(linear(context, DIM, 15, 16), 22).reshape(-1, HEADS, HD)
    v = linear(context, DIM, 17, 18).reshape(-1, HEADS, HD)
    x = x + linear(attention(q, k, v), DIM, 19, 20)
    y = norm(x) * (1 + e4) + e3
    return x + e5 * linear(functional.gelu(linear(y, FFN, 23, 24), approximate='tanh'), DIM, 25, 26)


def model(grid, timestep):
    frames, height, width = grid
    input_tensor = gen(36 * frames * height * width, 47).reshape(1, 36, frames, height, width)
    text = gen(3 * TEXT_DIM, 48).reshape(3, TEXT_DIM)
    positions = torch.tensor([timestep], dtype=torch.float32)
    angles = torch.outer(positions, torch.pow(10000, -torch.arange(FREQ // 2).to(positions).div(FREQ // 2)))
    sinusoid = torch.cat([angles.cos(), angles.sin()], dim=1)
    e = linear(functional.silu(linear(sinusoid, DIM, 33, 34)), DIM, 35, 36)
    modulation = linear(functional.silu(e), DIM * 6, 37, 38).reshape(6, DIM)
    padded = functional.pad(text, [0, 0, 0, TEXT_TOKENS - text.shape[0]])
    context = linear(functional.gelu(linear(padded, DIM, 39, 40), approximate='tanh'), DIM, 41, 42)
    patch_weights = gen(DIM * 36 * 4, 31).reshape(DIM, 36, 1, 2, 2)
    hidden = functional.conv3d(input_tensor, patch_weights, gen(DIM, 32), stride=(1, 2, 2)).flatten(2).transpose(1, 2)[0]
    patch_grid = (frames, height // 2, width // 2)
    for _ in range(2):
        hidden = block(hidden, modulation, context, patch_grid)
    head_modulation = gen(DIM * 2, 45).reshape(2, DIM) + e
    patches = linear(norm(hidden) * (1 + head_modulation[1]) + head_modulation[0], 64, 43, 44)
    output = torch.einsum('fhwpqrc->cfphqwr', patches.reshape(*patch_grid, 1, 2, 2, 16)).reshape(16, frames, height, width)
    return sinusoid.flatten(), modulation.flatten(), context.flatten(), output.flatten()


def literal(values):
    values = values.tolist()
    rows = [', '.join(f'{value:.9e}f' for value in values[start:start + 8]) for start in range(0, len(values), 8)]
    return '{\n      ' + ',\n      '.join(rows) + '\n    }'


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'native/tests/models/wan22_model_golden.hpp')
    args = parser.parse_args()
    lines = ['#pragma once', '#include <array>', '#include <cstdint>', '#include <vector>',
             'namespace wan22_model_golden {',
             'struct Case { std::array<std::uint32_t, 3> grid; std::int64_t timestep; std::vector<float> sinusoid, modulation, context, output; };',
             'inline const std::vector<Case> cases = {']
    for grid, timestep in [((1, 4, 4), 0), ((2, 4, 4), 900), ((3, 2, 4), 249)]:
        lines.append('  {{' + ', '.join(map(str, grid)) + '}, ' + str(timestep) + ',')
        values = model(grid, timestep)
        for value in values:
            if not bool(value.isfinite().all()):
                raise RuntimeError('nonfinite model golden')
            lines.append('    ' + literal(value) + ',')
        lines.append('  },')
    lines.extend(['};', '}', ''])
    args.output.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Wrote {args.output} from independent CPU torch {torch.__version__}')


if __name__ == '__main__':
    main()
