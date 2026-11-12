import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIM, HEADS, HD, FFN, EPS = 256, 2, 128, 512, 1e-6


def gen(n, offset):
    i = np.arange(n, dtype=np.int64)
    return (((i * 37 + offset * 101) % 200) - 100).astype(np.float64) / 1000.0


def linear(x, output, weight_offset, bias_offset):
    weight = gen(output * x.shape[-1], weight_offset).reshape(output, x.shape[-1])
    return x @ weight.T + gen(output, bias_offset)


def rms(x, offset):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * (1 + gen(DIM, offset))


def layer_norm(x, affine=False):
    centered = x - np.mean(x, axis=-1, keepdims=True)
    result = centered / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + EPS)
    return result * (1 + gen(DIM, 11)) + gen(DIM, 12) if affine else result


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def rotary(x, grid):
    coordinates = np.indices(grid).reshape(3, -1).T
    angles = np.concatenate([coordinates[:, axis:axis + 1] * 10000.0 **
                             (-2 * np.arange(width // 2, dtype=np.float64) / width)
                             for axis, width in enumerate((44, 42, 42))], axis=-1)
    pairs = x.reshape(-1, HEADS, HD // 2, 2)
    real, imaginary = pairs[..., 0].copy(), pairs[..., 1].copy()
    cosine, sine = np.cos(angles)[:, None], np.sin(angles)[:, None]
    pairs[..., 0] = real * cosine - imaginary * sine
    pairs[..., 1] = real * sine + imaginary * cosine
    return pairs.reshape(-1, HEADS, HD)


def attention(q, k, v):
    scores = np.einsum('ihd,jhd->hij', q, k) / np.sqrt(HD)
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return np.einsum('hij,jhd->ihd', probabilities, v).reshape(-1, DIM)


def block(grid):
    tokens = int(np.prod(grid))
    x = gen(tokens * DIM, 29).reshape(tokens, DIM)
    context = gen(3 * DIM, 30).reshape(3, DIM)
    e0, e1, e2, e3, e4, e5 = (gen(6 * DIM, 27) + gen(6 * DIM, 28)).reshape(6, DIM)
    normalized = layer_norm(x) * (1 + e1) + e0
    q = rotary(rms(linear(normalized, DIM, 1, 2), 9).reshape(tokens, HEADS, HD), grid)
    k = rotary(rms(linear(normalized, DIM, 3, 4), 10).reshape(tokens, HEADS, HD), grid)
    v = linear(normalized, DIM, 5, 6).reshape(tokens, HEADS, HD)
    x += e2 * linear(attention(q, k, v), DIM, 7, 8)
    q = rms(linear(layer_norm(x, True), DIM, 13, 14), 21).reshape(tokens, HEADS, HD)
    k = rms(linear(context, DIM, 15, 16), 22).reshape(3, HEADS, HD)
    v = linear(context, DIM, 17, 18).reshape(3, HEADS, HD)
    x += linear(attention(q, k, v), DIM, 19, 20)
    normalized = layer_norm(x) * (1 + e4) + e3
    x += e5 * linear(gelu(linear(normalized, FFN, 23, 24)), DIM, 25, 26)
    return x.flatten()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'native/tests/models/wan22_block_golden.hpp')
    args = parser.parse_args()
    lines = ['#pragma once', '#include <array>', '#include <cstdint>', '#include <vector>',
             'namespace wan22_block_golden {',
             'struct Case { std::array<std::uint32_t, 3> grid; std::vector<float> output; };',
             'inline const std::vector<Case> cases = {']
    for grid in [(1, 2, 2), (2, 2, 2), (3, 1, 2)]:
        lines.append('  {{' + ', '.join(map(str, grid)) + '}, {')
        output = block(grid)
        for start in range(0, output.size, 8):
            lines.append('    ' + ', '.join(f'{value:.9e}f' for value in output[start:start + 8]) + ',')
        lines.append('  }},')
    lines.extend(['};', '}', ''])
    args.output.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Wrote {args.output} from independent float64 NumPy {np.__version__}')


if __name__ == '__main__':
    main()
