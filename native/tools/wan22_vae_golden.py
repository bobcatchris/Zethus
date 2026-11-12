"""Z-832 CPU goldens from the ACTUAL vendored Wan2.1 VAE classes.

Only import/offload/progress/kernel-policy dependencies are stubbed. Attention's
policy wrapper is replaced by torch.nn.functional.scaled_dot_product_attention;
Encoder3d, Decoder3d, WanVAE_, Resample, RMS_norm and cache code are vendored.
No checkpoint, accelerator, Triton, LTX model or approximate tiling is used.
"""
import argparse
import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ.update(TEMP='S:/Zethus/Temp', TMP='S:/Zethus/Temp',
                  TMPDIR='S:/Zethus/Temp', CUDA_VISIBLE_DEVICES='')
sys.dont_write_bytecode = True

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def vendored():
    stub('mmgp', offload=types.SimpleNamespace())
    stub('shared')
    stub('shared.utils')
    stub('shared.utils.utils', guide_to_dtype=lambda *args: torch.float32)
    stub('shared.utils.phase_progress', vae_encoding_progress=lambda *args: None,
         PhaseProgress=object, check_abort=lambda: None,
         set_phase_status=lambda *args: None)
    stub('shared.kernels', kernel_policy=types.SimpleNamespace(allow_approximate=lambda: False),
         vae_ops=types.SimpleNamespace(attention=F.scaled_dot_product_attention))
    stub('shared.kernels.vae_bypass', vae_conv_bypass=lambda *args: None)
    stub('shared.cuda_memory', mmgp_vram_allocator=lambda: False)
    source = ROOT / 'backend/engine/models/wan/modules/vae.py'
    spec = importlib.util.spec_from_file_location('_wan21_native_vae_reference', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._kernels is None  # strict CPU slow/reference path
    return module


def gen(n, offset):
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 37 + offset * 101) % 200) - 100).float() / 1000.0


class Fill:
    def __init__(self, seed=1):
        self.seed = seed

    def values(self, n):
        result = gen(n, self.seed)
        self.seed += 1
        return result

    def norm(self, module):
        module.gamma.copy_((1 + self.values(module.gamma.numel())).reshape_as(module.gamma))

    def conv(self, module):
        module.weight.copy_(self.values(module.weight.numel()).reshape_as(module.weight))
        module.bias.copy_(self.values(module.bias.numel()).reshape_as(module.bias))

    def residual(self, module):
        self.norm(module.residual[0])
        self.conv(module.residual[2])
        self.norm(module.residual[3])
        self.conv(module.residual[6])
        if not isinstance(module.shortcut, torch.nn.Identity):
            self.conv(module.shortcut)

    def attention(self, module):
        self.norm(module.norm)
        self.conv(module.to_qkv)
        self.conv(module.proj)  # deliberately NONZERO learned projection

    def resample(self, module):
        self.conv(module.resample[1])
        if hasattr(module, 'time_conv'):
            self.conv(module.time_conv)

    def middle(self, module):
        self.residual(module[0])
        self.attention(module[1])
        self.residual(module[2])

    def stages(self, module, vae):
        for layer in module:
            if isinstance(layer, vae.ResidualBlock):
                self.residual(layer)
            elif isinstance(layer, vae.Resample):
                self.resample(layer)
            else:
                raise AssertionError(type(layer))

    def model(self, model, vae):
        self.conv(model.encoder.conv1)
        self.stages(model.encoder.downsamples, vae)
        self.middle(model.encoder.middle)
        self.norm(model.encoder.head[0])
        self.conv(model.encoder.head[2])
        self.conv(model.conv1)
        self.conv(model.conv2)
        self.conv(model.decoder.conv1)
        self.middle(model.decoder.middle)
        self.stages(model.decoder.upsamples, vae)
        self.norm(model.decoder.head[0])
        self.conv(model.decoder.head[2])


def tensor(shape, offset):
    return gen(torch.tensor(shape).prod().item(), offset).reshape(1, *shape)


def array(name, value):
    values = value.detach().contiguous().flatten().tolist()
    rows = [', '.join(f'{v:.9e}f' for v in values[i:i + 3])
            for i in range(0, len(values), 3)]
    return (f'inline constexpr std::array<float, {len(values)}> {name}{{\n  '
            + ',\n  '.join(rows) + '\n};\n')


@torch.no_grad()
def generate():
    torch.set_num_threads(1)
    vae = vendored()
    model = vae.WanVAE_(dim=4, z_dim=2, dim_mult=[1, 2, 4, 4],
                        num_res_blocks=2, attn_scales=[],
                        temperal_downsample=[False, True, True], dropout=0).cpu().float().eval()
    fill = Fill()
    fill.model(model, vae)
    assert len([m for m in model.encoder.downsamples if isinstance(m, vae.ResidualBlock)]) == 8
    assert len([m for m in model.decoder.upsamples if isinstance(m, vae.ResidualBlock)]) == 12
    scale = [torch.tensor([-0.3, 0.4]), torch.tensor([0.8, 1.25])]
    outputs = {}
    for frames in (1, 9):
        x = tensor((3, frames, 16, 16), 501)
        output = model.encode(x, scale)
        assert tuple(output.shape) == (1, 2, 1 + (frames - 1) // 4, 2, 2)
        outputs[f'encode{frames}'] = output
    for frames in (1, 3):
        z = tensor((2, frames, 2, 2), 502)
        output = model.decode(z, scale)
        assert tuple(output.shape) == (1, 3, 1 + (frames - 1) * 4, 16, 16)
        outputs[f'decode{frames}'] = output

    conv = vae.CausalConv3d(2, 3, 3, padding=1).eval()
    Fill(700).conv(conv)
    x = tensor((2, 5, 2, 3), 601)
    outputs['causal'] = conv(x)

    attention = vae.AttentionBlock(4).eval()
    Fill(710).attention(attention)
    outputs['attention'] = attention(tensor((4, 2, 2, 3), 602))

    norm = vae.RMS_norm(4, images=False).eval()
    norm.gamma.copy_(torch.tensor([1.0, 0.7, 1.3, -0.5]).reshape_as(norm.gamma))
    tiny = torch.tensor([3e-14, 0, 3, 4e-14, 0, 4, 0, 0, 0, 0, 0, 0]).reshape(1, 4, 1, 1, 3)
    outputs['l2_tiny'] = norm(tiny)

    for mode, seed, offset, height, lengths in (
        ('upsample3d', 720, 603, 2, (1, 1, 1)),
        ('downsample3d', 730, 613, 4, (1, 4, 4)),
    ):
        module = vae.Resample(4, mode).eval()
        Fill(seed).resample(module)
        cache = [None]
        for i, length in enumerate(lengths):
            result = module(tensor((4, length, height, height), offset + i), cache, [0])
            outputs[f'{mode}{i}'] = result

    for name, value in outputs.items():
        assert torch.isfinite(value).all(), name
    header = ('// Generated by native/tools/wan22_vae_golden.py.\n'
              '// Oracle: actual vendored Wan2.1 VAE; CPU FP32 torch SDPA;\n'
              '// import-only dependency stubs, no checkpoint or GPU.\n'
              '// Full four-stage model: dim=4, z_dim=2, num_res_blocks=2.\n'
              '#pragma once\n#include <array>\n'
              'namespace wan22_vae_golden {\n'
              f'inline constexpr unsigned final_weight_seed = {fill.seed};\n')
    header += '\n'.join(array(name, value) for name, value in outputs.items())
    return header + '}  // namespace wan22_vae_golden\n', outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'native/tests/models/wan22_vae_golden.hpp')
    parser.add_argument('--check', action='store_true', help='compare without writing')
    args = parser.parse_args()
    text, outputs = generate()
    if args.check:
        assert args.output.read_text(encoding='utf-8') == text, 'golden header drift'
    else:
        args.output.write_text(text, encoding='utf-8', newline='\n')
    print(f'Actual vendored CPU VAE, torch {torch.__version__}: '
          f'{len(outputs)} goldens, {sum(v.numel() for v in outputs.values())} floats; '
          f'{"verified" if args.check else "wrote"} {args.output}')


if __name__ == '__main__':
    main()
