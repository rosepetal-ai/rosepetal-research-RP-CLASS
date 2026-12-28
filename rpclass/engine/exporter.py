# RP-CLASS - Copyright (C) 2026 Rosepetal AI
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Rosepetal-Enterprise-License
# See LICENSE for licensing terms and commercial inquiries.
"""Export for serving: model.onnx + config.json in one folder.

ONNX contract:
  input   images  float32 [B, 3, H, W], values 0-1, letterboxed as predict() does (the model normalizes inside).
                  B is dynamic, 1 to MAX_BATCH; the range is written in the model's metadata (TRT_PROFILE_KEY), so a
                  TensorRT engine can be built for it without guessing
  output  logits  float32 [B, C]  class scores before the softmax, shifted so that the highest of each image is 0: the
                  class is the one at 0, a softmax gives the probabilities (the shift does not change them). Scores,
                  not probabilities, and never a row that looks like probabilities (all <= 0): a runtime that guesses
                  whether to apply the softmax (some check whether a row sums to 1) always applies it, and float16
                  rounding cannot make it normalize twice
config.json: model name, task, input shape, maximum batch, the pre-processing the model expects, and the classes.
A TensorRT engine (or any other runtime's) is built from the ONNX on the machine that serves it; float16 engines are
the usual choice for serving, so the export warns when a value inside the model does not fit in float16.

A transformer's attention is exported so that a float16 engine holds its logits (_CentredKeys, _float16_safe_attention):
  - the keys are centred over the tokens: that subtracts the same amount from every logit of a query's row, so the
    softmax and the answer are exactly the same, but the logits shrink. A DINOv3 ViT's first attention reached 2.2e6,
    past float16's 65504, and a float16 TensorRT engine (trtexec --fp16) gave NaN for every image; centred, the same
    engine gives the model's answers (docs/EXPERIMENTS.md, 2026-11-09);
  - the q and k rows of the qkv weights of an attention whose logits still exceed FOLD_TARGET on probe images (noise,
    a letterboxed noise patch, black, white: _probes) are divided by powers of two, and the logits are multiplied
    back between the matmul and the softmax. Exact (RoPE and the centring are linear, powers of two round nothing),
    and in the weights, where no graph optimiser can move it: a scale on q or k as a node gets folded into the fused
    attention kernel. TensorRT's fused attention keeps the unscaled logits in float16 at 1769 tokens and more: an lt
    at 896 x 928 with logits of 7e5 gave NaN in the rows of three heads, while the same weights at 653 tokens did not
    (docs/EXPERIMENTS.md, 2026-12-28).
"""
import contextlib
import copy
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OPSET = 17
MAX_BATCH = 16
TRT_PROFILE_KEY = 'rosepetal.trt_profiles'
PREPROCESS = {'resize': 'letterbox', 'pad_value': 114, 'antialias': True, 'scale': 255, 'mean': None, 'std': None}
FP16_MAX = 65504.0
# Attention logits (module docstring): what the float16 check allows (a float16 TensorRT engine gave NaN from about
# twice float16's 65504), and what the export brings them under on its probes. Probes underestimate a photo: an lt
# reached 1e5 on noise and 7e5 on a real image, so the target keeps 32x to 65504.
LOGIT_LIMIT = FP16_MAX / 4
FOLD_TARGET = FP16_MAX / 32
ATTENTION_MODULES = ('timm.models.eva', 'timm.models.vision_transformer')    # their attentions call F.scaled_dot_...


class _Exportable(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, images):
        return _shifted(self.net(images))


def _shifted(logits):
    """The logits with the highest of each row at 0: the same softmax and the same class."""
    return logits - logits.amax(1, keepdim=True)


class _CentredKeys:
    """torch.nn.functional as timm's attention modules see it during an export, its scaled_dot_product_attention
    computing on keys centred over the tokens: exact, and the logits shrink (module docstring). Counts its calls, so
    that an export can tell that it was used, and records the largest logit of each call (`peaks`). `restore`, one
    factor per attention in forward order, multiplies the logits of attentions whose q and k weights were divided
    (_fold_attention_scale), between the matmul and the softmax."""

    def __init__(self, restore=()):
        self.calls = 0
        self.restore = list(restore)
        self.peaks = []

    def __getattr__(self, name):
        return getattr(F, name)

    def scaled_dot_product_attention(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                                     **kwargs):
        i, self.calls = self.calls, self.calls + 1
        k = k - k.mean(dim=-2, keepdim=True)
        restore = self.restore[i % len(self.restore)] if self.restore else 1.0
        s = (q.shape[-1] ** -0.5 if scale is None else scale) * restore
        if attn_mask is not None or is_causal or dropout_p or kwargs:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                                                  is_causal=is_causal, scale=s, **kwargs)
        attn = (q @ k.transpose(-2, -1)) * s
        self.peaks.append(float(attn.detach().abs().max()))
        return attn.softmax(dim=-1) @ v


def _fold_attention_scale(attn, peak, limit=FOLD_TARGET):
    """Divide the q and k weights (and biases) of a timm attention by powers of two so that its logits, `peak` on the
    probes, stay under `limit`; returns what its logits must then be multiplied by (1.0 when nothing was folded)."""
    if peak <= limit:
        return 1.0
    n = math.ceil(math.log2(peak / limit))
    bq, bk = 2.0 ** ((n + 1) // 2), 2.0 ** (n // 2)
    with torch.no_grad():
        if getattr(attn, 'qkv', None) is not None:                 # one Linear, rows q | k | v
            dim = attn.qkv.out_features // 3
            rows = ((slice(0, dim), bq), (slice(dim, 2 * dim), bk))
            for sl, b in rows:
                attn.qkv.weight[sl] /= b
                if attn.qkv.bias is not None:
                    attn.qkv.bias[sl] /= b
            for name, b in (('q_bias', bq), ('k_bias', bk)):       # EvaAttention keeps its biases apart
                if getattr(attn, name, None) is not None:
                    getattr(attn, name).div_(b)
        elif getattr(attn, 'q_proj', None) is not None:
            for proj, b in ((attn.q_proj, bq), (attn.k_proj, bk)):
                proj.weight.div_(b)
                if proj.bias is not None:
                    proj.bias.div_(b)
        else:
            raise RuntimeError(f'{type(attn).__name__} has neither qkv nor q_proj/k_proj: cannot fold its attention '
                               f'scale for float16 (rpclass.engine.exporter._fold_attention_scale)')
    return bq * bk


_NOT_CENTRED = ('the attention of this model was exported without its keys centred (this timm version no longer calls '
                'F.scaled_dot_product_attention in it): a float16 engine may give NaN. Fix '
                'rpclass.engine.exporter._float16_safe_attention before serving the model')


def _probes(x):
    """Inputs that bring out an attention's largest logits: the trace input (noise), that noise letterboxed into the
    pad value as a served image is, black and white. Batch 1 each."""
    x = x[:1]
    boxed = torch.full_like(x, 114 / 255)
    h, w = x.shape[-2:]
    boxed[..., h // 4:h - h // 4, w // 4:w - w // 4] = x[..., h // 4:h - h // 4, w // 4:w - w // 4]
    return [x, boxed, torch.zeros_like(x), torch.ones_like(x)]


@contextlib.contextmanager
def _float16_safe_attention(net, probe):
    """While exporting: every timm attention of `net` through _CentredKeys (yielded; None when there is none). One
    pass on `probe` first measures each attention's logits; those above FOLD_TARGET get their q and k weights divided
    (_fold_attention_scale) and the factor restored in the graph. `net` is modified: export a copy."""
    attention = [m for m in net.modules() if hasattr(m, 'fused_attn') and type(m).__module__ in ATTENTION_MODULES]
    if not attention:
        yield None
        return
    centred = _CentredKeys()
    modules = [sys.modules[name] for name in ATTENTION_MODULES if hasattr(sys.modules.get(name), 'F')]
    functional, fused = [mod.F for mod in modules], [m.fused_attn for m in attention]
    try:
        for mod in modules:
            mod.F = centred
        for m in attention:
            m.fused_attn = True
        peaks = [0.0] * len(attention)
        with torch.no_grad():
            for x in _probes(probe):
                centred.calls, centred.peaks = 0, []
                net(x)
                if not centred.peaks:
                    raise RuntimeError(_NOT_CENTRED)
                if len(centred.peaks) != len(attention):
                    raise RuntimeError(f'{len(attention)} attentions but {len(centred.peaks)} attention calls on a '
                                       f'probe: cannot tell which to fold for float16 '
                                       f'(rpclass.engine.exporter._float16_safe_attention)')
                peaks = [max(a, b) for a, b in zip(peaks, centred.peaks)]
        centred.restore = [_fold_attention_scale(m, peak) for m, peak in zip(attention, peaks)]
        centred.calls, centred.peaks = 0, []
        yield centred
    finally:
        for mod, f in zip(modules, functional):
            mod.F = f
        for m, f in zip(attention, fused):
            m.fused_attn = f


def serving_config(size, names, imgsz, max_batch=MAX_BATCH):
    return {
        'common': {'model_name': 'rpclass', 'task': 'classification',
                   'image_shape': {'height': int(imgsz[0]), 'width': int(imgsz[1]), 'channels': 3},
                   'max_batch': int(max_batch), 'preprocess': dict(PREPROCESS)},
        'task_specific': {'classes': {str(i): n for i, n in sorted(names.items())}, 'confidence': 0.0},
        'model_specific': {'size': size},
    }


def trt_profile(imgsz, max_batch=MAX_BATCH, stride=32):
    """The range of the input for TensorRT: any batch from 1 to max_batch, the trained size only (every image is
    letterboxed to it); granularity: what every dimension must stay a multiple of if a runtime narrows the range."""
    h, w = int(imgsz[0]), int(imgsz[1])
    return [{'name': 'images', 'min': [1, 3, h, w], 'opt': [1, 3, h, w], 'max': [int(max_batch), 3, h, w],
             'granularity': [1, 1, stride, stride]}]


def export_onnx(net, size, names, imgsz, output_dir, check=False):
    """size: the model size, written to config.json. check (off by default, as in RP-OD): compare ONNX Runtime with
    PyTorch on random images, and look for values that float16 cannot hold; both only warn: a failed check never
    removes the export. The float16 check holds every internal tensor of one image at once: 1.4 GB for the ViT at
    448 x 448, 46 GB at 1024 x 2048 (its attention maps grow with the square of the tokens), more than a training
    machine had left (docs/EXPERIMENTS.md, 2026-11-16)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / 'model.onnx'
    reference = copy.deepcopy(net).cpu().eval()
    fused = copy.deepcopy(reference).fuse()
    x = torch.rand(2, 3, int(imgsz[0]), int(imgsz[1]))
    with warnings.catch_warnings(), _float16_safe_attention(fused, x) as centred:
        warnings.simplefilter('ignore')   # tracer notices about constant shapes: expected for a fixed-size export
        torch.onnx.export(_Exportable(fused), (x,), str(onnx_path), input_names=['images'], output_names=['logits'],
                          dynamic_axes={'images': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=OPSET,
                          dynamo=False)
    if centred is not None and not centred.calls:
        raise RuntimeError(_NOT_CENTRED)
    _embed_profile(onnx_path, trt_profile(imgsz))
    (output_dir / 'config.json').write_text(json.dumps(serving_config(size, names, imgsz), indent=2))
    if check:
        for name, run in (('parity', lambda: _check(onnx_path, reference, torch.rand(3, 3, *map(int, imgsz)))),
                          ('float16', lambda: _fp16_warning(onnx_path, torch.rand(1, 3, *map(int, imgsz))))):
            try:
                run()
            except Exception as e:  # noqa: BLE001 - any failure of a check, ONNX Runtime's own errors included
                print(f'warning: export {name} check: {e}; the export is kept', flush=True)
    return output_dir


def _embed_profile(onnx_path, profiles):
    """Write the TensorRT range into the ONNX metadata (replacing any previous one); skipped without onnx."""
    try:
        import onnx
    except ImportError:
        return
    model = onnx.load(str(onnx_path))
    kept = [p for p in model.metadata_props if p.key != TRT_PROFILE_KEY]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    entry = model.metadata_props.add()
    entry.key, entry.value = TRT_PROFILE_KEY, json.dumps(profiles)
    onnx.save(model, str(onnx_path))


# float32 rounding, accumulated in another order by ONNX Runtime, moves the logits by about 1e-6 of their scale; a real
# fault (a wrong weight, a lost normalization) by far more. The scale, not the probabilities: an untrained network
# gives near uniform probabilities that hide anything, and not the predicted class either, which a near tie can swap
# under rounding alone (what made RP-OD's first check reject correct exports).
PARITY_TOL = 1e-3


def _check(onnx_path, reference, x):
    """ONNX Runtime must reproduce PyTorch: the logits within PARITY_TOL of their largest value."""
    try:
        import onnxruntime as ort
    except ImportError:
        return
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    (logits,) = sess.run(None, {'images': x.numpy()})
    with torch.no_grad():
        ref = _shifted(reference(x).float()).numpy()
    worst = float(np.abs(logits - ref).max() / max(float(np.abs(ref).max()), 1e-6))
    if worst > PARITY_TOL:
        raise RuntimeError(f'exported ONNX differs from PyTorch (logits up to {worst:.2g} of their scale apart)')


def fp16_overflows(onnx_path, x):
    """The values inside the model that a float16 engine cannot hold, for one input: above 65504, or above LOGIT_LIMIT
    for the input of a softmax (attention logits; module docstring). [(tensor, largest |value|)], the largest first.
    One ONNX Runtime run in float32 with every intermediate float tensor as an output."""
    import onnx
    import onnxruntime as ort
    model = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_path)))
    floats = [v.name for v in model.graph.value_info if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT]
    known = {o.name for o in model.graph.output}
    # Attention logits as a float16 engine holds them: the softmax input or, behind the Mul that scales a matmul's
    # output (the attention scale, with a folded factor: _fold_attention_scale), that matmul's output. The fused
    # kernel applies the Mul in float32, so the scaled tensor itself is not held in float16 and is skipped.
    producer = {o: n for n in model.graph.node for o in n.output}
    logits, scaled = set(), set()
    for n in model.graph.node:
        if n.op_type == 'Softmax':
            t = n.input[0]
            while (p := producer.get(t)) is not None and p.op_type == 'Mul':
                matmul = [i for i in p.input if producer.get(i) is not None and producer[i].op_type == 'MatMul']
                if not matmul:
                    break
                scaled.add(t)
                t = matmul[0]
            logits.add(t)
    model.graph.output.extend(v for v in model.graph.value_info if v.name in floats and v.name not in known)
    sess = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    names = [o.name for o in sess.get_outputs()]
    big = []
    for name, value in zip(names, sess.run(None, {'images': x.numpy()})):
        # float16 holds inf: a -inf pad before a max-pool (HGNetv2's stem) is not an overflow
        finite = value[np.isfinite(value)]
        top = float(np.abs(finite).max()) if finite.size else 0.0
        if name not in scaled and top > (LOGIT_LIMIT if name in logits else FP16_MAX):
            big.append((name, top))
    return sorted(big, key=lambda t: -t[1])


def _fp16_warning(onnx_path, x):
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return
    big = fp16_overflows(onnx_path, x)
    if big:
        worst = ', '.join(f'{n} {v:.3g}' for n, v in big[:3])
        print(f'warning: {len(big)} values inside the model exceed what float16 holds ({worst}; attention logits '
              f'count from {LOGIT_LIMIT:.0f}, a float16 engine gave NaN past twice that): a float16 runtime that does '
              f'not keep them in float32 gives inf or NaN; check the float16 engine\'s answer before serving it '
              f'(benchmarks/tensorrt.py)', flush=True)
