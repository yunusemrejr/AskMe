#!/usr/bin/env python3
"""Train AskMe-PatchNet (48x48 multi-label visual attribute classifier) -> AMP1.

Offline dev-only training script using PyTorch CPU. Exports a folded,
per-channel symmetric int8 `AMP1` binary (exact size: 43,944 bytes) verified
against a pure-NumPy/PyTorch int8-dequantized loader reading back from disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F

ATTR_NAMES = [
    "metallic_foil",
    "shiny_metal",
    "gold_brass",
    "glass_crystal",
    "paper_document",
    "wood_natural",
    "fabric_soft",
    "glossy_plastic",
    "liquid_water",
    "glowing_light",
    "icon_emblem",
    "logo_crest",
    "text_label",
    "chart_diagram",
    "ui_control",
    "warning_sign",
    "kitchen_utensil",
    "food_organic",
    "tech_device",
    "living_subject",
    "crinkled_faceted",
    "circular_round",
    "rectangular_box",
    "triangular_pointed",
    "star_burst",
    "elongated_slim",
    "high_contrast_graphic",
    "photorealistic",
    "dark_moody",
    "bright_vivid",
    "warm_toned",
    "cool_achromatic",
]
ATTR_IDX = {name: i for i, name in enumerate(ATTR_NAMES)}
NUM_ATTRS = len(ATTR_NAMES)
INPUT_SIZE = 48
EXPECTED_AMP_BYTES = 43944

CONV_EXPORT_ORDER = (
    "stem",
    "b1.dw",
    "b1.pw",
    "b2.dw",
    "b2.pw",
    "b3.dw",
    "b3.pw",
    "b4.dw",
    "b4.pw",
    "b5.dw",
    "b5.pw",
)
FC_EXPORT_ORDER = ("fc1", "head")

# COCO-2017 20-class order from tools/detector/model.py
COCO_ATTR_MAP: dict[int, tuple[str, ...]] = {
    0: ("living_subject", "photorealistic"),
    1: ("shiny_metal", "photorealistic"),
    2: ("shiny_metal", "glossy_plastic", "photorealistic"),
    3: ("shiny_metal", "glossy_plastic", "photorealistic"),
    4: ("shiny_metal", "glossy_plastic", "photorealistic"),
    5: ("shiny_metal", "glossy_plastic", "photorealistic"),
    6: ("living_subject", "photorealistic"),
    7: ("living_subject", "photorealistic"),
    8: ("living_subject", "photorealistic"),
    9: ("living_subject", "photorealistic"),
    10: ("living_subject", "photorealistic"),
    11: ("living_subject", "photorealistic"),
    12: ("glass_crystal", "kitchen_utensil", "elongated_slim", "photorealistic"),
    13: ("wood_natural", "photorealistic"),
    14: ("photorealistic",),
    15: ("tech_device", "rectangular_box", "glossy_plastic", "photorealistic"),
    16: ("tech_device", "rectangular_box", "glossy_plastic", "photorealistic"),
    17: ("tech_device", "rectangular_box", "glossy_plastic", "photorealistic"),
    18: ("paper_document", "rectangular_box", "photorealistic"),
    19: ("tech_device", "circular_round", "photorealistic"),
}

# Precomputed normalized coordinate grids for fast vectorized rendering.
_YY, _XX = np.mgrid[0:INPUT_SIZE, 0:INPUT_SIZE].astype(np.float32)
_XN = _XX / (INPUT_SIZE - 1.0)
_YN = _YY / (INPUT_SIZE - 1.0)
_CX = (_XX - (INPUT_SIZE - 1) * 0.5) / (INPUT_SIZE * 0.5)
_CY = (_YY - (INPUT_SIZE - 1) * 0.5) / (INPUT_SIZE * 0.5)
_RAD = np.sqrt(_CX * _CX + _CY * _CY)
_ANG = np.arctan2(_CY, _CX)


class ConvBNAct(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-4, momentum=0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu6(self.bn(self.conv(x)))


class DSBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, residual: bool = False):
        super().__init__()
        self.residual = residual and stride == 1 and cin == cout
        self.dw = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.dw_bn = nn.BatchNorm2d(cin, eps=1e-4, momentum=0.03)
        self.pw = nn.Conv2d(cin, cout, 1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(cout, eps=1e-4, momentum=0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu6(self.dw_bn(self.dw(x)))
        y = self.pw_bn(self.pw(y))
        if self.residual:
            y = y + x
        return F.relu6(y)


class AskMePatchNet(nn.Module):
    def __init__(self, num_attrs: int = NUM_ATTRS):
        super().__init__()
        self.stem = ConvBNAct(3, 24, 3, stride=2)         # 24x24
        self.b1 = DSBlock(24, 32, stride=2)               # 12x12
        self.b2 = DSBlock(32, 48, stride=2)               # 6x6
        self.b3 = DSBlock(48, 48, stride=1, residual=True)  # 6x6
        self.b4 = DSBlock(48, 64, stride=2)               # 3x3
        self.b5 = DSBlock(64, 96, stride=1)               # 3x3
        self.fc1 = nn.Linear(192, 96)
        self.head = nn.Linear(96, num_attrs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        gap = x.mean(dim=(2, 3))
        gmp = x.amax(dim=(2, 3))
        feat = torch.cat([gap, gmp], dim=1)
        feat = F.relu6(self.fc1(feat))
        return self.head(feat)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d | None) -> tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32)
    if bn is None:
        return w, b
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    scale = gamma / torch.sqrt(var + bn.eps)
    w = w * scale[:, None, None, None]
    b = (b - mean) * scale + beta
    return w, b


def quantize_conv(name: str, conv: nn.Conv2d, bn: nn.BatchNorm2d | None) -> dict:
    w, bias = fold_conv_bn(conv, bn)
    oc, _ic_pg, kh, kw = w.shape
    groups = conv.groups
    assert groups == 1 or (groups == oc and groups == conv.in_channels), f"unsupported groups={groups}"
    if groups != 1 and groups == oc:
        w_flat = w.reshape(oc, kh, kw)
        w_runtime = w_flat.permute(1, 2, 0).contiguous()  # [kh, kw, oc]
        maxabs = w_flat.abs().amax(dim=(1, 2))
        scales = torch.where(maxabs > 1e-12, maxabs / 127.0, torch.ones_like(maxabs))
        q = torch.round(w_runtime / scales.reshape(1, 1, oc))
    else:
        w_runtime = w.permute(2, 3, 1, 0).contiguous()  # [kh, kw, ic, oc]
        maxabs = w.abs().amax(dim=(1, 2, 3))
        scales = torch.where(maxabs > 1e-12, maxabs / 127.0, torch.ones_like(maxabs))
        q = torch.round(w_runtime / scales.reshape(1, 1, 1, oc))
    return {
        "name": name,
        "out_c": int(oc),
        "in_c": int(conv.in_channels),
        "k": int(kh),
        "stride": int(conv.stride[0]),
        "group": int(groups),
        "scales": scales.cpu().numpy().astype("<f4"),
        "bias": bias.cpu().numpy().astype("<f4"),
        "q": q.clamp(-127, 127).to(torch.int8).cpu().numpy(),
    }


def quantize_fc(name: str, fc: nn.Linear) -> dict:
    w = fc.weight.detach().float()  # [out_dim, in_dim]
    b = fc.bias.detach().float()
    out_dim, in_dim = w.shape
    maxabs = w.abs().amax(dim=1)
    scales = torch.where(maxabs > 1e-12, maxabs / 127.0, torch.ones_like(maxabs))
    q = torch.round(w / scales.reshape(out_dim, 1))
    return {
        "name": name,
        "out_dim": int(out_dim),
        "in_dim": int(in_dim),
        "scales": scales.cpu().numpy().astype("<f4"),
        "bias": b.cpu().numpy().astype("<f4"),
        "q": q.clamp(-127, 127).to(torch.int8).cpu().numpy(),
    }


def export_amp1(model: AskMePatchNet, out_path: str) -> tuple[str, int]:
    model.eval()
    convs = [
        quantize_conv("stem", model.stem.conv, model.stem.bn),
        quantize_conv("b1.dw", model.b1.dw, model.b1.dw_bn),
        quantize_conv("b1.pw", model.b1.pw, model.b1.pw_bn),
        quantize_conv("b2.dw", model.b2.dw, model.b2.dw_bn),
        quantize_conv("b2.pw", model.b2.pw, model.b2.pw_bn),
        quantize_conv("b3.dw", model.b3.dw, model.b3.dw_bn),
        quantize_conv("b3.pw", model.b3.pw, model.b3.pw_bn),
        quantize_conv("b4.dw", model.b4.dw, model.b4.dw_bn),
        quantize_conv("b4.pw", model.b4.pw, model.b4.pw_bn),
        quantize_conv("b5.dw", model.b5.dw, model.b5.dw_bn),
        quantize_conv("b5.pw", model.b5.pw, model.b5.pw_bn),
    ]
    fcs = [
        quantize_fc("fc1", model.fc1),
        quantize_fc("head", model.head),
    ]
    tmp = out_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(tmp, "wb") as f:
        f.write(b"AMP1")
        f.write(struct.pack("<IIIII", 1, INPUT_SIZE, NUM_ATTRS, len(convs), len(fcs)))
        for attr in ATTR_NAMES:
            ab = attr.encode("utf-8")
            f.write(struct.pack("<B", len(ab)))
            f.write(ab)
        for t in convs:
            nb = t["name"].encode("utf-8")
            f.write(struct.pack("<B", len(nb)))
            f.write(nb)
            f.write(struct.pack("<IIIII", t["out_c"], t["in_c"], t["k"], t["stride"], t["group"]))
            f.write(t["scales"].astype("<f4").tobytes())
            f.write(t["bias"].astype("<f4").tobytes())
            f.write(t["q"].astype(np.int8).tobytes())
        for t in fcs:
            nb = t["name"].encode("utf-8")
            f.write(struct.pack("<B", len(nb)))
            f.write(nb)
            f.write(struct.pack("<II", t["out_dim"], t["in_dim"]))
            f.write(t["scales"].astype("<f4").tobytes())
            f.write(t["bias"].astype("<f4").tobytes())
            f.write(t["q"].astype(np.int8).tobytes())
    size = os.path.getsize(tmp)
    if size != EXPECTED_AMP_BYTES:
        os.unlink(tmp)
        raise RuntimeError(f"AMP1 size mismatch: got {size}, expected {EXPECTED_AMP_BYTES}")
    os.replace(tmp, out_path)
    with open(out_path, "rb") as rf:
        digest = hashlib.sha256(rf.read()).hexdigest()
    return digest, size


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("truncated AMP1")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def s(self) -> str:
        return self.take(self.u8()).decode("utf-8")


class Amp1Model(nn.Module):
    """Exact int8-dequantized AMP1 loader & forward pass mirroring Rust runtime."""

    def __init__(self, path: str):
        super().__init__()
        raw = open(path, "rb").read()
        r = _Reader(raw)
        assert r.take(4) == b"AMP1", "bad magic"
        ver, inp, na, nc, nf = (r.u32() for _ in range(5))
        assert (ver, inp, na, nc, nf) == (1, INPUT_SIZE, NUM_ATTRS, 11, 2), "bad header"
        self.attrs = [r.s() for _ in range(na)]
        assert self.attrs == ATTR_NAMES, "attr list mismatch"
        convs: dict[str, nn.Conv2d] = {}
        for expected_name in CONV_EXPORT_ORDER:
            name = r.s()
            assert name == expected_name, f"conv order mismatch: {name} != {expected_name}"
            oc, ic, k, s, g = (r.u32() for _ in range(5))
            scales = np.frombuffer(r.take(oc * 4), dtype="<f4").copy()
            bias = np.frombuffer(r.take(oc * 4), dtype="<f4").copy()
            if g == 1:
                q = np.frombuffer(r.take(k * k * ic * oc), dtype=np.int8).reshape(k, k, ic, oc).astype(np.float32)
                w = (q * scales[None, None, None, :]).transpose(3, 2, 0, 1).copy()
            elif g == oc and g == ic:
                q = np.frombuffer(r.take(k * k * oc), dtype=np.int8).reshape(k, k, oc).astype(np.float32)
                w = (q * scales[None, None, :]).transpose(2, 0, 1)[:, None, :, :].copy()
            else:
                raise ValueError(f"unsupported group={g} in {name}")
            layer = nn.Conv2d(ic, oc, k, stride=s, padding=k // 2, groups=g, bias=True)
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(w))
                layer.bias.copy_(torch.from_numpy(bias))
            convs[name] = layer
        fcs: dict[str, nn.Linear] = {}
        for expected_name in FC_EXPORT_ORDER:
            name = r.s()
            assert name == expected_name, f"fc order mismatch: {name} != {expected_name}"
            od, idim = r.u32(), r.u32()
            scales = np.frombuffer(r.take(od * 4), dtype="<f4").copy()
            bias = np.frombuffer(r.take(od * 4), dtype="<f4").copy()
            q = np.frombuffer(r.take(od * idim), dtype=np.int8).reshape(od, idim).astype(np.float32)
            w = (q * scales[:, None]).copy()
            fc = nn.Linear(idim, od, bias=True)
            with torch.no_grad():
                fc.weight.copy_(torch.from_numpy(w))
                fc.bias.copy_(torch.from_numpy(bias))
            fcs[name] = fc
        assert r.pos == len(raw), f"trailing bytes: {len(raw) - r.pos}"
        self.convs = nn.ModuleDict({k.replace(".", "__"): v for k, v in convs.items()})
        self.fcs = nn.ModuleDict(fcs)

    def _c(self, name: str) -> nn.Conv2d:
        return self.convs[name.replace(".", "__")]

    def _ds(self, x: torch.Tensor, name: str, residual: bool = False) -> torch.Tensor:
        y = F.relu6(self._c(f"{name}.dw")(x))
        y = self._c(f"{name}.pw")(y)
        if residual:
            y = y + x
        return F.relu6(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu6(self._c("stem")(x))
        x = self._ds(x, "b1", False)
        x = self._ds(x, "b2", False)
        x = self._ds(x, "b3", True)
        x = self._ds(x, "b4", False)
        x = self._ds(x, "b5", False)
        feat = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        feat = F.relu6(self.fcs["fc1"](feat))
        return self.fcs["head"](feat)


def set_attrs(y: np.ndarray, *names: str) -> None:
    for n in names:
        y[ATTR_IDX[n]] = 1.0


def apply_pixel_lighting_attrs(img_u8: np.ndarray, y: np.ndarray) -> None:
    rgb = img_u8.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)
    mean_lum = float(lum.mean())
    mean_sat = float(sat.mean())
    rb = float((r - b).mean())
    y[ATTR_IDX["dark_moody"]] = 1.0 if mean_lum < 0.30 else 0.0
    y[ATTR_IDX["bright_vivid"]] = 1.0 if ((mean_lum > 0.58 and mean_sat > 0.30) or mean_sat > 0.45) else 0.0
    y[ATTR_IDX["warm_toned"]] = 1.0 if rb > 0.10 else 0.0
    y[ATTR_IDX["cool_achromatic"]] = 1.0 if (mean_sat < 0.18 or rb < -0.08) else 0.0


def _rand_bg(rng: np.random.Generator, coco_imgs=None, coco_indices=None, prefer_video: bool = False) -> np.ndarray:
    """Generate a diverse 48x48 background (video solid/blue/dark/white/gradient or real COCO patch)."""
    mode = float(rng.random())
    if coco_imgs is not None and coco_indices is not None and len(coco_indices) > 0 and (not prefer_video and mode < 0.28 or prefer_video and mode < 0.14):
        idx = int(coco_indices[int(rng.integers(0, len(coco_indices)))])
        src = coco_imgs[idx]
        side = int(rng.integers(48, 120))
        y0 = int(rng.integers(0, src.shape[0] - side + 1))
        x0 = int(rng.integers(0, src.shape[1] - side + 1))
        patch = Image.fromarray(src[y0:y0 + side, x0:x0 + side]).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        arr = np.asarray(patch, dtype=np.float32)
        if rng.random() < 0.5:
            arr *= float(rng.uniform(0.55, 1.15))
        return np.clip(arr, 0, 255).astype(np.uint8)
    if mode < 0.56:
        # Solid or subtle gradient video/title backdrop (heavy on blues, darks, teals, whites)
        palette = [
            (18, 72, 168), (28, 108, 210), (14, 42, 96), (40, 145, 220),
            (20, 120, 140), (22, 26, 36), (34, 38, 48), (242, 244, 248),
            (238, 232, 220), (165, 36, 48), (32, 124, 68), (92, 52, 148),
            (215, 168, 48), (64, 72, 82), (250, 250, 250), (8, 12, 20),
        ]
        if rng.random() < 0.72:
            base = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)
            base += rng.uniform(-18, 18, size=3)
        else:
            base = rng.uniform(12, 245, size=3).astype(np.float32)
        c1 = np.clip(base, 0, 255)
        if rng.random() < 0.55:
            delta = rng.uniform(-42, 42, size=3).astype(np.float32)
            c2 = np.clip(c1 + delta, 0, 255)
            ang = float(rng.uniform(0, math.pi * 2))
            t = np.clip((_XN - 0.5) * math.cos(ang) + (_YN - 0.5) * math.sin(ang) + 0.5, 0.0, 1.0)
            arr = c1[None, None, :] * (1.0 - t[..., None]) + c2[None, None, :] * t[..., None]
        else:
            arr = np.broadcast_to(c1[None, None, :], (INPUT_SIZE, INPUT_SIZE, 3)).copy()
        if rng.random() < 0.35:
            vig = 1.0 - float(rng.uniform(0.08, 0.32)) * np.clip(_RAD * 0.75, 0.0, 1.0) ** 2
            arr *= vig[..., None]
        return np.clip(arr, 0, 255).astype(np.uint8)
    # Paper / light neutral backdrop
    tone = rng.uniform(210, 252)
    tint = rng.uniform(-10, 10, size=3)
    arr = np.clip(np.array([tone, tone, tone]) + tint, 185, 255)
    out = np.broadcast_to(arr[None, None, :], (INPUT_SIZE, INPUT_SIZE, 3)).copy()
    if rng.random() < 0.6:
        out += rng.normal(0, rng.uniform(1.5, 5.0), size=(INPUT_SIZE, INPUT_SIZE, 3))
    return np.clip(out, 0, 255).astype(np.uint8)


def _voronoi_foil_texture(rng: np.random.Generator) -> np.ndarray:
    """Fast vectorized crinkled metallic aluminum foil texture (48x48x3)."""
    k = int(rng.integers(14, 42))
    sx = rng.uniform(-0.15, 1.15, size=(1, 1, k)).astype(np.float32)
    sy = rng.uniform(-0.15, 1.15, size=(1, 1, k)).astype(np.float32)
    dx = _XN[..., None] - sx
    dy = _YN[..., None] - sy
    dist2 = dx * dx + dy * dy
    order = np.argpartition(dist2, 1, axis=2)
    i1 = order[..., 0]
    i2 = order[..., 1]
    d1 = np.sqrt(np.take_along_axis(dist2, i1[..., None], axis=2)[..., 0])
    d2 = np.sqrt(np.take_along_axis(dist2, i2[..., None], axis=2)[..., 0])
    crease = np.clip((d2 - d1) * float(rng.uniform(14.0, 32.0)), 0.0, 1.0)

    # Facet reflectance per Voronoi cell (high contrast specular silver facets)
    facet_vals = rng.uniform(0.18, 1.0, size=k).astype(np.float32)
    # Push some facets bright specular & some deep crease shadow
    glint_mask = rng.random(k) < 0.24
    dark_mask = rng.random(k) < 0.22
    facet_vals[glint_mask] = rng.uniform(0.86, 1.05, size=int(glint_mask.sum()))
    facet_vals[dark_mask] = rng.uniform(0.08, 0.30, size=int(dark_mask.sum()))
    base = facet_vals[i1]

    # Secondary fine crinkle layer
    k2 = int(rng.integers(32, 70))
    sx2 = rng.uniform(0.0, 1.0, size=(1, 1, k2)).astype(np.float32)
    sy2 = rng.uniform(0.0, 1.0, size=(1, 1, k2)).astype(np.float32)
    d_fine = (np.abs(_XN[..., None] - sx2) + np.abs(_YN[..., None] - sy2))
    ord2 = np.argpartition(d_fine, 1, axis=2)
    f_idx = ord2[..., 0]
    df1 = np.take_along_axis(d_fine, ord2[..., 0:1], axis=2)[..., 0]
    df2 = np.take_along_axis(d_fine, ord2[..., 1:2], axis=2)[..., 0]
    fine_crease = np.clip((df2 - df1) * 28.0, 0.0, 1.0)
    fine_vals = rng.uniform(-0.22, 0.24, size=k2).astype(np.float32)

    lum = base * (0.45 + 0.55 * crease) + fine_vals[f_idx] * 0.65
    lum *= (0.72 + 0.28 * fine_crease)

    # Diagonal broad specular sheen across foil
    ang = float(rng.uniform(0, math.pi * 2))
    sheen_coord = (_XN - 0.5) * math.cos(ang) + (_YN - 0.5) * math.sin(ang)
    center = float(rng.uniform(-0.35, 0.35))
    sheen = np.exp(-((sheen_coord - center) ** 2) / float(rng.uniform(0.03, 0.14)))
    lum = lum * 0.85 + sheen * float(rng.uniform(0.18, 0.42))

    # Crisp cool silver-gray metallic tint (very low saturation)
    tint = np.array([
        float(rng.uniform(0.95, 1.00)),
        float(rng.uniform(0.97, 1.02)),
        float(rng.uniform(1.00, 1.07)),
    ], dtype=np.float32)
    rgb = np.clip(lum[..., None] * tint[None, None, :] * 255.0, 0, 255).astype(np.uint8)
    # Occasional micro white specular sparks
    if rng.random() < 0.7:
        sp = (crease > 0.78) & (base > 0.82)
        rgb[sp] = np.clip(rgb[sp].astype(np.float32) + rng.uniform(25, 65), 0, 255).astype(np.uint8)
    return rgb


def _composite_with_shadow(bg: np.ndarray, fg: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Alpha-composite foreground with optional soft drop shadow onto bg."""
    out = bg.astype(np.float32)
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if rng.random() < 0.65:
        dx = int(rng.integers(1, 4))
        dy = int(rng.integers(1, 4))
        sh = np.roll(np.roll(m, dy, axis=0), dx, axis=1)
        sh[:dy, :] = 0.0
        sh[:, :dx] = 0.0
        sh_img = Image.fromarray((sh * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.8, 1.8))))
        sh_a = (np.asarray(sh_img, dtype=np.float32) / 255.0) * float(rng.uniform(0.28, 0.55))
        out *= (1.0 - sh_a[..., None])
    out = out * (1.0 - m[..., None]) + fg.astype(np.float32) * m[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _polygon_star(cx: float, cy: float, r_out: float, r_in: float, n: int, rot: float) -> list[tuple[float, float]]:
    pts = []
    for i in range(n * 2):
        r = r_out if i % 2 == 0 else r_in
        a = rot + i * math.pi / n
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _render_foil_sample(rng: np.random.Generator, coco_imgs=None, coco_indices=None) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(NUM_ATTRS, dtype=np.float32)
    foil = _voronoi_foil_texture(rng)
    set_attrs(y, "metallic_foil", "shiny_metal", "crinkled_faceted")
    variant = float(rng.random())
    if variant < 0.28:
        # Full-crop crinkled foil sheet / roll texture
        img = foil
        if rng.random() < 0.35:
            # Foil roll / cylinder shading
            cyl = 0.55 + 0.45 * np.cos((_XN - 0.5) * math.pi * 1.45)
            img = np.clip(img.astype(np.float32) * cyl[..., None], 0, 255).astype(np.uint8)
            set_attrs(y, "elongated_slim")
    else:
        # Compact/medium foil icon, ball, badge, sheet, star, or pouch on video/doc backdrop
        bg = _rand_bg(rng, coco_imgs, coco_indices, prefer_video=True)
        scale = float(rng.uniform(0.46, 0.86))
        cx = INPUT_SIZE * 0.5 + float(rng.uniform(-3.0, 3.0))
        cy = INPUT_SIZE * 0.5 + float(rng.uniform(-3.0, 3.0))
        r = INPUT_SIZE * 0.5 * scale
        mask_img = Image.new("L", (INPUT_SIZE, INPUT_SIZE), 0)
        d = ImageDraw.Draw(mask_img)
        shape_p = float(rng.random())
        if shape_p < 0.28:
            # Crumpled foil ball (irregular faceted polygon)
            nv = int(rng.integers(9, 15))
            rot = float(rng.uniform(0, math.pi * 2))
            pts = []
            for i in range(nv):
                a = rot + i * 2 * math.pi / nv
                rr = r * float(rng.uniform(0.76, 1.06))
                pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
            d.polygon(pts, fill=255)
            # Spherical shading boost
            rad_s = np.clip(1.12 - 0.52 * (((_XX - cx) / max(r, 1.0)) ** 2 + ((_YY - cy) / max(r, 1.0)) ** 2), 0.35, 1.15)
            foil = np.clip(foil.astype(np.float32) * rad_s[..., None], 0, 255).astype(np.uint8)
            set_attrs(y, "circular_round")
        elif shape_p < 0.50:
            # Circular foil badge/seal
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
            set_attrs(y, "circular_round", "icon_emblem", "high_contrast_graphic")
        elif shape_p < 0.72:
            # Folded square / rounded foil icon / foil sheet / pouch
            w = r * float(rng.uniform(0.85, 1.12))
            h = r * float(rng.uniform(0.72, 1.10))
            rad = int(rng.uniform(2, 7))
            d.rounded_rectangle((cx - w, cy - h, cx + w, cy + h), radius=rad, fill=255)
            set_attrs(y, "rectangular_box", "icon_emblem", "high_contrast_graphic")
            if rng.random() < 0.45:
                set_attrs(y, "kitchen_utensil")
        elif shape_p < 0.86:
            # Foil roll / wrapped bar
            w = r * float(rng.uniform(0.85, 1.15))
            h = r * float(rng.uniform(0.42, 0.62))
            d.rounded_rectangle((cx - w, cy - h, cx + w, cy + h), radius=max(2, int(h * 0.45)), fill=255)
            cyl = 0.58 + 0.52 * np.cos(((_YY - cy) / max(h, 1.0)) * 1.4)
            foil = np.clip(foil.astype(np.float32) * cyl[..., None], 0, 255).astype(np.uint8)
            set_attrs(y, "elongated_slim", "icon_emblem", "high_contrast_graphic", "kitchen_utensil")
        else:
            # Foil star / triangular corner fold
            if rng.random() < 0.5:
                pts = _polygon_star(cx, cy, r * 1.04, r * 0.55, int(rng.integers(5, 9)), float(rng.uniform(0, math.pi)))
                d.polygon(pts, fill=255)
                set_attrs(y, "star_burst", "icon_emblem", "high_contrast_graphic")
            else:
                pts = [(cx, cy - r), (cx + r * 0.98, cy + r * 0.82), (cx - r * 0.98, cy + r * 0.82)]
                d.polygon(pts, fill=255)
                set_attrs(y, "triangular_pointed", "icon_emblem", "high_contrast_graphic")
        mask = np.asarray(mask_img, dtype=np.float32) / 255.0
        # Crisp bright/dark border outline for sticker/icon contrast
        if rng.random() < 0.55:
            edge = mask_img.filter(ImageFilter.MaxFilter(3))
            edge_m = (np.asarray(edge, dtype=np.float32) - np.asarray(mask_img, dtype=np.float32)) / 255.0
            rim = float(rng.choice([24, 240]))
            bg = np.clip(bg.astype(np.float32) * (1.0 - edge_m[..., None]) + rim * edge_m[..., None], 0, 255).astype(np.uint8)
        img = _composite_with_shadow(bg, foil, mask, rng)
    if rng.random() < 0.35:
        img = np.asarray(Image.fromarray(img).rotate(float(rng.uniform(-18, 18)), resample=Image.BILINEAR), dtype=np.uint8)
    return img, y


def _render_icon_or_logo(rng: np.random.Generator, coco_imgs=None, coco_indices=None) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(NUM_ATTRS, dtype=np.float32)
    bg = _rand_bg(rng, coco_imgs, coco_indices, prefer_video=True)
    pil = Image.fromarray(bg)
    d = ImageDraw.Draw(pil)
    kind = int(rng.integers(0, 7))
    cx = INPUT_SIZE * 0.5 + float(rng.uniform(-2.5, 2.5))
    cy = INPUT_SIZE * 0.5 + float(rng.uniform(-2.5, 2.5))
    r = float(rng.uniform(12.0, 20.0))

    # Contrasting icon color vs background brightness
    bg_lum = float(bg.mean())
    if bg_lum < 120:
        fg_pool = [(245, 245, 245), (242, 196, 48), (235, 80, 62), (76, 205, 196), (255, 148, 54), (240, 210, 110)]
    else:
        fg_pool = [(28, 36, 52), (196, 42, 48), (24, 92, 178), (218, 128, 22), (38, 128, 72), (104, 48, 140)]
    fg = tuple(int(np.clip(c + rng.integers(-18, 18), 0, 255)) for c in fg_pool[int(rng.integers(0, len(fg_pool)))])
    accent = (248, 248, 248) if sum(fg) < 380 else (26, 28, 36)

    set_attrs(y, "icon_emblem", "high_contrast_graphic")
    if kind == 0:
        # Circular logo crest / seal / badge (ring + inner motif)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fg, outline=accent, width=2)
        r2 = r * 0.72
        d.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=accent, width=1)
        # Inner emblem: crown/mustache/diamond/chef-puff
        sub = int(rng.integers(0, 3))
        if sub == 0:
            d.polygon([(cx - r * 0.45, cy + r * 0.25), (cx - r * 0.45, cy - r * 0.2), (cx - r * 0.15, cy + r * 0.02),
                       (cx, cy - r * 0.35), (cx + r * 0.15, cy + r * 0.02), (cx + r * 0.45, cy - r * 0.2), (cx + r * 0.45, cy + r * 0.25)], fill=accent)
        elif sub == 1:
            d.ellipse((cx - r * 0.38, cy - r * 0.36, cx - r * 0.02, cy + r * 0.04), fill=accent)
            d.ellipse((cx + r * 0.02, cy - r * 0.36, cx + r * 0.38, cy + r * 0.04), fill=accent)
            d.ellipse((cx - r * 0.22, cy - r * 0.46, cx + r * 0.22, cy + r * 0.04), fill=accent)
            d.rectangle((cx - r * 0.26, cy + r * 0.04, cx + r * 0.26, cy + r * 0.32), fill=accent)
        else:
            d.polygon([(cx, cy - r * 0.42), (cx + r * 0.38, cy), (cx, cy + r * 0.42), (cx - r * 0.38, cy)], fill=accent)
        set_attrs(y, "logo_crest", "circular_round")
    elif kind == 1:
        # Shield crest
        pts = [(cx - r * 0.8, cy - r * 0.85), (cx + r * 0.8, cy - r * 0.85),
               (cx + r * 0.78, cy + r * 0.1), (cx, cy + r * 0.92), (cx - r * 0.78, cy + r * 0.1)]
        d.polygon(pts, fill=fg, outline=accent)
        d.line([(cx - r * 0.5, cy - r * 0.2), (cx + r * 0.5, cy - r * 0.2)], fill=accent, width=2)
        d.line([(cx, cy - r * 0.6), (cx, cy + r * 0.55)], fill=accent, width=2)
        set_attrs(y, "logo_crest")
    elif kind == 2:
        # Warning triangle / hazard sign
        wcol = (242, 198, 32) if rng.random() < 0.75 else (220, 48, 42)
        pts = [(cx, cy - r * 0.95), (cx + r * 0.96, cy + r * 0.82), (cx - r * 0.96, cy + r * 0.82)]
        d.polygon(pts, fill=wcol, outline=(24, 24, 24))
        d.line(pts + [pts[0]], fill=(24, 24, 24), width=2)
        d.rectangle((cx - 2, cy - r * 0.34, cx + 2, cy + r * 0.24), fill=(22, 22, 22))
        d.ellipse((cx - 2.3, cy + r * 0.36, cx + 2.3, cy + r * 0.60), fill=(22, 22, 22))
        set_attrs(y, "warning_sign", "triangular_pointed")
    elif kind == 3:
        # Star / gear burst emblem
        n_pts = int(rng.choice([5, 6, 8]))
        pts = _polygon_star(cx, cy, r * 1.0, r * float(rng.uniform(0.45, 0.72)), n_pts, float(rng.uniform(0, math.pi)))
        d.polygon(pts, fill=fg, outline=accent)
        if n_pts >= 6:
            d.ellipse((cx - r * 0.28, cy - r * 0.28, cx + r * 0.28, cy + r * 0.28), fill=accent)
        set_attrs(y, "star_burst")
    elif kind == 4:
        # Rounded square app icon
        d.rounded_rectangle((cx - r, cy - r, cx + r, cy + r), radius=6, fill=fg, outline=accent, width=2)
        if rng.random() < 0.5:
            d.ellipse((cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45), fill=accent)
        else:
            d.polygon([(cx - r * 0.35, cy - r * 0.4), (cx + r * 0.42, cy), (cx - r * 0.35, cy + r * 0.4)], fill=accent)
        set_attrs(y, "rectangular_box")
    elif kind == 5:
        # Kitchen utensil icon (spoon/fork/knife/pan)
        ut = int(rng.integers(0, 3))
        if ut == 0:
            # Spoon
            d.ellipse((cx - 6, cy - r * 0.9, cx + 6, cy - r * 0.1), fill=fg)
            d.rectangle((cx - 2, cy - r * 0.15, cx + 2, cy + r * 0.9), fill=fg)
            set_attrs(y, "elongated_slim")
        elif ut == 1:
            # Fork
            for tx in (-5, 0, 5):
                d.rectangle((cx + tx - 1, cy - r * 0.9, cx + tx + 1, cy - r * 0.25), fill=fg)
            d.rectangle((cx - 6, cy - r * 0.3, cx + 6, cy - r * 0.08), fill=fg)
            d.rectangle((cx - 2, cy - r * 0.1, cx + 2, cy + r * 0.9), fill=fg)
            set_attrs(y, "elongated_slim")
        else:
            # Frying pan
            d.ellipse((cx - r * 0.72, cy - r * 0.55, cx + r * 0.28, cy + r * 0.45), fill=fg, outline=accent, width=1)
            d.line([(cx + r * 0.22, cy - r * 0.05), (cx + r * 0.95, cy - r * 0.55)], fill=fg, width=4)
            set_attrs(y, "circular_round")
        set_attrs(y, "kitchen_utensil")
    else:
        # Document / folder icon
        d.polygon([(cx - r * 0.72, cy - r * 0.85), (cx + r * 0.35, cy - r * 0.85),
                   (cx + r * 0.72, cy - r * 0.45), (cx + r * 0.72, cy + r * 0.85),
                   (cx - r * 0.72, cy + r * 0.85)], fill=(246, 246, 242), outline=fg)
        for ly in (-0.3, 0.0, 0.3, 0.55):
            d.line([(cx - r * 0.45, cy + r * ly), (cx + r * 0.45, cy + r * ly)], fill=fg, width=2)
        set_attrs(y, "paper_document", "rectangular_box", "text_label")
    return np.asarray(pil, dtype=np.uint8), y


def _render_doc_ui_chart(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(NUM_ATTRS, dtype=np.float32)
    on_paper = bool(rng.random() < 0.72)
    bg_c = (int(rng.integers(236, 255)), int(rng.integers(236, 255)), int(rng.integers(230, 252))) if on_paper else (
        int(rng.integers(18, 46)), int(rng.integers(22, 54)), int(rng.integers(32, 74))
    )
    pil = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), bg_c)
    d = ImageDraw.Draw(pil)
    ink = (30, 34, 44) if on_paper else (235, 238, 246)
    palette = [(42, 118, 224), (232, 92, 54), (48, 178, 114), (238, 182, 38), (146, 82, 208)]
    mode = int(rng.integers(0, 5))
    set_attrs(y, "high_contrast_graphic")
    if mode == 0:
        # Bar chart
        d.line([(6, 6), (6, 42), (42, 42)], fill=ink, width=2)
        for gx in range(14, 42, 8):
            d.line([(6, gx), (42, gx)], fill=(200, 205, 212) if on_paper else (60, 68, 86), width=1)
        nb = int(rng.integers(4, 7))
        bw = max(3, int(30 / nb) - 1)
        for i in range(nb):
            x0 = 9 + i * (bw + 2)
            h = int(rng.integers(7, 34))
            d.rectangle((x0, 41 - h, x0 + bw, 41), fill=palette[i % len(palette)])
        set_attrs(y, "chart_diagram")
        if on_paper:
            set_attrs(y, "paper_document")
    elif mode == 1:
        # Line chart
        d.line([(6, 6), (6, 42), (42, 42)], fill=ink, width=2)
        n_lines = int(rng.integers(1, 3))
        for li in range(n_lines):
            xs = np.linspace(7, 41, 7)
            ys = rng.uniform(10, 39, size=7)
            pts = list(zip(xs.tolist(), ys.tolist()))
            d.line(pts, fill=palette[li % len(palette)], width=2)
        set_attrs(y, "chart_diagram")
        if on_paper:
            set_attrs(y, "paper_document")
    elif mode == 2:
        # Pie chart
        bbox = (7, 7, 41, 41)
        cur = 0
        for i in range(int(rng.integers(3, 5))):
            span = int(rng.integers(45, 130))
            end = 360 if i == 3 else min(360, cur + span)
            d.pieslice(bbox, cur, end, fill=palette[i % len(palette)], outline=bg_c)
            cur = end
            if cur >= 360:
                break
        if cur < 360:
            d.pieslice(bbox, cur, 360, fill=palette[4], outline=bg_c)
        set_attrs(y, "chart_diagram", "circular_round")
        if on_paper:
            set_attrs(y, "paper_document")
    elif mode == 3:
        # Text block / heading / title card
        if rng.random() < 0.55:
            # Title banner
            d.rectangle((4, 6, 36, 13), fill=palette[int(rng.integers(0, len(palette)))])
            start_y = 18
        else:
            start_y = 7
        for ry in range(start_y, 43, 5):
            if rng.random() < 0.14:
                continue
            w = int(rng.integers(18, 40))
            # Simulated word segments
            x = 5
            while x < w:
                seg = int(rng.integers(3, 9))
                d.rectangle((x, ry, min(x + seg, 43), ry + 2), fill=ink)
                x += seg + int(rng.integers(2, 4))
        set_attrs(y, "text_label")
        if on_paper:
            set_attrs(y, "paper_document")
    else:
        # UI button / card / toggle controls
        set_attrs(y, "ui_control", "rectangular_box")
        bcol = palette[int(rng.integers(0, len(palette)))]
        d.rounded_rectangle((6, 12, 42, 30), radius=6, fill=bcol, outline=ink, width=1)
        d.rectangle((14, 19, 34, 23), fill=(250, 250, 252))
        d.rounded_rectangle((10, 34, 28, 42), radius=4, fill=(140, 148, 162))
        d.ellipse((19, 35, 27, 41), fill=(250, 250, 252))
        set_attrs(y, "text_label")
    return np.asarray(pil, dtype=np.uint8), y


def _render_material(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(NUM_ATTRS, dtype=np.float32)
    mat = int(rng.integers(0, 9))
    if mat == 0:
        # Gold / brass metallic sheen
        ang = float(rng.uniform(0, math.pi * 2))
        t = (_XN - 0.5) * math.cos(ang) + (_YN - 0.5) * math.sin(ang)
        sheen = 0.5 + 0.5 * np.cos(t * float(rng.uniform(4.0, 9.0)) + float(rng.uniform(0, 3)))
        sheen = np.clip(sheen ** 0.7 + rng.normal(0, 0.03, size=sheen.shape), 0.0, 1.0)
        c_dark = np.array([112, 76, 14], dtype=np.float32)
        c_hi = np.array([255, 224, 98], dtype=np.float32)
        arr = c_dark[None, None, :] * (1.0 - sheen[..., None]) + c_hi[None, None, :] * sheen[..., None]
        if rng.random() < 0.45:
            pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            d = ImageDraw.Draw(pil)
            d.ellipse((8, 8, 40, 40), outline=(255, 240, 150), width=3)
            arr = np.asarray(pil, dtype=np.float32)
            set_attrs(y, "circular_round")
        set_attrs(y, "gold_brass", "shiny_metal")
    elif mat == 1:
        # Brushed chrome / steel (smooth linear sheen, NOT crinkled Voronoi)
        ang = float(rng.uniform(0, math.pi))
        t = (_XN - 0.5) * math.cos(ang) + (_YN - 0.5) * math.sin(ang)
        band = 0.42 + 0.55 * np.exp(-((t - float(rng.uniform(-0.2, 0.2))) ** 2) / 0.06)
        streak = rng.normal(0, 0.04, size=(INPUT_SIZE, 1)).astype(np.float32)
        v = np.clip((band + streak) * 235.0, 30, 250)
        arr = np.stack([v * 0.96, v * 0.99, np.minimum(255, v * 1.03)], axis=2)
        set_attrs(y, "shiny_metal")
    elif mat == 2:
        # Glass / crystal translucent sheen & refraction
        base = np.array([rng.uniform(160, 210), rng.uniform(210, 245), rng.uniform(230, 255)], dtype=np.float32)
        arr = np.broadcast_to(base[None, None, :], (INPUT_SIZE, INPUT_SIZE, 3)).copy()
        spec = np.exp(-((_XN + _YN - float(rng.uniform(0.6, 1.3))) ** 2) / 0.015)
        spec2 = np.exp(-((_XN - _YN - float(rng.uniform(-0.3, 0.3))) ** 2) / 0.03)
        arr = arr * 0.8 + (spec[..., None] * 140.0 + spec2[..., None] * 60.0)
        pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(pil)
        d.rounded_rectangle((6, 6, 42, 42), radius=8, outline=(255, 255, 255), width=2)
        arr = np.asarray(pil, dtype=np.float32)
        set_attrs(y, "glass_crystal", "shiny_metal")
    elif mat == 3:
        # Natural wood grain
        freq = float(rng.uniform(5.0, 11.0))
        warp = np.sin(_YN * math.pi * float(rng.uniform(1.5, 3.5)) + float(rng.uniform(0, 6))) * 0.12
        g = 0.5 + 0.5 * np.sin((_XN + warp) * math.pi * freq + float(rng.uniform(0, 6)))
        c1 = np.array([rng.uniform(90, 130), rng.uniform(52, 82), rng.uniform(22, 40)], dtype=np.float32)
        c2 = np.array([rng.uniform(165, 212), rng.uniform(118, 158), rng.uniform(68, 102)], dtype=np.float32)
        arr = c1[None, None, :] * (1.0 - g[..., None]) + c2[None, None, :] * g[..., None]
        if rng.random() < 0.5:
            arr = np.transpose(arr, (1, 0, 2))
        set_attrs(y, "wood_natural")
    elif mat == 4:
        # Soft fabric weave / knit
        hue = np.array([rng.uniform(60, 220), rng.uniform(60, 220), rng.uniform(60, 220)], dtype=np.float32)
        weave = 0.86 + 0.14 * np.sin(_XX * 1.9) * np.cos(_YY * 1.9)
        fold = 0.72 + 0.28 * np.sin(_XN * math.pi * float(rng.uniform(1.5, 3.0)) + _YN * 1.2)
        arr = hue[None, None, :] * (weave * fold)[..., None] + rng.normal(0, 4.0, size=(INPUT_SIZE, INPUT_SIZE, 3))
        set_attrs(y, "fabric_soft")
    elif mat == 5:
        # Glossy plastic smooth vivid shape with curved white highlight
        bg = _rand_bg(rng, prefer_video=True).astype(np.float32)
        c = np.array([rng.uniform(40, 250), rng.uniform(40, 250), rng.uniform(40, 250)], dtype=np.float32)
        m = ((_CX ** 2 + _CY ** 2) < float(rng.uniform(0.45, 0.78))).astype(np.float32)
        shade = np.clip(1.0 - 0.45 * _RAD, 0.45, 1.0)
        hl = np.exp(-(((_CX + 0.30) ** 2 + (_CY + 0.32) ** 2) / 0.045))
        fg = np.clip(c[None, None, :] * shade[..., None] + hl[..., None] * 210.0, 0, 255)
        arr = bg * (1.0 - m[..., None]) + fg * m[..., None]
        set_attrs(y, "glossy_plastic", "circular_round")
    elif mat == 6:
        # Liquid water ripples & caustics (distinct spatial waves, NOT flat solid blue!)
        w1 = np.sin(_XN * math.pi * float(rng.uniform(4, 9)) + np.sin(_YN * math.pi * 3.0) * 1.5)
        w2 = np.cos(_YN * math.pi * float(rng.uniform(5, 11)) - _XN * 4.0)
        rip = 0.5 + 0.28 * w1 + 0.22 * w2
        caustic = np.clip((rip - 0.72) * 3.5, 0.0, 1.0)
        deep = np.array([12, 68, 128], dtype=np.float32)
        shallow = np.array([58, 178, 224], dtype=np.float32)
        arr = deep[None, None, :] * (1.0 - rip[..., None]) + shallow[None, None, :] * rip[..., None]
        arr += caustic[..., None] * np.array([120, 155, 165], dtype=np.float32)
        set_attrs(y, "liquid_water")
    elif mat == 7:
        # Glowing neon / lamp / bulb halo on darker bg
        dark = np.array([rng.uniform(8, 28), rng.uniform(10, 32), rng.uniform(14, 40)], dtype=np.float32)
        cx = float(rng.uniform(-0.25, 0.25))
        cy = float(rng.uniform(-0.25, 0.25))
        d2 = (_CX - cx) ** 2 + (_CY - cy) ** 2
        glow = np.exp(-d2 / float(rng.uniform(0.08, 0.28)))
        core = np.exp(-d2 / 0.018)
        colors = [
            np.array([255, 198, 72]), np.array([72, 232, 255]),
            np.array([255, 72, 168]), np.array([112, 255, 128]),
        ]
        gc = colors[int(rng.integers(0, len(colors)))].astype(np.float32)
        arr = dark[None, None, :] + glow[..., None] * gc[None, None, :] + core[..., None] * 210.0
        set_attrs(y, "glowing_light")
    else:
        # Organic food (fruit/bread/leaf blob with natural speckling)
        bg = _rand_bg(rng, prefer_video=False).astype(np.float32)
        food_cols = [
            (215, 58, 42), (240, 148, 34), (235, 206, 52),
            (78, 168, 52), (188, 124, 62), (146, 48, 92),
        ]
        fc = np.array(food_cols[int(rng.integers(0, len(food_cols)))], dtype=np.float32)
        wob = 0.08 * np.sin(_ANG * float(rng.integers(3, 6)) + float(rng.uniform(0, 6)))
        m = ((_RAD + wob) < float(rng.uniform(0.55, 0.78))).astype(np.float32)
        shade = np.clip(1.05 - 0.55 * (((_CX + 0.22) ** 2 + (_CY + 0.22) ** 2) ** 0.7), 0.35, 1.1)
        speck = rng.normal(0, 10.0, size=(INPUT_SIZE, INPUT_SIZE, 3))
        fg = np.clip(fc[None, None, :] * shade[..., None] + speck, 0, 255)
        arr = bg * (1.0 - m[..., None]) + fg * m[..., None]
        set_attrs(y, "food_organic", "photorealistic", "circular_round")
    return np.clip(arr, 0, 255).astype(np.uint8), y


def _render_hard_negative(rng: np.random.Generator, coco_imgs=None, coco_indices=None) -> tuple[np.ndarray, np.ndarray]:
    """Hard negatives: flat solid blue/colored/gray cards & plain textures."""
    y = np.zeros(NUM_ATTRS, dtype=np.float32)
    p = float(rng.random())
    if p < 0.62:
        # Solid or ultra-smooth gradient title card (explicitly heavy on blues & grays!)
        solid_blues_and_colors = [
            (18, 86, 192), (24, 102, 214), (10, 56, 148), (44, 134, 224),
            (16, 118, 168), (52, 92, 162), (28, 36, 56), (128, 134, 142),
            (184, 188, 192), (242, 244, 248), (18, 22, 28), (176, 48, 52),
            (46, 136, 78), (222, 178, 58), (112, 62, 152),
        ]
        if rng.random() < 0.75:
            c = np.array(solid_blues_and_colors[int(rng.integers(0, len(solid_blues_and_colors)))], dtype=np.float32)
            c += rng.uniform(-16, 16, size=3)
        else:
            c = rng.uniform(8, 248, size=3).astype(np.float32)
        c1 = np.clip(c, 0, 255)
        if rng.random() < 0.45:
            c2 = np.clip(c1 + rng.uniform(-24, 24, size=3), 0, 255)
            t = np.clip(_YN * float(rng.uniform(0.7, 1.0)) + _XN * float(rng.uniform(0.0, 0.3)), 0.0, 1.0)
            arr = c1[None, None, :] * (1.0 - t[..., None]) + c2[None, None, :] * t[..., None]
        else:
            arr = np.broadcast_to(c1[None, None, :], (INPUT_SIZE, INPUT_SIZE, 3)).copy()
        if rng.random() < 0.4:
            arr += rng.normal(0, rng.uniform(0.5, 2.5), size=(INPUT_SIZE, INPUT_SIZE, 3))
        img = np.clip(arr, 0, 255).astype(np.uint8)
    elif p < 0.80:
        # Smooth matte gray/blue rectangle or circle on solid bg (anti-shortcut vs foil!)
        bg = _rand_bg(rng, prefer_video=True)
        pil = Image.fromarray(bg)
        d = ImageDraw.Draw(pil)
        val = int(rng.integers(100, 210))
        col = (val, val + int(rng.integers(-6, 6)), val + int(rng.integers(-4, 12)))
        col = tuple(int(np.clip(v, 0, 255)) for v in col)
        if rng.random() < 0.5:
            d.rounded_rectangle((10, 10, 38, 38), radius=5, fill=col)
            set_attrs(y, "rectangular_box")
        else:
            d.ellipse((10, 10, 38, 38), fill=col)
            set_attrs(y, "circular_round")
        img = np.asarray(pil, dtype=np.uint8)
    else:
        # Random low-saliency COCO background patch
        if coco_imgs is not None and coco_indices is not None and len(coco_indices) > 0:
            idx = int(coco_indices[int(rng.integers(0, len(coco_indices)))])
            src = coco_imgs[idx]
            y0 = int(rng.integers(0, src.shape[0] - 48 + 1))
            x0 = int(rng.integers(0, src.shape[1] - 48 + 1))
            img = src[y0:y0 + 48, x0:x0 + 48].copy()
            set_attrs(y, "photorealistic")
        else:
            img = _rand_bg(rng, prefer_video=True)
    return img, y


def _sample_real_coco_crop(
    rng: np.random.Generator,
    imgs_np: np.ndarray,
    boxes_all: list,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    for _ in range(8):
        idx = int(indices[int(rng.integers(0, len(indices)))])
        bs = boxes_all[idx]
        if not bs:
            continue
        cid, x0, y0, x1, y1 = bs[int(rng.integers(0, len(bs)))]
        if cid not in COCO_ATTR_MAP:
            continue
        bw = (x1 - x0) * 160.0
        bh = (y1 - y0) * 160.0
        if bw < 12 or bh < 12:
            continue
        # Mild context padding around the object
        pad = float(rng.uniform(0.06, 0.20))
        px0 = max(0, int(round((x0 - pad * (x1 - x0)) * 160.0)))
        py0 = max(0, int(round((y0 - pad * (y1 - y0)) * 160.0)))
        px1 = min(160, int(round((x1 + pad * (x1 - x0)) * 160.0)))
        py1 = min(160, int(round((y1 + pad * (y1 - y0)) * 160.0)))
        if px1 - px0 < 10 or py1 - py0 < 10:
            continue
        crop = Image.fromarray(imgs_np[idx, py0:py1, px0:px1]).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        y = np.zeros(NUM_ATTRS, dtype=np.float32)
        for a in COCO_ATTR_MAP[cid]:
            set_attrs(y, a)
        aspect = max(bw / max(bh, 1.0), bh / max(bw, 1.0))
        if aspect > 2.3:
            set_attrs(y, "elongated_slim")
        return np.asarray(crop, dtype=np.uint8), y
    # Fallback background crop
    idx = int(indices[int(rng.integers(0, len(indices)))])
    src = imgs_np[idx]
    crop = Image.fromarray(src[56:104, 56:104])
    y = np.zeros(NUM_ATTRS, dtype=np.float32)
    set_attrs(y, "photorealistic")
    return np.asarray(crop, dtype=np.uint8), y


def build_split(
    n_total: int,
    seed: int,
    coco_imgs: np.ndarray | None,
    coco_boxes: list | None,
    coco_indices: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = np.empty((n_total, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    ys = np.empty((n_total, NUM_ATTRS), dtype=np.float32)

    has_coco = coco_imgs is not None and coco_boxes is not None and coco_indices is not None and len(coco_indices) > 0
    # Balanced mixture (~12k train):
    # foil 13%, icons/logos 15%, doc/ui/chart 13%, materials 16%, hard neg 11%, real COCO 32%
    w_foil = int(round(n_total * 0.13))
    w_icon = int(round(n_total * 0.15))
    w_doc = int(round(n_total * 0.13))
    w_mat = int(round(n_total * 0.16))
    w_neg = int(round(n_total * 0.11))
    w_coco = max(0, n_total - (w_foil + w_icon + w_doc + w_mat + w_neg)) if has_coco else 0
    rem = n_total - (w_foil + w_icon + w_doc + w_mat + w_neg + w_coco)
    w_neg += rem

    i = 0
    for _ in range(w_foil):
        img, y = _render_foil_sample(rng, coco_imgs, coco_indices)
        apply_pixel_lighting_attrs(img, y)
        xs[i], ys[i] = img, y
        i += 1
    for _ in range(w_icon):
        img, y = _render_icon_or_logo(rng, coco_imgs, coco_indices)
        apply_pixel_lighting_attrs(img, y)
        xs[i], ys[i] = img, y
        i += 1
    for _ in range(w_doc):
        img, y = _render_doc_ui_chart(rng)
        apply_pixel_lighting_attrs(img, y)
        xs[i], ys[i] = img, y
        i += 1
    for _ in range(w_mat):
        img, y = _render_material(rng)
        apply_pixel_lighting_attrs(img, y)
        xs[i], ys[i] = img, y
        i += 1
    for _ in range(w_neg):
        img, y = _render_hard_negative(rng, coco_imgs, coco_indices)
        apply_pixel_lighting_attrs(img, y)
        xs[i], ys[i] = img, y
        i += 1
    for _ in range(w_coco):
        img, y = _sample_real_coco_crop(rng, coco_imgs, coco_boxes, coco_indices)
        apply_pixel_lighting_attrs(img, y)
        xs[i], ys[i] = img, y
        i += 1

    # Mild pixel noise on a subset of synthetic crops for robustness
    perm = rng.permutation(n_total)
    return xs[perm], ys[perm]


def compute_macro_f1(probs: np.ndarray, targets: np.ndarray, thr: float = 0.5) -> tuple[float, dict[str, float]]:
    preds = (probs >= thr).astype(np.float32)
    per_attr: dict[str, float] = {}
    f1s: list[float] = []
    for c, name in enumerate(ATTR_NAMES):
        t = targets[:, c]
        p = preds[:, c]
        if t.sum() == 0:
            continue
        tp = float((p * t).sum())
        fp = float((p * (1.0 - t)).sum())
        fn = float(((1.0 - p) * t).sum())
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        per_attr[name] = round(f1, 4)
        f1s.append(f1)
    return (float(np.mean(f1s)) if f1s else 0.0), per_attr


@torch.no_grad()
def predict_probs(model: nn.Module, xs_u8: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = np.empty((len(xs_u8), NUM_ATTRS), dtype=np.float32)
    for s in range(0, len(xs_u8), batch_size):
        arr = xs_u8[s:s + batch_size].astype(np.float32) / 127.5 - 1.0
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        out[s:s + batch_size] = torch.sigmoid(model(t)).cpu().numpy()
    return out


def build_probe_samples(seed: int = 9999, coco_imgs=None, coco_boxes=None, val_indices=None) -> dict[str, np.ndarray]:
    """Generate unseen probe samples for qualitative & quantitative int8 checks."""
    rng = np.random.default_rng(seed)
    probes: dict[str, np.ndarray] = {}

    # (a) Tinfoil icon on solid blue video bg
    foil = _voronoi_foil_texture(rng)
    blue_bg = np.full((INPUT_SIZE, INPUT_SIZE, 3), [22, 92, 198], dtype=np.uint8)
    m_img = Image.new("L", (INPUT_SIZE, INPUT_SIZE), 0)
    ImageDraw.Draw(m_img).rounded_rectangle((8, 8, 40, 40), radius=6, fill=255)
    probes["tinfoil_icon_blue_bg"] = _composite_with_shadow(blue_bg, foil, np.asarray(m_img) / 255.0, rng)

    # (b) Plain solid blue title card (hard negative!)
    probes["plain_blue_title_card"] = np.full((INPUT_SIZE, INPUT_SIZE, 3), [20, 88, 196], dtype=np.uint8)

    # (c) Circular logo crest
    pil = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (26, 34, 48))
    d = ImageDraw.Draw(pil)
    d.ellipse((6, 6, 42, 42), fill=(214, 168, 44), outline=(250, 250, 250), width=2)
    d.ellipse((11, 11, 37, 37), outline=(250, 250, 250), width=1)
    d.polygon([(16, 29), (16, 20), (21, 24), (24, 16), (27, 24), (32, 20), (32, 29)], fill=(250, 250, 250))
    probes["circular_logo_crest"] = np.asarray(pil, dtype=np.uint8)

    # (d) Warning triangle
    pil = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (36, 42, 52))
    d = ImageDraw.Draw(pil)
    pts = [(24, 6), (42, 40), (6, 40)]
    d.polygon(pts, fill=(242, 196, 30), outline=(20, 20, 20))
    d.line(pts + [pts[0]], fill=(20, 20, 20), width=2)
    d.rectangle((22, 17, 26, 29), fill=(20, 20, 20))
    d.ellipse((22, 31, 26, 36), fill=(20, 20, 20))
    probes["warning_triangle"] = np.asarray(pil, dtype=np.uint8)

    # (e) Bar chart
    pil = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (248, 248, 246))
    d = ImageDraw.Draw(pil)
    d.line([(6, 6), (6, 42), (42, 42)], fill=(30, 34, 44), width=2)
    for i, (h, col) in enumerate([(14, (42, 118, 224)), (26, (232, 92, 54)), (19, (48, 178, 114)), (32, (238, 182, 38))]):
        x0 = 10 + i * 8
        d.rectangle((x0, 41 - h, x0 + 5, 41), fill=col)
    probes["bar_chart"] = np.asarray(pil, dtype=np.uint8)

    # (f) Real COCO val crop
    if coco_imgs is not None and coco_boxes is not None and val_indices is not None and len(val_indices) > 0:
        crop, _ = _sample_real_coco_crop(rng, coco_imgs, coco_boxes, val_indices)
        probes["real_coco_val_crop"] = crop

    return probes


def _summarize_probe(probs: np.ndarray, top_k: int = 5) -> dict:
    top_idx = np.argsort(-probs)[:top_k]
    return {
        "top": {ATTR_NAMES[i]: round(float(probs[i]), 4) for i in top_idx},
        "key_scores": {
            k: round(float(probs[ATTR_IDX[k]]), 4)
            for k in ("metallic_foil", "shiny_metal", "crinkled_faceted", "liquid_water",
                      "icon_emblem", "logo_crest", "warning_sign", "chart_diagram", "paper_document")
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/patchnet.amp")
    ap.add_argument("--imgs", default="/tmp/askme-data/cache20k_imgs.npy")
    ap.add_argument("--boxes", default="/tmp/askme-data/cache20k_boxes.json")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--train-n", type=int, default=12000)
    ap.add_argument("--val-n", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true", help="1 tiny epoch smoke test")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.dry_run:
        args.epochs = 1
        args.train_n = 256
        args.val_n = 64

    coco_imgs = None
    coco_boxes = None
    train_idx = None
    val_idx = None
    if os.path.exists(args.imgs) and os.path.exists(args.boxes):
        coco_imgs = np.load(args.imgs, mmap_mode="r")
        meta = json.load(open(args.boxes))
        coco_boxes = meta["boxes"]
        n_tr = int(meta["train_count"])
        n_va = int(meta["val_count"])
        train_idx = np.arange(0, n_tr, dtype=np.int64)
        val_idx = np.arange(n_tr, n_tr + n_va, dtype=np.int64)
        print(f"COCO cache loaded: train={n_tr}, val={n_va} (strict disjoint splits)", flush=True)
    else:
        print("WARNING: COCO cache missing; using synthetic-only samples", flush=True)

    t0 = time.time()
    x_tr, y_tr = build_split(args.train_n, args.seed + 1, coco_imgs, coco_boxes, train_idx)
    x_va, y_va = build_split(args.val_n, args.seed + 2, coco_imgs, coco_boxes, val_idx)
    print(f"dataset built in {time.time() - t0:.1f}s: train={x_tr.shape}, val={x_va.shape}", flush=True)

    # Mild damped positive class weights to balance rare attributes without causing FP storms.
    pos = y_tr.sum(axis=0)
    neg = len(y_tr) - pos
    pw = np.clip((neg / np.maximum(pos, 1.0)) ** 0.35, 1.0, 2.5).astype(np.float32)
    pos_weight = torch.from_numpy(pw)

    model = AskMePatchNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"AskMePatchNet params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    steps_per_ep = math.ceil(len(x_tr) / args.batch)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, int(steps_per_ep * 1.0)) if args.epochs > 2 else 1

    best_f1 = -1.0
    best_state = None
    global_step = 0
    rng = np.random.default_rng(args.seed + 10)
    t_train = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        order = rng.permutation(len(x_tr))
        loss_sum = 0.0
        n_b = 0
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            xb = torch.from_numpy(x_tr[idx].astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2).contiguous()
            yb = torch.from_numpy(y_tr[idx])
            # Light noise & horizontal flip augmentation (preserves lighting/color & attr labels)
            flip_m = torch.rand(len(idx)) < 0.5
            if flip_m.any():
                xb[flip_m] = torch.flip(xb[flip_m], dims=[3])
            if not args.dry_run:
                xb = (xb + torch.randn_like(xb) * 0.025).clamp(-1.0, 1.0)
            if global_step < warmup_steps:
                lr_now = args.lr * (global_step + 1) / warmup_steps
            else:
                prog = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                lr_now = 5e-5 + 0.5 * (args.lr - 5e-5) * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            global_step += 1
            loss_sum += float(loss.detach())
            n_b += 1

        val_probs = predict_probs(model, x_va)
        macro_f1, _ = compute_macro_f1(val_probs, y_va, thr=0.5)
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"ep {ep:2d}/{args.epochs}: loss={loss_sum/max(1,n_b):.4f} val_macro_f1={macro_f1:.4f} "
              f"best={best_f1:.4f} ({time.time()-ep_t0:.2f}s)", flush=True)

    train_secs = time.time() - t_train
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    fp_probs = predict_probs(model, x_va)
    fp_macro_f1, fp_per_attr = compute_macro_f1(fp_probs, y_va, thr=0.5)

    # Export atomically to AMP1 and reload from disk to verify exact int8 behavior.
    sha256, nbytes = export_amp1(model, args.out)
    amp_model = Amp1Model(args.out)
    int8_probs = predict_probs(amp_model, x_va)
    int8_macro_f1, int8_per_attr = compute_macro_f1(int8_probs, y_va, thr=0.5)
    max_abs_diff = float(np.max(np.abs(fp_probs - int8_probs)))

    # Unseen probe verification on int8 AMP1 model reloaded from disk
    probes = build_probe_samples(seed=9999, coco_imgs=coco_imgs, coco_boxes=coco_boxes, val_indices=val_idx)
    probe_results = {}
    for pname, pimg in probes.items():
        pr = predict_probs(amp_model, pimg[None, ...])[0]
        probe_results[pname] = _summarize_probe(pr)

    meta = {
        "format": "AMP1",
        "model": "AskMe-PatchNet (DSConv-48-GAP+GMP-FC)",
        "input_size": INPUT_SIZE,
        "num_attrs": NUM_ATTRS,
        "attrs": ATTR_NAMES,
        "params": n_params,
        "file_bytes": nbytes,
        "sha256": sha256,
        "seed": args.seed,
        "epochs": args.epochs,
        "train_n": args.train_n,
        "val_n": args.val_n,
        "train_seconds": round(train_secs, 2),
        "fp32_val_macro_f1": round(fp_macro_f1, 4),
        "int8_val_macro_f1": round(int8_macro_f1, 4),
        "max_prob_abs_diff_fp32_vs_int8": round(max_abs_diff, 4),
        "int8_per_attr_f1": int8_per_attr,
        "probes_int8": probe_results,
        "dry_run": bool(args.dry_run),
    }
    tmp_json = args.out + ".json.tmp"
    with open(tmp_json, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_json, args.out + ".json")

    print(f"AMP1 written: {args.out} ({nbytes} bytes, sha256={sha256[:12]}...)", flush=True)
    print(f"val macro F1: fp32={fp_macro_f1:.4f}, int8={int8_macro_f1:.4f}, max_diff={max_abs_diff:.4f}", flush=True)
    for pname, pres in probe_results.items():
        print(f"  probe[{pname}]: top={pres['top']} foil={pres['key_scores']['metallic_foil']} water={pres['key_scores']['liquid_water']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
