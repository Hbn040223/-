"""Frozen vision transformer patch embeddings with one normal prototype bank for all products."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

WEIGHTS_HASH = "a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97"
DINO_HASH = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
DINO_REG4_HASH = "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb"
WEIGHTS_BY_MODEL = {"deit_tiny": WEIGHTS_HASH, "dinov2_small": DINO_HASH, "dinov2_small_reg4": DINO_REG4_HASH}
LONG_EDGE = 256
RESAMPLE = getattr(Image, "Resampling", Image).BILINEAR


class LayerScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    """Pre-norm attention/MLP block. DINOv2 adds learned residual scaling."""
    def __init__(self, width, use_layerscale):
        super().__init__()
        self.heads = width // 64
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(width, width * 3), proj=nn.Linear(width, width)))
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(width, width * 4), fc2=nn.Linear(width * 4, width)))
        self.ls1 = LayerScale(width) if use_layerscale else nn.Identity()
        self.ls2 = LayerScale(width) if use_layerscale else nn.Identity()

    def forward(self, x):
        b, n, width = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, width)
        x = x + self.ls1(self.attn.proj(attention))
        return x + self.ls2(self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x)))))


class PatchEncoder(nn.Module):
    def __init__(self, backbone="deit_tiny", *, norm_mode="all"):
        super().__init__()
        if backbone not in WEIGHTS_BY_MODEL:
            raise ValueError(f"Unknown backbone: {backbone}")
        if norm_mode not in ("all", "final"):
            raise ValueError(f"Unknown feature normalization: {norm_mode}")
        self.norm_mode = norm_mode
        self.dino = backbone.startswith("dinov2_small")
        self.num_registers = 4 if backbone == "dinov2_small_reg4" else 0
        width, self.patch_size, self.pos_side, self.taps = (
            (384, 14, 37, (6, 12)) if self.dino else (192, 16, 14, (3, 6)))
        self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, width, self.patch_size, self.patch_size)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        if self.num_registers:
            self.register_tokens = nn.Parameter(torch.zeros(1, self.num_registers, width))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.pos_side**2, width))
        self.blocks = nn.ModuleList(Block(width, self.dino) for _ in range(self.taps[-1]))
        self.norm = nn.LayerNorm(width, eps=1e-6) if self.dino else nn.Identity()
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def positional_grid(self, gh, gw):
        field = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, -1, self.pos_side, self.pos_side)
        if self.dino:
            if (gh, gw) == (self.pos_side, self.pos_side):
                return field
            if self.num_registers:
                return F.interpolate(field, size=(gh, gw), mode="bicubic", align_corners=False, antialias=True)
            # The original non-register DINOv2 checkpoint uses a 0.1 interpolation offset.
            factors = ((gh + 0.1) / self.pos_side, (gw + 0.1) / self.pos_side)
            return F.interpolate(field, scale_factor=factors, mode="bicubic", align_corners=False)
        return F.interpolate(field, (gh, gw), mode="bicubic", align_corners=False)

    def forward(self, image, *, phase_end=None):
        if image.mode != "RGB":
            image = image.convert("RGB")
        w, h = image.size
        scale = LONG_EDGE / max(w, h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        pixels = np.array(image.resize((rw, rh), RESAMPLE))
        x = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(self.cls_token.device, torch.float32) / 255
        x = F.pad((x - self.rgb_mean) / self.rgb_std, (0, -rw % self.patch_size, 0, -rh % self.patch_size), mode="replicate")
        if phase_end is not None:
            phase_end("preprocess_ms")
        patches = self.patch_embed.proj(x)
        gh, gw = patches.shape[-2:]
        position = self.positional_grid(gh, gw)
        if position.shape[-2:] != (gh,gw):
            raise ValueError(f"Position grid shape {position.shape[-2:]} differs from patch grid {(gh, gw)}")
        sequence = [self.cls_token + self.pos_embed[:, :1]]
        if self.num_registers:
            sequence.append(self.register_tokens)
        sequence.append((patches + position).flatten(2).transpose(1, 2))
        x = torch.cat(sequence, dim=1)
        features = []
        for index, block in enumerate(self.blocks, 1):
            x = block(x)
            if index in self.taps:
                tokens = x[0, 1 + self.num_registers:]
                if self.norm_mode == "all" or index == self.taps[-1]:
                    tokens = self.norm(tokens)
                features.append(F.normalize(tokens, dim=-1))
        return F.normalize(torch.cat(features, dim=-1), dim=-1), (gh, gw), (rh, rw)


@torch.inference_mode()
def fit(args):
    state = args.weights.read_bytes()
    expected_hash = WEIGHTS_BY_MODEL[args.backbone]
    if sha256(state).hexdigest() != expected_hash:
        raise ValueError(f"Expected official {args.backbone} weights: {expected_hash}")
    from io import BytesIO
    official = torch.load(BytesIO(state), map_location="cpu", weights_only=True)
    if args.backbone == "deit_tiny":
        official = official["model"]
    encoder = PatchEncoder(args.backbone, norm_mode=args.norm_mode).eval().requires_grad_(False).to(args.device)
    encoder.load_state_dict({name: official[name] for name in encoder.state_dict()}, strict=True)
    folders = sorted(args.data.glob("*/train/good"))
    if not folders:
        raise ValueError("Missing */train/good beneath the data root")
    generator = torch.Generator().manual_seed(42)
    all_samples, counts = [], {}
    start = time.perf_counter()
    for folder in folders:
        samples = []
        paths = sorted(folder.glob("*.png"))
        if not paths:
            raise ValueError(f"No training PNGs in {folder}")
        for path in paths:
            with Image.open(path) as im:
                tokens, _, _ = encoder(im)
            indices = torch.randperm(len(tokens), generator=generator)[:32]
            samples.append(tokens.cpu()[indices])
        pool = torch.cat(samples)
        subset = torch.randperm(len(pool), generator=generator)[:2048]
        all_samples.append(pool[subset])
        counts[folder.parents[1].name] = len(paths)
        print(f"{folder.parents[1].name}: {len(paths)} normal images", flush=True)
    patches = torch.cat(all_samples).to(args.device)
    centers = patches[torch.randperm(len(patches), generator=generator)[:512]].clone()
    for _ in range(6):
        totals = torch.zeros_like(centers)
        for chunk in patches.split(2048):
            nearest = (chunk @ centers.T).argmax(1)
            totals.index_add_(0, nearest, chunk)
        centers = torch.where(totals.norm(dim=1, keepdim=True) > 0, F.normalize(totals, dim=1), centers)
    checkpoint = dict(version=2, backbone=args.backbone, encoder=encoder.cpu().state_dict(), centers=centers.cpu(),
                      weights_sha256=expected_hash, normal_images=counts, norm_mode=args.norm_mode)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with args.model.open("xb") as f:
        torch.save(checkpoint, f)
    print(json.dumps(dict(images=sum(counts.values()), classes=len(counts), prototypes=len(centers),
                          elapsed_s=round(time.perf_counter() - start, 2))))


class Detector:
    def __init__(self, model_path, device, *, fp16=False):
        if fp16 and torch.device(device).type != "cuda":
            raise ValueError("FP16 inference requires a CUDA device")
        self.fp16 = fp16
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        backbone = "deit_tiny" if ckpt["version"] == 1 else ckpt["backbone"]
        if ckpt["version"] not in (1, 2) or ckpt["weights_sha256"] != WEIGHTS_BY_MODEL[backbone]:
            raise ValueError("Unexpected checkpoint format or encoder provenance")
        self.encoder = PatchEncoder(backbone, norm_mode=ckpt.get("norm_mode", "all")).eval().requires_grad_(False).to(device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.centers = ckpt["centers"].to(device)

    @torch.inference_mode()
    def predict(self, image, *, phase_end=None):
        if self.fp16:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                return self._predict(image, phase_end=phase_end)
        return self._predict(image, phase_end=phase_end)

    def _predict(self, image, *, phase_end):
        features, (gh, gw), (rh, rw) = self.encoder(image, phase_end=phase_end)
        values = ((1 - (features @ self.centers.T).amax(1)) / 2).clamp(0, 1)
        field = F.interpolate(values.reshape(1, 1, gh, gw), (gh * self.encoder.patch_size, gw * self.encoder.patch_size), mode="bilinear", align_corners=False)
        field = field[:, :, :rh, :rw]
        score = field.flatten().topk(max(1, field.numel() // 100)).values.mean().item()
        if phase_end is not None:
            phase_end("forward_and_score_ms")
        restored = F.interpolate(field, (image.height, image.width), mode="bilinear", align_corners=False)
        result = restored[0, 0].float().cpu().numpy()
        if phase_end is not None:
            phase_end("restore_and_copy_ms")
        return score, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="action", required=True)
    train = cmds.add_parser("fit")
    train.add_argument("--backbone", choices=WEIGHTS_BY_MODEL, default="deit_tiny")
    train.add_argument("--norm-mode", choices=("all", "final"), default="all")
    train.add_argument("--deterministic-fit", action="store_true", help="Require deterministic fitting operators")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--weights", type=Path, required=True)
    predict = cmds.add_parser("predict")
    predict.add_argument("--fp16", action="store_true")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--map", type=Path, required=True)
    for cmd in (train, predict):
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        cmd.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.action == "fit":
        if args.deterministic_fit:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
        fit(args)
    else:
        model = Detector(args.model, args.device, fp16=args.fp16)
        with Image.open(args.image) as image:
            score, heatmap = model.predict(image)
        args.map.parent.mkdir(parents=True, exist_ok=True)
        with args.map.open("xb") as f:
            np.save(f, heatmap, allow_pickle=False)
        print(json.dumps(dict(anomaly_score=score, anomaly_map=str(args.map))))


if __name__ == "__main__":
    main()
