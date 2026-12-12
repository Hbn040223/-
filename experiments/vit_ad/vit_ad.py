"""Frozen transformer features with shared prototypes or local reference matching."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

WEIGHTS_HASH = "a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97"
DINO_HASH = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
WEIGHTS_BY_MODEL = {"deit_tiny": WEIGHTS_HASH, "dinov2_small": DINO_HASH}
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
    def __init__(self, backbone="deit_tiny"):
        super().__init__()
        if backbone not in WEIGHTS_BY_MODEL:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.dino = backbone == "dinov2_small"
        width, self.patch_size, self.pos_side, self.taps = (
            (384, 14, 37, (6, 12)) if self.dino else (192, 16, 14, (3, 6)))
        self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, width, self.patch_size, self.patch_size)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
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
            # The original non-register DINOv2 checkpoint uses a 0.1 interpolation offset.
            factors = ((gh + 0.1) / self.pos_side, (gw + 0.1) / self.pos_side)
            return F.interpolate(field, scale_factor=factors, mode="bicubic", align_corners=False)
        return F.interpolate(field, (gh, gw), mode="bicubic", align_corners=False)

    def forward(self, image):
        image = image.convert("RGB")
        w, h = image.size
        scale = LONG_EDGE / max(w, h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        pixels = np.array(image.resize((rw, rh), RESAMPLE))
        x = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(self.cls_token.device, torch.float32) / 255
        x = F.pad((x - self.rgb_mean) / self.rgb_std, (0, -rw % self.patch_size, 0, -rh % self.patch_size), mode="replicate")
        layers = self.token_layers(x, self.taps)
        features = [layer[0, 1:] for layer in layers]
        grid = (x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size)
        return F.normalize(torch.cat(features, dim=-1), dim=-1), grid, (rh, rw)

    def token_layers(self, x, taps):
        """Return normalized class and patch tokens for a batch of aligned RGB tensors."""
        patches = self.patch_embed.proj(x)
        gh, gw = patches.shape[-2:]
        position = self.positional_grid(gh, gw)
        x = torch.cat(((self.cls_token + self.pos_embed[:, :1]).expand(len(x), -1, -1),
                       (patches + position).flatten(2).transpose(1, 2)), 1)
        features = []
        for index, block in enumerate(self.blocks, 1):
            x = block(x)
            if index in taps:
                features.append(F.normalize(self.norm(x), dim=-1))
        return features


@torch.inference_mode()
def fit(args):
    if args.model.exists():
        raise FileExistsError(f"Choose a new model path: {args.model}")
    state = args.weights.read_bytes()
    expected_hash = WEIGHTS_BY_MODEL[args.backbone]
    if sha256(state).hexdigest() != expected_hash:
        raise ValueError(f"Expected official {args.backbone} weights: {expected_hash}")
    from io import BytesIO
    official = torch.load(BytesIO(state), map_location="cpu", weights_only=True)
    if args.backbone == "deit_tiny":
        official = official["model"]
    encoder = PatchEncoder(args.backbone).eval().requires_grad_(False).to(args.device)
    encoder.load_state_dict({name: official[name] for name in encoder.state_dict()}, strict=True)
    folders = sorted(args.data.glob("*/train/good"))
    if not folders:
        raise ValueError("Missing */train/good beneath the data root")
    start = time.perf_counter()
    if args.method != "centers":
        from local_match import build_bank
        bank, counts = build_bank(encoder, folders, multiscale=args.method != "local")
        version = {"local": 3, "multiscale-base": 4, "multiscale": 5}[args.method]
        if version == 5:
            bank["refine_smooth"] = True
        payload = dict(version=version, bank=bank)
    else:
        centers, counts = fit_centers(encoder, folders, args.device)
        payload = dict(version=2, centers=centers)
    checkpoint = dict(backbone=args.backbone, encoder=encoder.cpu().state_dict(),
                      weights_sha256=expected_hash, normal_images=counts, **payload)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with args.model.open("xb") as f:
        torch.save(checkpoint, f)
    print(json.dumps(dict(images=sum(counts.values()), classes=len(counts), method=args.method,
                          elapsed_s=round(time.perf_counter() - start, 2))))


def fit_centers(encoder, folders, device):
    generator = torch.Generator().manual_seed(42)
    all_samples, counts = [], {}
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
    patches = torch.cat(all_samples).to(device)
    centers = patches[torch.randperm(len(patches), generator=generator)[:512]].clone()
    for _ in range(6):
        totals = torch.zeros_like(centers)
        for chunk in patches.split(2048):
            nearest = (chunk @ centers.T).argmax(1)
            totals.index_add_(0, nearest, chunk)
        centers = torch.where(totals.norm(dim=1, keepdim=True) > 0, F.normalize(totals, dim=1), centers)
    return centers.cpu(), counts


class Detector:
    def __init__(self, model_path, device):
        # Keep large, read-only reference banks file-backed on CPU.
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True, mmap=True)
        backbone = "deit_tiny" if ckpt["version"] == 1 else ckpt["backbone"]
        if ckpt["version"] not in (1, 2, 3, 4, 5) or ckpt["weights_sha256"] != WEIGHTS_BY_MODEL[backbone]:
            raise ValueError("Unexpected checkpoint format or encoder provenance")
        self.encoder = PatchEncoder(backbone).eval().requires_grad_(False).to(device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.matcher = None
        if ckpt["version"] in (3, 4, 5):
            from local_match import LocalMatcher
            if backbone != "dinov2_small" or ("fine" in ckpt["bank"]) != (ckpt["version"] >= 4):
                raise ValueError("Unexpected local matching checkpoint")
            if (ckpt["version"] == 5) != ckpt["bank"].get("refine_smooth", False):
                raise ValueError("Unexpected smooth-surface setting for this checkpoint")
            self.matcher = LocalMatcher(ckpt["bank"], device)
        else:
            self.centers = ckpt["centers"].to(device)

    @torch.inference_mode()
    def predict(self, image):
        if self.matcher is not None:
            return self.matcher.predict(self.encoder, image)
        features, (gh, gw), (rh, rw) = self.encoder(image)
        values = ((1 - (features @ self.centers.T).amax(1)) / 2).clamp(0, 1)
        field = F.interpolate(values.reshape(1, 1, gh, gw), (gh * self.encoder.patch_size, gw * self.encoder.patch_size), mode="bilinear", align_corners=False)
        field = field[:, :, :rh, :rw]
        score = field.flatten().topk(max(1, field.numel() // 100)).values.mean().item()
        restored = F.interpolate(field, (image.height, image.width), mode="bilinear", align_corners=False)
        return score, restored[0, 0].cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="action", required=True)
    train = cmds.add_parser("fit")
    train.add_argument("--method", choices=("centers", "local", "multiscale-base", "multiscale"), default="centers")
    train.add_argument("--backbone", choices=WEIGHTS_BY_MODEL, default="deit_tiny")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--weights", type=Path, required=True)
    predict = cmds.add_parser("predict")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--map", type=Path, required=True)
    for cmd in (train, predict):
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        cmd.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.action == "fit":
        if args.method != "centers" and args.backbone != "dinov2_small":
            p.error("Local and multiscale matching require --backbone dinov2_small")
        fit(args)
    else:
        model = Detector(args.model, args.device)
        with Image.open(args.image) as image:
            score, heatmap = model.predict(image)
        args.map.parent.mkdir(parents=True, exist_ok=True)
        with args.map.open("xb") as f:
            np.save(f, heatmap, allow_pickle=False)
        print(json.dumps(dict(anomaly_score=score, anomaly_map=str(args.map))))


if __name__ == "__main__":
    main()
