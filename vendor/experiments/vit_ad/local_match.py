"""Image retrieval and position-aware patch matching for the frozen DINOv2 encoder."""
from concurrent.futures import ThreadPoolExecutor
import math

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

# Checkpoint 3 uses local matching, 4 adds a second scale, 5 adds the smooth-surface refinement.
GRID_SIDE = 32
FINE_SIDE = 52
FINE_DIM = 384
REFERENCES_PER_PRODUCT = 24
NEIGHBORS = 12
PROJECTION_DIM = 256
POSITION_COST = 0.4


def prepare_rgb(image, side=GRID_SIDE):
    """Use an approximately constant patch count with an aspect ratio up to 4:1."""
    pixels = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    height, width = pixels.shape[:2]
    ratio = min(4.0, max(0.25, width / height))
    gh = round(side / math.sqrt(ratio))
    gw = round(side * math.sqrt(ratio))
    return cv2.resize(pixels, (gw * 14, gh * 14), interpolation=cv2.INTER_AREA)


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def embed(encoder, pixels):
    x = torch.from_numpy(pixels).to(encoder.cls_token.device, torch.float32)
    x = x.permute(0, 3, 1, 2) / 255
    x = (x - encoder.rgb_mean) / encoder.rgb_std
    middle, deep, final = encoder.token_layers(x, (6, 9, 12))
    # Coarse retrieval uses image content only. No filename, product ID or test statistics.
    descriptor = torch.cat((final[:, 0], F.normalize(middle[:, 1:].mean(1), dim=-1),
                            F.normalize(deep[:, 1:].mean(1), dim=-1)), dim=-1)
    patches = torch.cat((deep[:, 1:], final[:, 1:]), dim=-1)
    return F.normalize(descriptor, dim=-1), patches


def coordinates(shape, device):
    axes = [(torch.arange(n, device=device, dtype=torch.float32) + .5) / n - .5 for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 2)


def diverse_examples(descriptors):
    """Start at the medoid and greedily cover normal appearance variations."""
    if len(descriptors) <= REFERENCES_PER_PRODUCT:
        return list(range(len(descriptors)))
    similarity = descriptors @ descriptors.T
    selected = [int(similarity.mean(1).argmax())]
    closest = similarity[selected[0]].clone()
    while len(selected) < REFERENCES_PER_PRODUCT:
        closest[selected] = torch.inf
        index = int(closest.argmin())
        selected.append(index)
        closest = torch.maximum(closest, similarity[index])
    return selected


def training_batches(paths, batch_size, side=GRID_SIDE):
    # Bound the number of decoded images held in memory even for large product folders.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start:start+batch_size]
            pixels = [prepare_rgb(im, side) for im in pool.map(read_rgb, chunk)]
            if all(p.shape == pixels[0].shape for p in pixels):
                yield np.stack(pixels)
            else:
                for p in pixels:
                    yield p[None]


@torch.inference_mode()
def build_bank(encoder, folders, multiscale=False):
    cv2.setNumThreads(1)
    descriptions, tokens, grids, counts = [], [], [], {}
    selected = []
    for folder in folders:
        paths = sorted(folder.glob("*.png"))
        if not paths:
            raise ValueError(f"No training PNGs in {folder}")
        local_desc, local_features, shapes = [], [], []
        for batch in training_batches(paths, 6 if encoder.cls_token.is_cuda else 2):
            desc, patches = embed(encoder, batch)
            local_desc.append(desc.cpu())
            local_features.extend(patches.half().cpu().unbind())
            shapes.extend([(batch.shape[1] // 14, batch.shape[2] // 14)] * len(batch))
        desc = torch.cat(local_desc)
        indices = diverse_examples(desc)
        descriptions.append(desc[indices])
        selected.append([paths[i] for i in indices])
        for i in indices:
            # Clone to release unselected elements of this batch.
            tokens.append(local_features[i].clone())
            grids.append(shapes[i])
        name = folder.parents[1].name
        counts[name] = len(paths)
        print(f"{name}: {len(paths)} normal images, {len(indices)} references", flush=True)

    bank = project_bank(tokens, grids, PROJECTION_DIM, stride=29)
    bank["descriptions"] = torch.cat(descriptions)
    if multiscale:
        # Reuse exactly the same reference order at both scales.
        del tokens, local_features
        bank["fine"], bank["templates"] = build_fine_bank(encoder, selected)
    return bank, counts


def project_bank(tokens, grids, dims, stride):
    # Uncentered PCA preserves cosine geometry and uses training patches only.
    sample = torch.cat([t[::stride] for t in tokens]).double()
    _, vectors = torch.linalg.eigh(sample.T @ sample / len(sample))
    projection = vectors[:, -dims:].flip(1).float().contiguous()
    max_patches = max(len(t) for t in tokens)
    bank = torch.zeros(len(tokens), max_patches, dims + 4, dtype=torch.float16)
    bank[:, :, -1] = -10  # Mask padded rows in the subsequent maximum.
    for i, (t, shape) in enumerate(zip(tokens, grids)):
        xy = coordinates(shape, "cpu")
        row = bank[i, :len(t)]
        row[:, :-4] = F.normalize(t.float() @ projection, dim=-1)
        row[:, -4:-2] = xy * math.sqrt(2 * POSITION_COST)
        row[:, -1] = -POSITION_COST * xy.square().sum(1)
    return dict(projection=projection, references=bank)


def detail_template(pixels):
    height, width = pixels.shape[:2]
    scale = 512 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)


def build_fine_bank(encoder, selected):
    tokens, grids, templates = [], [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for paths in selected:
            for start in range(0, len(paths), 3):
                images = list(pool.map(read_rgb, paths[start:start+3]))
                templates.extend(torch.from_numpy(detail_template(im)) for im in images)
                pixels = [prepare_rgb(im, FINE_SIDE) for im in images]
                # Support folders containing several aspect ratios, without reordering.
                batches = [np.stack(pixels)] if len({p.shape for p in pixels}) == 1 else [p[None] for p in pixels]
                for batch in batches:
                    _, patches = embed(encoder, batch)
                    tokens.extend(patches.half().cpu().unbind())
                    grids.extend([(batch.shape[1] // 14, batch.shape[2] // 14)] * len(batch))
            print(f"Fine references collected: {len(tokens)}", flush=True)
    return project_bank(tokens, grids, FINE_DIM, stride=53), templates


def match_patches(tokens, grid, index, projection, references):
    """Match against each selected image, retaining its nearest patch per query."""
    bank = references.index_select(0, index).float()
    xy = coordinates(grid, tokens.device)
    features = F.normalize(tokens[0] @ projection, dim=-1)
    # The final four coordinates implement the position penalty inside a dot
    # product. The third is reserved for alignment, the fourth also masks padding.
    query = torch.cat((features, xy * math.sqrt(2 * POSITION_COST),
                       torch.zeros_like(xy[:, :1]), torch.ones_like(xy[:, :1])), 1)
    per_image = []
    keys = bank.flatten(0, 1).T
    for part in query.split(768):
        dots = part @ keys
        per_image.append(dots.view(len(part), len(index), -1).amax(-1))
    distances = 1 + POSITION_COST * xy.square().sum(1, keepdim=True) - torch.cat(per_image)
    best = distances.topk(min(3, len(index)), dim=1, largest=False).values
    maps = torch.stack((best[:, 0], best.mean(1))).reshape(2, *grid).mul(.5).clamp_(0, 1)
    return maps.cpu().numpy()


def image_score(robust):
    """Pool the most unusual 0.3% of the interpolated robust patch distances."""
    fine = cv2.resize(robust, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR).ravel()
    n = max(1, int(len(fine) * .003))
    return float(np.partition(fine, -n)[-n:].mean())


def color_weight(image, templates):
    """Reward color differences most where normal appearances agree."""
    height, width = image.shape[:2]
    aligned = [r if r.shape == image.shape else cv2.resize(r, (width, height)) for r in templates]
    normal = np.stack(aligned).astype(np.float32)
    mean = normal.mean(0)
    spread = np.sqrt(((normal - mean) ** 2).mean(axis=(0, 3)))
    error = np.sqrt(((image.astype(np.float32) - mean) ** 2).mean(axis=2))
    evidence = np.clip(error / (spread + 6), 0, 10)
    evidence = cv2.GaussianBlur(evidence, (0, 0), .8)
    return np.sqrt(1 + np.minimum(evidence, 5))


def central_contrast(template):
    gray = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    return float(gray[h//10:h-h//10, w//10:w-w//10].std())


def refine_smooth_surface(rgb, local, templates):
    """Local chromatic contrast on uniform products, inside the normal surface."""
    h, w = rgb.shape[:2]
    scale = 1024 / max(h, w)
    img = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))),
                     interpolation=cv2.INTER_AREA).astype(np.float32)
    signal = cv2.GaussianBlur(img, (0, 0), 1)
    residual = signal - cv2.blur(signal, (23, 23))
    # Remove intensity changes shared by all three color channels.
    chroma = np.sqrt(((residual - residual.mean(2, keepdims=True)) ** 2).mean(2))
    size = local.shape[1::-1]
    chroma = cv2.resize(chroma, size, interpolation=cv2.INTER_AREA)
    refs = [t if t.shape[1::-1] == size else cv2.resize(t, size) for t in templates]
    gray = cv2.cvtColor(np.stack(refs).astype(np.float32).mean(0), cv2.COLOR_RGB2GRAY)
    hh, ww = gray.shape
    body = gray[hh//10:hh-hh//10, ww//10:ww-ww//10]
    inside = np.uint8(np.abs(gray - np.median(body)) < 4*body.std() + 5)
    inside = cv2.erode(inside, np.ones((13, 13), dtype=np.uint8))
    evidence = np.sqrt(local) * (.05 + chroma * inside)
    return evidence / (1 + evidence)


class LocalMatcher:
    def __init__(self, bank, device):
        self.descriptions = bank["descriptions"].to(device)
        self.projection = bank["projection"].to(device)
        self.references = bank["references"].to(device)
        self.multiscale = "fine" in bank
        if self.multiscale:
            self.fine_projection = bank["fine"]["projection"].to(device)
            self.fine_references = bank["fine"]["references"].to(device)
            self.templates = [t.numpy() for t in bank["templates"]]
            self.contrasts = ([central_contrast(t) for t in self.templates]
                              if bank.get("refine_smooth", False) else None)
            if len(self.descriptions) != len(self.templates) or len(self.templates) != len(self.fine_references):
                raise ValueError("The reference scales must use the same training images")

    @torch.inference_mode()
    def predict(self, encoder, image):
        rgb = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
        height, width = rgb.shape[:2]
        pixels = prepare_rgb(rgb)
        grid = (pixels.shape[0] // 14, pixels.shape[1] // 14)
        desc, tokens = embed(encoder, pixels[None])
        count = min(NEIGHBORS, len(self.descriptions))
        similarity, nearest = (desc @ self.descriptions.T)[0].topk(count)
        local, robust = match_patches(tokens, grid, nearest, self.projection, self.references)
        score = image_score(robust)
        if self.multiscale:
            pixels = prepare_rgb(rgb, FINE_SIDE)
            grid = (pixels.shape[0] // 14, pixels.shape[1] // 14)
            _, tokens = embed(encoder, pixels[None])
            fine, fine_robust = match_patches(tokens, grid, nearest, self.fine_projection, self.fine_references)
            # Keep global appearance and both scales in the image-level decision.
            novelty = 1 - float(similarity[:3].mean())
            score = (.5 * score + .5 * image_score(fine_robust) + .2 * novelty) / 1.4
            detail = detail_template(rgb)
            size = detail.shape[1::-1]
            indices = nearest[:6].tolist()
            normal = [self.templates[i] for i in indices]
            combined = np.sqrt(cv2.resize(local, size) * cv2.resize(fine, size))
            local = (combined * color_weight(detail, normal)).clip(0, 1)
            # Fixed decision from the retrieved NORMAL templates. Never query the product label.
            if self.contrasts is not None and np.mean([self.contrasts[i] for i in indices]) < 8:
                local = refine_smooth_surface(rgb, local, normal)
        field = cv2.resize(local, (width, height), interpolation=cv2.INTER_LINEAR)
        return float(np.clip(score, 0, 1)), field
