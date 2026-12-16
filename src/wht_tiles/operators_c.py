"""Optional per-image CPU and GPU operators. Keep baseline dispatch unchanged."""
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import fast_c
from tile_bank import SIDE, tile_boxes


class Operators:
    def __init__(self, pool, mode):
        self.pool = pool
        self.mode = mode
        self.small = None
        self.pending_tiles = None
        self.pending_small = None

    def embed(self, encoder, pixels):
        import local_match as lm
        if self.mode != 'fp16':
            return lm.embed(encoder, pixels)
        with torch.autocast('cuda', dtype=torch.float16):
            desc, tokens = lm.embed(encoder, pixels)
        return desc.float(), tokens.float()

    def tiles(self, rgb):
        import local_match as lm
        if self.pending_tiles:
            return np.stack([x.result() for x in self.pending_tiles])
        def crop(box):
            y,x,Y,X = box
            return lm.prepare_rgb(rgb[y:Y,x:X], SIDE)
        return np.stack(list(self.pool.map(crop, tile_boxes(*rgb.shape[:2]))))

    def color(self, image, templates):
        if self.mode in ('triton', 'pipeline'):
            from color_c import weight
            return weight(image, templates)
        h,w = image.shape[:2]
        aligned = [r if r.shape==image.shape else cv2.resize(r,(w,h)) for r in templates]
        def stripe(rows):
            normal = np.stack([r[rows] for r in aligned]).astype(np.float32)
            mean = normal.mean(0)
            spread = np.sqrt(((normal-mean)**2).mean(axis=(0,3)))
            error = np.sqrt(((image[rows].astype(np.float32)-mean)**2).mean(axis=2))
            return np.clip(error/(spread+6),0,10)
        evidence = np.concatenate(list(self.pool.map(stripe,[slice(i,i+64) for i in range(0,h,64)])))
        evidence = cv2.GaussianBlur(evidence,(0,0),.8)
        return np.sqrt(1+np.minimum(evidence,5))

    @staticmethod
    def resize_small(rgb):
        # Same 1024px float input as dark_signal. Keep it only for this prediction.
        h, w = rgb.shape[:2]
        scale = 1024 / max(h, w)
        img = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))),
                         interpolation=cv2.INTER_AREA).astype(np.float32)
        return img

    def smooth(self, rgb, local, templates):
        img = self.pending_small.result() if self.pending_small else self.resize_small(rgb)
        self.small = img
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


class Candidate:
    def __init__(self, runtime, mode='exact', workers=4):
        if mode not in ('exact','triton','fp16','pipeline'):
            raise ValueError(mode)
        self.runtime = runtime
        self.mode = mode
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def predict(self, image, fast=True):
        rt = self.runtime
        if not fast:
            return rt.predict(image, False)
        return fast_c.predict(rt, image, rt.recipe, rt.templates, Operators(self.pool,self.mode))

    def close(self):
        self.pool.shutdown()
