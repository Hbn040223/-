"""Experimental six-template color reduction. Not guaranteed bitwise equivalent."""
import cv2
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(x, refs, out, n, BLOCK:tl.constexpr):
    p = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    active = p<n
    err = tl.full((BLOCK,),0.,tl.float32)
    var = tl.full((BLOCK,),0.,tl.float32)
    for c in tl.static_range(3):
        total = tl.full((BLOCK,),0.,tl.float32)
        for j in tl.static_range(6):
            total += tl.load(refs+(p+j*n)*3+c,active,0).to(tl.float32)
        mean = total/6.
        d = tl.load(x+p*3+c,active,0).to(tl.float32)-mean
        err += d*d
        for j in tl.static_range(6):
            d = tl.load(refs+(p+j*n)*3+c,active,0).to(tl.float32)-mean
            var += d*d
    tl.store(out+p,tl.minimum(10.,tl.sqrt(err/3.)/(tl.sqrt(var/18.)+6.)),active)


def weight(image, templates):
    if len(templates)!=6:
        raise ValueError('expected 6 templates')
    h,w = image.shape[:2]
    refs = np.stack([r if r.shape==image.shape else cv2.resize(r,(w,h)) for r in templates])
    x = torch.as_tensor(np.ascontiguousarray(image), device='cuda')
    bank = torch.as_tensor(refs, device='cuda')
    out = torch.empty((h,w), device='cuda',dtype=torch.float32)
    _reduce[(triton.cdiv(h*w,256),)](x,bank,out,h*w,BLOCK=256)
    evidence = cv2.GaussianBlur(out.cpu().numpy(),(0,0),.8)
    return np.sqrt(1+np.minimum(evidence,5))
