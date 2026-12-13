"""Rebuild tile references for the local checkpoint, isolated from archival replay."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT/"vendor/experiments/vit_ad"


def verify_source():
    for name, expected in {
        "local_match.py":"bfd7226123679ddeada537d5de579641fc5f1a09f203d5bc7358bcba88c31f6e",
        "vit_ad.py":"723f2a0efa6bc3aa4448e8167afd8c9e9b349c82a5225e9041f64bfb4d759106",
    }.items():
        body=(VENDOR/name).read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
        if sha256(body).hexdigest()!=expected:
            raise ValueError(f"Expected wht_vit e4f4cea: {name}")
    sys.path.insert(0,str(VENDOR))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    args=p.parse_args()
    import tile_bank
    verify_source()
    bank=args.bank.resolve(strict=True)
    data=args.data.resolve(strict=True)
    os.chdir(bank)
    if any(Path(n).exists() for n in ("tiles.pt","tiles.partial","references.json")):
        raise FileExistsError("Use a fresh bank folder")
    tile_bank.main(rebuilt=bank/"model.pt",data=data)


if __name__=="__main__":
    main()
