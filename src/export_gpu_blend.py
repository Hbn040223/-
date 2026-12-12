"""Export the 43.19% model once per encoder, with class-local banks and scoring parameters."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import torch


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stage6"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = args.root / "unified_dino_expanded_r3"
    banks = args.root / "dino_layers_v1"
    frozen = read(banks / "frozen.json")
    original = read(source / "summary.json")
    report = read(Path("reports/dino-local-study/blend.json"))
    if (digest(source / "summary.json") != report["config"]["previous_sha256"]
            or digest(banks / "frozen.json") != report["config"]["selection_sha256"]):
        raise ValueError("Inconsistent reports")
    encoders, products = {}, {}
    for cat, row in original["categories"].items():
        ckpt = source / cat / "input/model/output.bin"
        if digest(ckpt) != row["checkpoint_sha256"]:
            raise ValueError(cat)
        state = torch.load(ckpt, weights_only=True, map_location="cpu")
        for k, v in list(state["state_dict"].items()):
            if k.startswith(("encoder.", "localizer.encoder.")):
                if k in encoders and not torch.equal(encoders[k], v):
                    raise ValueError("Non-shared encoder " + cat)
                encoders[k] = state["state_dict"].pop(k)
        if cat in frozen["categories"]:
            bank = banks / (cat + "_336_pair.pt")
            if digest(bank) != frozen["categories"][cat]["banks"]["336_pair"]:
                raise ValueError("Wrong tile bank")
            state["extra"] = torch.load(bank, weights_only=True, map_location="cpu")
        products[cat] = state
    assert len(products) == 29 and sum("extra" in x for x in products.values()) == 14
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as f:
        torch.save(dict(encoders=encoders, products=products, split=original["split_sha256"]), f)
    print(args.out, args.out.stat().st_size, digest(args.out))


if __name__ == "__main__":
    main()
