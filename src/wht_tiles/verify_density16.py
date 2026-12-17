"""Cross-check two frozen candidates against the native development cache for each route."""
from pathlib import Path
import cv2
import numpy as np
import torch
from cache_refine14 import prepare
from agreement16 import combine_extra,predict,appearance_vote,evidence,grid


@torch.inference_mode()
def main():
    target,recipe,groups,prev = prepare()
    from tile_bank import setup,read,digest,write,DATA
    from tiled_match import TiledMatcher
    from focus_maps import normal_prints
    from stability_study import load_one
    setup()
    torch.cuda.set_per_process_memory_fraction(.15,0)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert digest(target/"combined.json")=="27f310153720c02fe62e7b89fd0ae185e185e25fc525fa368b76c8a16b9b08e9"
    config = read(target/"combined.json")["config"]
    for name,h in config["code"].items():
        assert digest(target/name)==h
    assert digest(target/"density.pt")==config["model"]
    bank = torch.load(target/"density.pt",map_location="cuda",weights_only=True)
    model = TiledMatcher()
    templates = normal_prints(DATA)
    checks = {}
    for c,rows in groups.items():
        image = load_one(rows[0])
        ref = prev["per_class"][c]
        with np.load(target.parent/"wht_refine14_v1"/"native"/c/"0.npz") as z:
            raw,rgb = z["heat"],z["rgb"]
        low = grid(raw)
        assert np.array_equal(rgb,cv2.resize(np.asarray(image),low.shape[1::-1],interpolation=cv2.INTER_AREA))
        signals = evidence(rgb,bank[ref["routes"][0]])
        vote = appearance_vote(low,rgb)
        values = {}
        for method in ("joint","gentle"):
            expected = combine_extra(raw,signals,low,vote,method)
            score,result = predict(model,image,recipe,templates,bank,method)
            assert result.shape==expected.shape==image.size[::-1]
            error = float(np.abs(result-expected).max())
            diff = abs(score-ref["scores"][0])
            print(c,method,error,diff,flush=True)
            assert error<1e-6 and diff<1e-6
            values[method] = dict(map_error=error,score_error=diff)
        checks[c] = values
    write(target/"verify.json",dict(checks=checks,code=digest(Path(__file__)),model=config["model"],
                                     peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("COMPLETE",len(checks),digest(target/"verify.json"),flush=True)


if __name__=="__main__":
    main()
