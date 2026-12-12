"""Export a recipe from development only. Validate its source predictions on the server."""
import json
from pathlib import Path
from hashlib import sha256
from statistics import mean

from repeat_gate import choose


def load(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert sha("repeat_gate.py")==load("gate_plan.json")["script"]
    assert Path("gate_plan.json").stat().st_mtime<min(p.stat().st_mtime for p in Path("holdout").glob("*.json"))
    plan=load("frozen.json")
    assert all(sha(p)==d for p,d in plan["config"]["code"].items())
    recipe={}
    for c,digest in plan["dev_records"].items():
        path=Path("development")/(c+".json")
        assert sha(path)==digest
        dev=load(path)
        source=choose(dev["repeat"])
        recipe[c]="baseline" if source=="wcoat" else dev["decision"][source]
    assert len(recipe)==29
    out=Path("recipe.json")
    blob=json.dumps(recipe,sort_keys=True,indent=2).encode()
    if out.exists():
        assert out.read_bytes()==blob
    else:
        out.write_bytes(blob)
    reference=load("gate.json")
    assert recipe==reference["recipe"]
    all_paths=set()
    checked={}
    for c,action in recipe.items():
        row=load(Path("holdout")/(c+".json"))
        prev=load(Path("../wht_tiles_55_v1/trial/holdout")/(c+".json"))
        assert row["selection"]==sha("frozen.json")
        assert row["paths"]==prev["paths"] and row["scores"]==prev["scores"]
        assert row["groups"]==[c]*len(row["paths"])
        assert not all_paths.intersection(row["paths"])
        all_paths.update(row["paths"])
        # Find an equivalent evaluated action independently of the source recorded in gate.json.
        matches=[v for k,v in row["metrics"].items() if all(item[k]==action for item in row["choices"])]
        if action=="baseline":
            matches.append(prev["metrics"]["baseline"])
        assert matches and all(v==reference["per_class"][c] for v in matches)
        checked[c]=matches[0]
        if plan["policies"]["stable"][c]!=action:
            print(c,action,len(row["paths"]),checked[c]["pixel_ap"])
    assert len(all_paths)==448
    macro={k:mean(row[k] for row in checked.values()) for k in checked[c]}
    assert all(abs(v-reference["macro"][k])<1e-12 for k,v in macro.items())
    print("Verified",len(all_paths),len(recipe),macro,"recipe_sha256",sha(out))


if __name__=="__main__":
    main()
