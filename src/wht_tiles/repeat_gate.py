"""Precommitted extra stability control. Never looks at holdout labels or metrics."""
from pathlib import Path
from hashlib import sha256
import json


def choose(repeat):
    # Replicate-vote gate. If neither pool produces a repeatable result, use wCoat.
    n=len(repeat["replicates"])
    for name in ("stable","core"):
        if n and 5*repeat["matches"][name]>=3*n:
            return name
    return "wcoat"


def record(folder):
    folder=Path(folder)
    assert not (folder/"frozen.json").exists() and not (folder/"holdout").exists()
    state=dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),
               completed=sorted(p.stem for p in (folder/"development").glob("*.json")),
               condition="stable if agreement>=60%, else core if agreement>=60%, else original wCoat")
    with (folder/"gate_plan.json").open("x",encoding="utf8") as f:
        json.dump(state,f,indent=2)
    print(state)


if __name__=="__main__":
    record(Path.cwd())
