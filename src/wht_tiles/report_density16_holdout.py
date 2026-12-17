"""Verify the locked normal model and both candidates on the same 448 images."""
from report_integrated12 import ROOT,digest,read
from report_refine14_holdout import audit,draw,write_report

RUN = ROOT/"runs/stage6/wht_density16_holdout_v1"
OUT = ROOT/"reports/wht-density16-holdout"
METHODS = ("base","joint","gentle")


def main():
    d,records = audit(RUN,METHODS,63,"density16")
    frozen = read(ROOT/"reports/wht-density16/frozen.json")
    assert METHODS[1:]==(frozen["accuracy"],frozen["conservative"])
    assert d["config"]["model"]==frozen["model"]==digest(RUN.parent/"wht_density16_v1/density.pt")
    assert d["config"]["development"]==digest(RUN.parent/"wht_density16_v1/combined.json")
    old = read(RUN.parent/"wht_refine14_holdout_v1/summary.json")
    for c,r in records.items():
        ref = old["per_class"][c]
        assert r["paths"]==ref["paths"] and r["counts"]["base"]==ref["counts"]["base"]
    write_report(d,records,OUT,METHODS)
    draw(d,records,OUT,METHODS,"正常外观分布与自适应定位")


if __name__=="__main__":
    main()
