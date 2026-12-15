"""Validate against the same 30-category baseline and summarize six layer variants."""
from plot_multi10 import draw
from report_multi10 import ROOT,report

RUN = ROOT/"runs/stage6/wht_layers11_v1"
OUT = ROOT/"reports/wht-layers11"

if __name__=="__main__":
    report(RUN,OUT,layers=True)
    draw(OUT,layers=True)
