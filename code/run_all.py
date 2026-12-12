import sys; sys.path.insert(0,".")
import importlib.util, numpy as np, json
import extend_fairbench as E
p1=E.p1
X,lab=p1.load("expr_v4.parquet","labels_v4.csv")
X=X.drop(index=[g for g in p1.SEX_GENES if g in X.index])
clean5=["TACSTD2","ANKRD22","COL5A3","CYP26B1","GBP5"]
panels={"Clean5":clean5, "TwoGene_ANKRD22_GBP5":["ANKRD22","GBP5"],
        "RISK6":p1.BENCHMARKS["RISK6"], "RISK11":p1.BENCHMARKS["RISK11"],
        "Sweeney3":p1.BENCHMARKS["Sweeney3"], "Asif4":p1.BENCHMARKS["Asif4"]}
import os; os.makedirs("results",exist_ok=True)
for kind in ["progression_vs_contact","triage"]:
    fb=E.ext_fair(X,lab,kind,panels)
    json.dump(fb,open(f"results/{kind}_ext_fairbench.json","w"),indent=1)
    b=fb["_cells_only_baseline"]
    print(f"\n=== {kind} ===  cells-only baseline AUROC={b['auroc']:.3f}  AUPRC={b['auprc']:.3f}  prevalence={b['prevalence']:.3f}")
    print(f"{'panel':22s} {'raw':>6s} {'comb':>6s} {'gain':>7s} {'CI95':>18s} {'p':>6s} {'rawAUPRC':>9s}")
    for n,v in fb.items():
        if n=="_cells_only_baseline" or "raw_auroc" not in v: continue
        ci=v["gain_ci95"]
        print(f"{n:22s} {v['raw_auroc']:.3f} {v['cells_plus_panel_auroc']:.3f} {v['incremental_gain']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] {v['gain_p_le_0']:.3f} {v['raw_auprc']:.3f}")
