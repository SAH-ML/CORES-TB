import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"axes.linewidth":1.1,
                     "svg.fonttype":"none","pdf.fonttype":42})
LBLUE="#9ecae1"; RED="#c0392b"; ORANGE="#e08a1e"; BLUE="#2878b5"; GREY="#444444"; TWOCOL="#2c7fb8"
import os; os.makedirs("outfigs",exist_ok=True)

# ---------- Figure 1: triage raw vs adjusted + baseline, with CIs ----------
T=json.load(open("results/triage_within_exact.json"))
order=["Newly15","Sweeney3","RISK6","RISK11","Asif4"]; disp=["Our panel","Sweeney3","RISK6","RISK11","Four-gene"]
raw=[T[k]["raw_auroc"] for k in order]; rawci=[T[k]["raw_auroc_ci"] for k in order]
adj=[T[k]["adjusted_auroc"] for k in order]; adjci=[T[k]["adjusted_auroc_ci"] for k in order]
base=T["_baseline"]["auroc"]; baseci=T["_baseline"]["auroc_ci"]
x=np.arange(len(order)); w=0.38
def err(vals,cis): return np.array([[v-c[0] for v,c in zip(vals,cis)],[c[1]-v for v,c in zip(vals,cis)]])
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
fig,ax=plt.subplots(figsize=(8.0,5.2))
ax.bar(x-w/2,raw,w,yerr=err(raw,rawci),capsize=3,color=LBLUE,edgecolor="black",linewidth=1,error_kw=dict(lw=1,ecolor=GREY))
ax.bar(x+w/2,adj,w,yerr=err(adj,adjci),capsize=3,color=RED,edgecolor="black",linewidth=1,error_kw=dict(lw=1,ecolor=GREY))
ax.axhspan(baseci[0],baseci[1],color="grey",alpha=0.12,zorder=0)
ax.axhline(base,ls="--",color="black",lw=1.3,zorder=1)
ax.axhline(0.5,ls=":",color="grey",lw=1.1,zorder=0)
ax.set_xticks(x); ax.set_xticklabels(disp); ax.set_ylim(0.0,1.0)
ax.set_ylabel("AUROC (active TB vs other disease)")
handles=[Patch(facecolor=LBLUE,edgecolor="black",label="Raw within-cohort"),
         Patch(facecolor=RED,edgecolor="black",label="Confounder-adjusted"),
         Line2D([0],[0],ls="--",color="black",lw=1.3,label=f"Confounder baseline ({base:.2f})"),
         Line2D([0],[0],ls=":",color="grey",lw=1.1,label="Chance (0.50)")]
ax.legend(handles=handles,loc="lower center",bbox_to_anchor=(0.5,1.01),ncol=2,frameon=False,fontsize=11,handlelength=1.8,columnspacing=1.8)
ax.spines[["top","right"]].set_visible(False)
plt.subplots_adjust(top=0.86)
plt.savefig("outfigs/Figure1.png",dpi=600,bbox_inches="tight"); plt.close()

# ---------- Figure 2: progression beyond-composition gain + CIs, incl two-gene ----------
P=json.load(open("results/progression_vs_contact_ext_fairbench.json"))
order2=["Clean5","TwoGene_ANKRD22_GBP5","RISK6","RISK11","Sweeney3","Asif4"]
disp2=["Our panel\n(5 genes)","Two-gene\n(ANKRD22, GBP5)","RISK6","RISK11","Sweeney3","Four-gene"]
gains=[P[k]["incremental_gain"] for k in order2]; cis=[P[k]["gain_ci95"] for k in order2]
cols=[RED,TWOCOL,"#7f7f7f","#7f7f7f","#7f7f7f","#7f7f7f"]
x=np.arange(len(order2))
fig,ax=plt.subplots(figsize=(7.8,4.6))
ax.bar(x,gains,0.62,yerr=err(gains,cis),capsize=3.5,color=cols,edgecolor="black",linewidth=1,error_kw=dict(lw=1.1,ecolor=GREY))
ax.axhline(0,color="black",lw=1)
for xi,g,c in zip(x,gains,cis):
    ax.text(xi,c[1]+0.004,f"{g:+.3f}",ha="center",va="bottom",fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(disp2,fontsize=10.5)
ax.set_ylabel("AUROC gain beyond cell-composition baseline")
ax.set_ylim(-0.02,0.12); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("outfigs/Figure2.png",dpi=600,bbox_inches="tight"); plt.close()
print("wrote Figure1.png, Figure2.png")
for k in order2: print(f"  {k}: gain {P[k]['incremental_gain']:+.3f} CI {[round(x,3) for x in P[k]['gain_ci95']]}")
