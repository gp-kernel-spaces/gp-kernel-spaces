import json,glob,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype":42,"font.family":"serif","font.size":8,"mathtext.fontset":"stix","font.serif":["STIXGeneral"]})
E=["1","1.5","2","3","5"]; ink,sec="#191919","#666666"; fig,ax=plt.subplots(2,3,figsize=(6.3,3.5),sharex=True,sharey="row")
for j,k in enumerate(("positive","signed","groups")):
    for i,n in enumerate((18,36)):
        R=[x for f in glob.glob(f"../results/main_{k}_{n}_*.json") for x in json.load(open(f))]; m=lambda s:np.mean([r[s][1] for r in R]); a=ax[i,j]
        for s in ("CR","CRs","F2"): a.plot(range(5),[m(f"{s}|{e}") for e in E],color="#b5b5b5",lw=1.2,label="other three sets" if s=="CR" else None)
        a.axhline(m("none"),color=ink,lw=1,ls=(0,(4,3)),label="levels independent"); a.axhline(m("true"),color=sec,lw=.8,ls=":",label="true matrix")
        a.plot(range(5),[m(f"HH|{e}") for e in E],color="#257de0",lw=1.8,marker="o",ms=4,mec="white",mew=.6,label="whole elliptope (HH)")
        a.plot(range(5),[m(f"mean|{e}") for e in E],color="#f47230",lw=1.8,marker="s",ms=4,mec="white",mew=.6,label="mean of the four matrices")
        a.set_title(f"{k}, $n={n}$",fontsize=8.5,color=ink); a.grid(axis="y",color="#e6e6e6",lw=.5); a.set_axisbelow(True); a.tick_params(colors=sec,length=2)
        for sp in a.spines: a.spines[sp].set_visible(sp=="bottom"); a.spines[sp].set_color("#b5b5b5")
        a.set_xticks(range(5)); a.set_xticklabels(["1\n(ML)"]+E[1:])
for i in (0,1): ax[i,0].set_ylabel("neg. log pred. density",color=sec)
for j in range(3): ax[1,j].set_xlabel(r"$\eta$",color=sec)
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,ncol=5,loc="lower center",frameon=False,fontsize=7.2,handlelength=1.8,columnspacing=1.2); fig.tight_layout(rect=(0,.06,1,1),w_pad=1.2); fig.savefig("density.pdf"); fig.savefig("density.png",dpi=130)
