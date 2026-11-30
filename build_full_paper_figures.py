
"""Regenerate the full manuscript's figures and result tables using frozen evidence."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from audit_and_plot import audit

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "evidence" / "results_v2"
DATA = ROOT / "mamba_data"
RATE = r"$\mathrm{yd^3/day}$"
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})

CROSS = [
    ("LSTM", "C1_new_LSTM_ZI_MoE_5seed", "C1_new_v2_RevIN_LSTM_ZI_MoE"),
    ("Transformer", "C2_new_Transformer_ZI_MoE_5seed", "C2_new_v2_RevIN_Transformer_ZI_MoE"),
    ("PatchTST", "C3_new_PatchTST_ZI_MoE_5seed", "C3_new_v2_RevIN_PatchTST_ZI_MoE"),
    ("PatchMamba", "A20_PatchMamba_ZI_MoE", "A22_AdaPatchMamba_ZI_MoE"),
]
EVOLUTION = [
    ("Mamba", "M7_Mamba"), ("Mamba + ZI", "A2_Mamba_ZI"),
    ("Mamba + ZI + MoE", "A14_5SEEDS_MoEMamba_ZI"),
    ("PatchMamba + ZI + MoE", "A20_PatchMamba_ZI_MoE"),
    ("AdaPatchMamba", "A22_AdaPatchMamba_ZI_MoE"),
]
SWEEP = ["A10_K2_MoEMamba_ZI", "A10_MoEMamba_ZI", "A13_K4_MoEMamba_ZI", "A13_K5_MoEMamba_ZI"]
TESTS = [
    ("Transformer + IN + ZI + MoE", CROSS[1][2]),
    ("LSTM + IN + ZI + MoE", CROSS[0][2]),
    ("PatchTST + ZI + MoE", CROSS[2][1]),
    ("Bi-PatchMamba + ZI + MoE", "A21_BiPatchMamba_ZI_MoE"),
    ("PatchMamba + ZI + MoE", CROSS[3][1]),
    ("Mamba + ZI + MoE", EVOLUTION[2][1]),
    ("Mamba", "M7_Mamba"),
]


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8-sig"))


def save(fig, out, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def architecture(out):
    fig, ax = plt.subplots(figsize=(9.6, 4.05))
    ax.set(xlim=(0, 12), ylim=(0, 9))
    ax.axis("off")
    boxes = {
        "env": (1.8, 8.05, "Daily environmental\ninputs + mask", "#e1edf4"),
        "norm": (1.8, 6.62, "Masked instance\nnormalization", "#e1edf4"),
        "patch": (1.8, 5.18, "Conv1D patches\nlength 8, stride 4", "#e1edf4"),
        "unit": (6, 8.05, "Spatial unit ID", "#f3eadd"),
        "gate": (6, 6.62, "Softmax gate\nsignature initialization", "#f3eadd"),
        "expert": (6, 5.18, "Three Mamba experts\nweighted token sum", "#dceee8"),
        "static": (10.2, 8.05, "Antecedent and geometry\nfeatures (19)", "#f3eadd"),
        "pool": (6, 3.77, "Masked pooling\n+ static FiLM", "#dceee8"),
        "fuse": (6, 2.34, "Fusion with static\nand unit embeddings", "#dceee8"),
        "a": (2.62, 2.34, "Regression head", "#f4e1de"),
        "b": (9.38, 2.34, "Zero-occurrence head", "#f4e1de"),
        "out": (6, 0.55, "Hybrid prediction in log space, then inverse transform\nIntersurvey mean shoaling rate (" + RATE + ")", "#f4e1de"),
    }
    for x,y,label,color in boxes.values():
        ax.text(x,y,label,ha="center",va="center",fontsize=10,
                bbox=dict(boxstyle="round,pad=0.52",facecolor=color,edgecolor="#49616b",linewidth=.8))
    def arrow(x,y,xx,yy):
        ax.annotate("",(xx,yy),(x,y),arrowprops={"arrowstyle":"->","color":"#485d67","lw":1.05})
    for a,b in [("env","norm"),("norm","patch"),("unit","gate"),("gate","expert"),
                ("expert","pool"),("pool","fuse")]:
        x,y,*_=boxes[a];xx,yy,*_=boxes[b]
        arrow(x,y-.48,xx,yy+.48)
    arrow(2.96,5.18,4.65,5.18)
    arrow(4.65,2.34,3.65,2.34)
    arrow(7.35,2.34,8.14,2.34)
    arrow(9.92,7.60,7.03,4.14)
    arrow(10.85,7.58,6.98,2.83)
    arrow(2.95,2.04,4.91,.97)
    arrow(9.05,2.04,7.09,.97)
    save(fig,out,"fig_oe_architecture")


def study_area(out, coordinates):
    fig, ax = plt.subplots(figsize=(8.9,3.8), layout="constrained")
    reach = coordinates.groupby("reach_id")[["lon","lat"]].median().reset_index()
    n = reach.reach_id.str.rsplit("_",n=1).str[-1].astype(int)
    ax.scatter(coordinates.lon,coordinates.lat,s=13,color="#67a4ad",alpha=.65,label="Reach-quarter reference point")
    ax.scatter(reach.lon,reach.lat,s=20,color="#194e68",label="Reach median")
    for row,number in zip(reach.itertuples(),n):
        if number in {1,5,10,15,20,23,26}:
            ax.annotate(f"R{number}",(row.lon,row.lat),xytext=(4,5),textcoords="offset points",fontsize=8)
    ax.set(xlabel="Longitude (°)",ylabel="Latitude (°)")
    ax.set_aspect(1/np.cos(np.deg2rad(coordinates.lat.mean())))
    ax.grid(alpha=.23)
    ax.legend(loc="best",frameon=False,fontsize=8)
    save(fig,out,"fig_oe_savannah")


def response_projection(meta, train_rows, rates):
    """Apply the training's time mask and construct the 13 response descriptors."""
    x=np.load(DATA/"X_env.npy",mmap_mode="r")
    missing=np.load(DATA/"M_env.npy",mmap_mode="r")
    values={}
    for row in train_rows:
        valid=np.any(missing[row]==0,axis=1)
        if valid.any():
            key=meta.r_q_name.iloc[row]
            values.setdefault(key,[]).append((x[row,valid].mean(0),rates[row]))
    keys=sorted(meta.r_q_name.unique())
    signatures=[]
    for key in keys:
        items=values.get(key,[])
        if len(items)<5:
            signatures.append(np.zeros(13))
            continue
        env=np.stack([a for a,_ in items])
        y=np.array([b for _,b in items])
        corr=np.zeros(11)
        if np.std(y)>0:
            for i in range(11):
                if env[:,i].std()>1e-6:
                    corr[i]=spearmanr(env[:,i],y).statistic
        signatures.append(np.r_[np.nan_to_num(corr),np.log1p(y.mean()),np.log1p(y.std())])
    sig=np.asarray(signatures)
    standard=(sig-sig.mean(0))/(sig.std(0)+1e-6)
    u,sv,_=np.linalg.svd(standard,full_matrices=False)
    return u[:,:2]*sv[:2]


def features(out, rates, days, coordinates, weights):
    fig, axes = plt.subplots(2,2,figsize=(8.8,5.25),layout="constrained")
    a,b,c,d=axes.flat
    pos=rates[rates>0]
    a.hist(pos,bins=np.geomspace(pos.min(),pos.max(),36),color="#256487")
    a.set(xscale="log",yscale="log",xlabel=f"Positive rate ({RATE})",ylabel="Records",title="(a) Positive rates")
    b.hist(np.log1p(rates),bins=42,color="#256487")
    b.set(xlabel="Log-transformed rate",ylabel="Records",title=f"(b) All rates ({sum(rates == 0):,} zeros)")
    c.hist(np.minimum(days,90),bins=np.arange(0,96,5),color="#256487")
    c.axvline(np.median(np.minimum(days,90)),color="#a74b37",linestyle="--",lw=1)
    c.set(xlabel="Input sequence length (days)",ylabel="Records",title="(c) Environmental windows")
    primary=weights.argmax(1)
    for k,(color,marker) in enumerate(zip(["#246488","#ad5a40","#427b59"],["o","^","s"])):
        use=primary==k
        d.scatter(*coordinates[use].T,label=f"Expert {k}",s=17,c=color,marker=marker)
    d.set(xlabel="Principal component 1",ylabel="Principal component 2",title="(d) Training response signatures")
    d.legend(loc="best",frameon=False,fontsize=7)
    save(fig,out,"fig_oe_data")


def cross_architecture(out):
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.15),layout="constrained")
    for ax,key,label in zip(axes,["r2","mae_zero"],[r"Change in log-scale $R^2$",f"Change in Zero-MAE ({RATE})"]):
        for idx,(_, before, after) in enumerate(CROSS):
            old={row["seed"]:row[key] for row in read(before)["all_seeds"]}
            new={row["seed"]:row[key] for row in read(after)["all_seeds"]}
            assert set(old)==set(new) and len(old)==5
            paired=[new[s]-old[s] for s in sorted(old)]
            ax.scatter(paired,idx+np.linspace(-.12,.12,5),s=25,color="#4c859e")
            ax.scatter(np.mean(paired),idx,marker="D",s=38,color="#a34d38",zorder=3)
        ax.axvline(0,color="#56646c",linestyle="--",lw=.9)
        ax.set(yticks=range(len(CROSS)),yticklabels=[row[0] for row in CROSS],xlabel=label)
        ax.invert_yaxis()
    save(fig,out,"fig_oe_cross_architecture")


def gate(out, weights):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.7,2.55),layout="constrained",gridspec_kw={"width_ratios":[2.4,1]})
    n,k=weights.shape
    im=ax.imshow(weights.T,aspect="auto",vmin=0,vmax=1,cmap="viridis",interpolation="nearest")
    ax.set(xlabel="Spatial unit ID (sorted archive order)",ylabel="Expert ID",yticks=np.arange(k))
    fig.colorbar(im,ax=ax,label="Gate weight")
    counts=np.bincount(weights.argmax(1),minlength=k)
    bars=bx.bar(np.arange(k),counts,color="#347b7b")
    bx.bar_label(bars,padding=2)
    bx.set(xlabel="Expert ID",ylabel="Primary assignments",xticks=np.arange(k),ylim=(0,max(counts)+7))
    save(fig,out,"fig_oe_moe_gate")
    return counts.tolist()


def cases(out, test):
    kept = test[test.delta_days > 3].copy()
    groups=kept.groupby("r_q_name")
    eligible=groups.filter(lambda d: len(d)>=6 and (d.truth>0).sum()>=2 and d.survey_date.nunique()>=6)
    centers=eligible.groupby("r_q_name")["truth"].median().sort_values()
    selected = [centers.index[i] for i in [len(centers)//4,len(centers)//2,3*len(centers)//4]]
    fig,axes=plt.subplots(3,1,figsize=(8.9,6.4),layout="constrained")
    for ax,key,title in zip(axes,selected,["Lower","Middle","Upper"]):
        d=eligible[eligible.r_q_name==key].sort_values("survey_date")
        ax.plot(d.survey_date,d.truth,"o-",color="#256487",ms=3,label="Observed")
        ax.plot(d.survey_date,d.pred,"s--",color="#ae503c",ms=3,label="Estimated")
        ax.set(title=f"{title} unit-median rank: {key} (n={len(d)})",ylabel=RATE)
        loc=mdates.AutoDateLocator(minticks=3,maxticks=6)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes[0].legend(frameon=False,ncol=2)
    axes[-1].set_xlabel("Current survey date")
    save(fig,out,"fig_oe_cases")
    return selected


def statistically_compare():
    a22={i["seed"]:i["r2"] for i in read(EVOLUTION[-1][1])["all_seeds"]}
    output=[]
    for label,name in TESTS:
        other={i["seed"]:i["r2"] for i in read(name)["all_seeds"]}
        ids=sorted(a22.keys()&other.keys())
        delta=np.array([a22[i]-other[i] for i in ids])
        p=wilcoxon(delta,alternative="greater",method="exact").pvalue
        output.append({"name":label,"n":len(ids),"d":float(delta.mean()),"p":float(p)})
    running=0.0
    for rank,index in enumerate(np.argsort([i["p"] for i in output])):
        row=output[index]
        running=max(running,(len(output)-rank)*row["p"])
        row["holm"]=min(running,1.0)
    return output


def costs(test, train_rate):
    ref_rate=float(np.median(train_rate))
    out=[]
    for label,pred in [("Zero-rate reference",np.zeros(len(test))),
                       ("Training-median rate",np.full(len(test),ref_rate)),
                       ("AdaPatchMamba",test.pred.to_numpy())]:
        e=(pred-test.truth.to_numpy())*test.delta_days.to_numpy()
        over=float(np.maximum(e,0).mean())
        under=float(np.maximum(-e,0).mean())
        out.append({"name":label,"over":over,"under":under,
                    "loss":[over+k*under for k in [.5,1,2]]})
    return ref_rate,out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--figures",required=True,type=Path)
    parser.add_argument("--metrics",required=True,type=Path)
    args=parser.parse_args()
    out=args.figures
    out.mkdir(parents=True,exist_ok=True)
    audit(DATA,RESULTS)
    meta=pd.read_csv(DATA/"meta.csv",parse_dates=["survey_date"]).sort_values("idx")
    raw=np.load(DATA/"y_raw.npy")
    lens=np.load(DATA/"L_seq.npy")
    ids=json.loads((DATA/"split_indices.json").read_text())
    test=meta.iloc[[i for i in ids["test"] if lens[i]>0]].copy()
    record=read(EVOLUTION[-1][1])
    test["truth"]=raw[test.idx.to_numpy()]
    test["pred"]=record["test_predictions_raw"]
    pairs=[(n,read(i)["ensemble"],read(j)["ensemble"]) for n,i,j in CROSS]
    ref,cost=costs(test,raw[[i for i in ids["train"] if lens[i]>0]])
    coordinates=pd.read_csv(ROOT/"evidence"/"savannah_reach_quarter_reference.csv")
    assert set(coordinates.r_q_name)==set(meta.r_q_name)
    logits=np.load(ROOT/"evidence"/"a22_seed42_gate_logits.npy",allow_pickle=False)
    weights=np.exp(logits-logits.max(axis=1,keepdims=True))
    weights/=weights.sum(axis=1,keepdims=True)
    assert weights.shape==(86,3)
    architecture(out)
    study_area(out,coordinates)
    projection=response_projection(meta,[i for i in ids["train"] if lens[i]>0],raw)
    features(out,raw[lens>0],meta.delta_days.to_numpy()[lens>0],projection,weights)
    cross_architecture(out)
    counts=gate(out,weights)
    keys=cases(out,test)
    summary={"cross":pairs,"gate_counts":counts,"case_units":keys,"cost_base_rate":ref,"cost":cost,
             "tests":statistically_compare(),"evolution":[[n,len(read(i)["all_seeds"]),read(i)["ensemble"]] for n,i in EVOLUTION],
             "experts":[[k,len(read(i)["all_seeds"]),read(i)["mean"]["r2"],read(i)["ensemble"]] for k,i in zip(range(2,6),SWEEP)]}
    args.metrics.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

