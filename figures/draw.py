"""Publication figures from full-precision reader tables. No optimization."""

from pathlib import Path
import argparse, csv, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BLUE = "#27627D"
ORANGE = "#A4542D"
GRAY = "#606469"
LIGHT = "#DEE1E3"
LAYOUT = []
RASTER_DPI = 1200
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "climate-biodiversity",
        "savefig.facecolor": "white",
    }
)


def read(n):
    with (DATA / n).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def finish(fig,out,name):
    fig.savefig(out/("ERE_"+name+".pdf"),bbox_inches="tight",pad_inches=0.045,metadata={k:None for k in ("Creator","Producer","CreationDate")})
    plt.close(fig)

def main(out, data=ROOT / "data", dpi=600):
    global DATA, RASTER_DPI
    DATA = Path(data)
    if dpi <= 0:
        raise ValueError("Raster resolution must be positive")
    RASTER_DPI = int(dpi)
    out = Path(out)
    LAYOUT.clear()
    out.mkdir(exist_ok=True, parents=True)
    extension = json.loads(
        (DATA / "price_groups/price_group_verification.json").read_text()
    )
    ceiling = json.loads(
        (DATA / "price_groups/climate_ceiling_certificate.json").read_text()
    )
    common = float(extension["primary_common_climate_coefficient"])
    cutoff = float(ceiling["climate_cutoff"])
    frontier = read("price_groups/price_group_frontier.csv")
    scope = [r for r in read("scope.csv") if r["included"] == "True"]
    regs = read("price_regions.csv")
    fig = plt.figure(figsize=(174 / 25.4, 5.1))
    gs = fig.add_gridspec(
        1, 2, left=0.145, right=0.985, bottom=0.18, top=0.82, wspace=0.56
    )
    for pi, group in enumerate(["CEE-11", "Other 12"]):
        ax = fig.add_subplot(gs[pi])
        rr = sorted(
            [r for r in scope if r["group"] == group], key=lambda r: r["country"]
        )
        N = len(rr)
        ax.set_title(
            "a  CEE-11" if pi == 0 else "b  Other twelve countries",
            loc="left",
            fontweight="bold",
            fontsize=10,
            pad=13,
        )
        for k, r in enumerate(rr):
            y = 11 - k
            iv = [q for q in regs if q["country"] == r["country"]]
            ax.axhline(y, color="#F0F1F1", lw=0.55, zorder=0)
            if iv:
                for q in iv:
                    a, b = float(q["a"]), float(q["b"])
                    ax.plot(
                        [a, b],
                        [y, y],
                        color=BLUE,
                        lw=2.5,
                        solid_capstyle="butt",
                        zorder=3,
                    )
                    # Endpoint ticks remain visible even for a very short interval.
                    ax.plot(
                        [a, b],
                        [y, y],
                        linestyle="none",
                        marker="|",
                        ms=5,
                        color=BLUE,
                        mew=0.9,
                        zorder=4,
                    )
            else:
                ax.text(
                    0.33,
                    y,
                    "No feasible rate",
                    ha="left",
                    va="center",
                    fontsize=8.2,
                    color=GRAY,
                )
        ax.axvline(common, color=ORANGE, ls=(0, (3, 2)), lw=0.9, zorder=2)
        ax.axvline(cutoff, color=GRAY, ls=(0, (1, 2)), lw=0.9, zorder=2)
        ax.set_yticks([11 - i for i in range(N)], [r["country"] for r in rr])
        ax.set_ylim(-0.7, 11.7)
        ax.set_xlim(-0.06, 5.5)
        ax.set_xticks(range(6))
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=LIGHT, lw=0.5)
        ax.set_axisbelow(True)
    fig.supxlabel(
        "Climate rate (2015 US dollars per C20 unit per year)",
        x=0.56,
        y=0.075,
        fontsize=9,
    )
    handles = [
        Line2D([0], [0], color=BLUE, lw=2.5, label="Climate-only outer interval"),
        Line2D(
            [0],
            [0],
            color=ORANGE,
            lw=0.9,
            ls="--",
            label=f"Common rate of {common:g}",
        ),
        Line2D(
            [0],
            [0],
            color=GRAY,
            lw=0.9,
            ls=":",
            label=f"Belgian restriction on the common rate < {cutoff:g}",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=2,
        frameon=False,
        fontsize=8.4,
        columnspacing=1.8,
        handlelength=2.2,
    )
    finish(fig, out, "Figure_1")

    b = read("breadth.csv")
    fig, ax = plt.subplots(figsize=(174 / 25.4, 2.85))
    fig.subplots_adjust(left=0.16, right=0.966, bottom=0.20, top=0.865)
    for i, r in enumerate(b):
        current = next(
            z
            for z in frontier
            if float(z["ambition"]) == float(r["alpha"])
            and int(z["maximum_climate_coefficients"]) == 1
            and float(z["response_band"]) == 0
        )
        y = 2 - i
        n = int(r["national_B_minimum"])
        lo = int(current["complement_lower_bound"])
        hi = int(current["complement_upper_bound"])
        assert lo==hi and lo-n==16
        ax.plot([n,lo],[y,y],color=LIGHT,lw=1.6,zorder=1)
        ax.plot(lo,y,"s",color=BLUE,ms=6)
        ax.text(lo,y+0.15,str(lo),ha="center",va="bottom",fontsize=9,color=BLUE)
        ax.plot(n,y,"o",color=ORANGE,ms=6)
        ax.text(n,y+0.15,str(n),ha="center",va="bottom",fontsize=9,color=ORANGE)
        ax.text((lo+n)/2,y,f"+{lo-n}",ha="center",va="center",fontsize=9,color="#283C47",bbox=dict(facecolor="white",edgecolor="none",pad=2))
    ax.set_yticks([2, 1, 0], ["0% (baseline)", "2.5%", "5%"])
    ax.set_ylim(-0.58, 2.65)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.grid(axis="x", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel("Countries requiring a biodiversity payment", labelpad=8)
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                color=ORANGE,
                label="National rates",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="none",
                color=BLUE,
                label="One common rate",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.51, 0.995),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        columnspacing=2.0,
        handletextpad=0.7,
    )
    finish(fig, out, "Figure_2")

    primary = sorted(
        [
            r
            for r in frontier
            if float(r["ambition"]) == 0.05 and float(r["response_band"]) == 1e-4
        ],
        key=lambda r: int(r["maximum_climate_coefficients"]),
    )
    if any(r["minimum_identified"] != "True" for r in primary):
        raise ValueError("The primary frontier contains an unresolved interval.")
    xx = np.array([int(r["maximum_climate_coefficients"]) for r in primary])
    kk = np.array([int(r["complement_lower_bound"]) for r in primary])
    counts = xx + kk
    fig, axes = plt.subplots(1, 2, figsize=(174 / 25.4, 3.6))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.22, top=0.80, wspace=0.35)
    for ax, values, title, color, limits in [
        (axes[0], kk, "a  Biodiversity programs", BLUE, (0, 22.5)),
        (axes[1], counts, "b  Total payment rates", ORANGE, (0, 23.5)),
    ]:
        ax.plot(xx, values, "o-", color=color, ms=5.5, lw=1.4)
        for x, y in zip(xx, values):
            ax.annotate(
                str(y),
                (x, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                color=color,
            )
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=12)
        ax.set_xticks(xx)
        ax.set_xlim(0.65, 7.35)
        ax.set_ylim(*limits)
        ax.grid(axis="y", color=LIGHT, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Minimum number of countries", labelpad=8)
    axes[0].set_yticks([0, 4, 8, 12, 16, 20])
    axes[1].set_ylabel("Climate and biodiversity rates", labelpad=8)
    axes[1].set_yticks([0, 5, 10, 15, 20])
    fig.supxlabel("Distinct climate rates", y=0.065, fontsize=9)
    finish(fig, out, "Figure_3")

    e = read("exclusion_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(174 / 25.4, 3.65))
    fig.subplots_adjust(left=0.15, right=0.965, bottom=0.29, top=0.84)
    ax.axhspan(-0.012, 0, color="#F4F4F4", zorder=0)
    ax.axhline(0, color=GRAY, lw=0.8, zorder=1)
    for country, marker, color in [("Finland", "o", ORANGE), ("Sweden", "s", BLUE)]:
        rr = [r for r in e if r["country"] == country]
        xx = np.array([100 * float(r["biodiversity_ambition_fraction"]) for r in rr])
        yy = np.array([float(r["dual_certified_shortfall_lower"]) for r in rr])
        ax.plot(xx, yy, color=color, lw=1.3, label=country, marker=marker, markersize=0)
        for x, y in zip(xx, yy):
            ax.plot(
                x,
                y,
                marker=marker,
                mfc=color if y > 0 else "white",
                mec=color,
                ms=6,
                mew=1.1,
            )
    ax.set_xlim(-0.2, 5.25)
    ax.set_ylim(-0.012, 0.027)
    ax.set_xticks([0, 2.5, 5], ["0% (baseline)", "2.5%", "5%"])
    ax.set_yticks([-0.01, 0, 0.01, 0.02], ["−0.01", "0", "0.01", "0.02"])
    ax.set_ylabel("Normalized lower bound on the shortfall", labelpad=8)
    ax.set_xlabel("Biodiversity target as a share of national headroom", labelpad=8)
    ax.grid(axis="y", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[Line2D([0],[0],color=ORANGE,marker="o",label="Finland"), Line2D([0],[0],color=BLUE,marker="s",label="Sweden")],
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )
    fig.text(
        0.55,
        0.035,
        "Filled points rule out all rate pairs. Open points leave feasibility unresolved.",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color=GRAY,
    )
    finish(fig, out, "Figure_4")

    d = read("dominance_diagnostics.csv")
    fig, ax = plt.subplots(figsize=(174 / 25.4, 2.7))
    fig.subplots_adjust(left=0.15, right=0.92, bottom=0.25, top=0.75)
    for off, base, label, color in [
        (-0.17, "level", "Biodiversity levels", BLUE),
        (0.17, "gain", "Positive biodiversity increments", ORANGE),
    ]:
        vals = [
            100
            * float(
                next(
                    r
                    for r in d
                    if r["country"] == c
                    and r["climate_base"] == "positive"
                    and r["biodiversity_base"] == base
                )["baseline_actions_removed_share"]
            )
            for c in ["Finland", "Sweden"]
        ]
        ys = np.arange(2) + off
        ax.barh(ys, vals, height=0.27, color=color, label=label, zorder=3, hatch="//" if base=="gain" else "", edgecolor="white", linewidth=0.5)
        for y, v in zip(ys, vals):
            ax.text(v + 1.2, y, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks([0, 1], ["Finland", "Sweden"])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Reference actions excluded by dominance (%)", labelpad=7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.06),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    finish(fig, out, "Figure_S1")
from matplotlib.colors import LinearSegmentedColormap
def records(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def save(fig,path):
    finish(fig, path.parent, path.name)

def run(stress,accounts,output,resistance=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)

    LAYOUT.clear()
    plt.rcParams.update({'font.family':'Liberation Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','pdf.fonttype':42})
    names=['free_q1','free_q2','free_q3','free_q4','free_q5','free_q6','free_q7','fixed_q2','secondary_E','secondary_C','secondary_transfer']
    labels=['One rate','Two free rates','Three free rates','Four free rates','Five free rates','Six free rates','Seven free rates','Two fixed groups','Max. E at two rates','Max. C at two rates','Min. transfer at two rates']
    scenarios=['crop_minus10pct','crop_plus10pct','forest_minus10pct','forest_plus10pct','transition_minus10pct','transition_plus10pct','climate_h10','climate_h30']
    xs=['−10%','+10%','−10%','+10%','−10%','+10%','10 yr','30 yr']
    data={(r['architecture'],r['scenario']):int(r['countries_failed']) for r in records(stress) if r['floor_mode']=='recalculated' and float(r['response_band'])==1e-4}
    source=Path(resistance) if resistance else Path(__file__).resolve().parents[1]/'data/resistance/resistance_severity.csv'
    new_policies=['original_cap4','extended_cap3','interval_cap2']
    data.update({(r['policy'],r['scenario']):int(r['failures']) for r in records(source) if r['suite']=='training' and r['policy'] in new_policies})
    names+=new_policies
    labels+=['Cap 4 (119 candidates)','Cap 3 (183 candidates)','Cap 2 (238 candidates)']
    matrix=np.array([[data[(n,s)] for s in scenarios] for n in names])
    assert matrix.shape==(14,8)
    fig,ax=plt.subplots(figsize=(174/25.4,4.35));fig.subplots_adjust(left=.235,right=.992,bottom=.15,top=.99)
    cmap=LinearSegmentedColormap.from_list('failure_count',['#ffffff','#d6e0e5','#5f7c8e','#173c50'])
    ax.pcolormesh(np.arange(len(xs)+1)-.5,np.arange(len(labels)+1)-.5,matrix,cmap=cmap,vmin=0,vmax=14,shading='flat')
    ax.set_ylim(len(labels)-.5,-.5)
    ax.axhline(10.5, color='#33434f',linewidth=.9)
    ax.set_xticks(range(len(xs)),xs);ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(length=0,pad=4)
    ax.tick_params(axis='y',labelsize=8)
    ax.tick_params(axis='x',labelsize=8.5)
    for (i,j),v in np.ndenumerate(matrix):
        rgb = cmap(v / 14)[:3]
        linear = [x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in rgb]
        lum = np.dot(linear,[.2126,.7152,.0722])
        ax.text(j,i,str(v),ha='center',va='center',color='black' if lum>=.179 else 'white',fontsize=9)
    ax.set_xticks(np.arange(-.5,len(xs),1),minor=True);ax.set_yticks(np.arange(-.5,len(labels),1),minor=True)
    ax.grid(which='minor',color='#d9d9d9',linewidth=.45);ax.tick_params(which='minor',length=0)
    for spine in ax.spines.values():spine.set_visible(False)
    for middle,label in zip([.5,2.5,4.5,6.5],['Crop','Forest','Transition cost','Climate horizon']):
        ax.text(middle,-.08,label,transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=8.5)
    ax.set_xlabel('Change in one component at fixed payment rates',labelpad=18,fontsize=9)
    save(fig,out/'Figure_5');plt.close(fig)
    a={r['architecture']:r for r in records(accounts)}
    fig,ax=plt.subplots(figsize=(174/25.4,4.2));fig.subplots_adjust(left=.115,right=.99,bottom=.14,top=.98)
    key=['free_q1','free_q2','fixed_q2','free_q7','secondary_E','secondary_C','secondary_transfer']
    short=['One rate','Two free rates','Two fixed groups','Seven free rates','Max. E at two rates','Max. C at two rates','Min. transfer at two rates']
    offsets=[(-28,-15),(-24,10),(0,-12),(-22,-15),(8,4),(10,-2),(0,11)]
    for name,label,(dx,dy) in zip(key,short,offsets):
        x=float(a[name]['E_canonical'])/1e9;y=float(a[name]['C20_canonical'])/1e9
        secondary=name.startswith('secondary');ax.scatter(x,y,marker='D' if secondary else 'o',s=40,color='#8c4c24' if secondary else '#244c64',zorder=3)
        align = 'center' if name in {'fixed_q2','secondary_transfer'} else ('left' if name in {'secondary_E','secondary_C'} else 'right')
        options = {'arrowprops':{'arrowstyle':'-','color':'#777777','linewidth':.55,'shrinkA':1.5,'shrinkB':4}} if name in {'secondary_E','free_q1','free_q2','fixed_q2'} else {}
        ax.annotate(label,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=8.5,
                    ha=align,va='bottom' if dy>0 else 'top',**options)
    ax.set_xlim(27.1,32.65);ax.set_ylim(40.45,45.25)
    ax.set_xlabel('Canonical land value (billions of 2015 US dollars per year)',fontsize=9);ax.set_ylabel('Canonical C20 (billions of index units)',fontsize=9)
    ax.grid(axis='y',color='#e5e5e5',linewidth=.6)
    save(fig,out/'Figure_S2');plt.close(fig)

if __name__=="__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--data", type=Path, default=ROOT / "data")
    args.add_argument("--output", type=Path, default=ROOT / "runs" / "figures")
    opt = args.parse_args()
    data, target = opt.data, opt.output
    target.mkdir(parents=True, exist_ok=False)
    main(target,data)
    run(data/'component_stress/stress_summary.csv',data/'architecture/architecture_summary.csv',target,data/'resistance/resistance_severity.csv')
