"""Figure 3: accuracy against retrieval cost on the confirmation questions (paper style, as Figure 2)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
s = pd.read_csv(src)
s = s[s.scope == "pooled"].set_index("system")

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(11, 6.48), dpi=120)
grey, blue, ink, muted = "#C4C3B5", "#2B6FD6", "#1F1F1F", "#555555"

# label offsets (points) and alignment per system
lab = {
    "Standard RAG": ((10, 0), "left", "center"),
    "Always-decompose + initial": ((0, -14), "center", "top"),
    "Generated verdict": ((4, 12), "left", "bottom"),
    "Calibrated, 1.5B tau": ((10, 0), "left", "center"),
    "Calibrated, 7B-refit tau": ((10, -2), "left", "center"),
    "Abstention": ((-10, 0), "right", "center"),
    "Calibrated OR abstention": ((0, 14), "center", "bottom"),
    "Oracle (reference)": ((10, 0), "left", "center"),
}
names = {"Calibrated, 1.5B tau": "Calibrated, 1.5B τ", "Calibrated, 7B-refit tau": "Calibrated, 7B-refit τ"}
for sysname, (off, ha, va) in lab.items():
    r = s.loc[sysname]
    x, y = r["Retrieval calls"], r["EM"]
    primary = sysname == "Calibrated OR abstention"
    if sysname.startswith("Oracle"):
        ax.scatter(x, y, s=140, facecolor="white", edgecolor=grey, linewidth=2, zorder=3)
    else:
        ax.scatter(x, y, s=260 if primary else 140, color=blue if primary else grey, zorder=3)
    ax.annotate(names.get(sysname, sysname), (x, y), xytext=off, textcoords="offset points", ha=ha, va=va,
                fontsize=13, color=ink if primary else muted, fontweight="bold" if primary else "normal")

a, p = s.loc["Always-decompose + initial"], s.loc["Calibrated OR abstention"]
saved = a["Retrieval calls"] - p["Retrieval calls"]
y0 = 0.3045
ax.annotate("", xy=(p["Retrieval calls"], y0), xytext=(a["Retrieval calls"], y0),
            arrowprops=dict(arrowstyle="-|>", color=muted, linestyle=(0, (3, 2)), lw=1.3))
for xv, yv in [(a["Retrieval calls"], a["EM"]), (p["Retrieval calls"], p["EM"])]:
    ax.plot([xv, xv], [y0, yv], color=grey, lw=0.8, ls=":", zorder=1)
ax.text((a["Retrieval calls"] + p["Retrieval calls"]) / 2, y0 + 0.002,
        f"{saved:.2f} fewer calls (−{saved / a['Retrieval calls'] * 100:.0f}%)", ha="center", va="bottom",
        fontsize=13, color=muted)

ax.set_xlim(0.8, 3.3); ax.set_ylim(0.28, 0.385)
ax.set_xticks([1, 1.5, 2, 2.5, 3]); ax.set_yticks([0.28, 0.30, 0.32, 0.34, 0.36, 0.38])
ax.tick_params(length=0, labelsize=13, colors=muted)
ax.grid(axis="y", color="#E3E3E3"); ax.set_axisbelow(True)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#BBBBBB")
ax.set_xlabel("Mean retrieval calls per question", fontsize=13.5, color=muted, labelpad=10)
ax.text(0, 1.02, "Exact Match", transform=ax.transAxes, fontsize=13.5, color=muted, ha="right" if False else "left")
fig.text(0.03, 0.955, "On new questions, the combined gate is as accurate as always decomposing with 28% fewer calls",
         fontsize=16, fontweight="bold", color=ink)
fig.text(0.03, 0.91, "Pooled Exact Match against mean retrieval calls per question, 1,000 new questions, full 7B pipeline",
         fontsize=13, color=muted)
fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.12)
fig.savefig(out)
print("saved", out)
