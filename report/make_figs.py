"""Figures for the progress report (all from the stand-in data pipeline in this repo)."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from composer.model import ComposerModel
import json
TEMPOS = {c: 100 for c in ['Bach','Mozart','Beethoven','Chopin','Debussy']}

plt.rcParams.update({"font.size": 7, "axes.linewidth": .6, "pdf.fonttype": 42})
out = ROOT / "report" / "figs"

# piano rolls
m = ComposerModel.load(ROOT / "models" / "pianocore_model.pkl")
fig, axes = plt.subplots(3, 1, figsize=(3.2, 1.8), sharex=True)
for ax, (c, cre) in zip(axes, [("Bach", .3), ("Chopin", .3), ("Chopin", .9)]):
    notes = m.generate(c, 20, cre, TEMPOS[c], seed=7)
    sec = 60 / TEMPOS[c] / 4
    for n in notes:
        ax.plot([n.onset * sec, (n.onset + n.dur) * sec], [n.pitch] * 2, lw=1.2, color="C0")
    ax.set_ylabel(f"{c}\n$c$={cre}", fontsize=6); ax.tick_params(labelsize=6)
axes[-1].set_xlabel("time (s)")
fig.tight_layout(pad=.3); fig.savefig(out / "pianoroll.pdf"); plt.close(fig)

# combined wide figure: genre confusion (synthetic), composer confusion (real), scaling (synthetic)
z = np.load(ROOT / "results" / "confusion_matrices.npz"); cls = list(z["classes"])
hs = json.load(open(ROOT / "results" / "real" / "heldout_summary.json"))
comps = ["Bach", "Beethoven", "Chopin", "Debussy", "Mozart"]
cm2 = np.array([[hs["confusion"][p].get(t, 0) for p in comps] for t in comps], float)  # rows true, cols pred
s = pd.read_csv(ROOT / "results" / "scaling.csv")
fig, axes = plt.subplots(1, 1, figsize=(2.4, 1.9)); axes = [axes]
for ax, cm, labs, title in [(axes[0], cm2, [c[:4] for c in comps], "Composer recognition (real)")]:
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5), labs, rotation=45); ax.set_yticks(range(5), labs)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=5.5,
                    color="white" if cm[i, j] / cm[i].sum() > .5 else "black")
    ax.set_title(title, fontsize=6); ax.tick_params(labelsize=5.5)
axes[0].set_ylabel("true"); axes[0].set_xlabel("predicted", fontsize=6)
fig.tight_layout(pad=.3); fig.savefig(out / "panels.pdf"); plt.close(fig)
print("ok")

# architecture diagram
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(3.3, 1.45)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, text, bold=False, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec="black", lw=.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5, fontweight="bold" if bold else "normal")
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.7, color="black", shrinkA=0, shrinkB=0))
box(1, 27, 29, 15, "PianoCoRe MIDI\n5 composers\n346 train, 62 test")
box(36, 27, 29, 15, "Tokens (16th grid)\npitch step, gap,\nduration, velocity")
box(71, 27, 28, 15, "Models per composer\nn-gram (back-off)\nTransformer", fc="#e8eef8")
arrow(30.6, 34.5, 35.4, 34.5); arrow(65.6, 34.5, 70.4, 34.5)
box(71, 3, 28, 15, "Sampling\ncreativity c sets\nT = 0.4 + 1.4c", fc="#f3f3f3")
arrow(85, 26.4, 85, 18.6)
box(1, 3, 58, 15, "Streamlit app: preview, MIDI download,\npiano roll, model choice", bold=True)
arrow(70.4, 10.5, 59.6, 10.5)
fig.tight_layout(pad=.2); fig.savefig(out / "architecture.pdf"); plt.close(fig)
