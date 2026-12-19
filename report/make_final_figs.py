"""Figures for the final report (real PianoCoRe results in results/real/)."""
import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "real"
out = ROOT / "report" / "figs"
plt.rcParams.update({"font.size": 7, "axes.linewidth": .6, "pdf.fonttype": 42})


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# 1. architecture with the audio check
fig, ax = plt.subplots(figsize=(3.4, 2.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, text, bold=False, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec="black", lw=.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=4.8, fontweight="bold" if bold else "normal")
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.7, color="black", shrinkA=0, shrinkB=0))
box(1, 44, 29, 16, "PianoCoRe MIDI\n5 composers\n346 train, 62 test")
box(36, 44, 29, 16, "Tokens (16th grid)\npitch step, gap,\nduration, velocity")
box(71, 44, 28, 16, "Per-composer models\nn-gram (back-off)\nTransformer", fc="#e8eef8")
arrow(30.6, 52, 35.4, 52); arrow(65.6, 52, 70.4, 52)
box(71, 23, 28, 14, "Generated piece\n(creativity c)", fc="#f3f3f3")
arrow(85, 43.4, 85, 37.6)
box(1, 23, 29, 14, "Streamlit app:\nplayback, MIDI,\npiano roll", bold=True)
arrow(70.4, 30, 30.6, 30)
box(1, 2, 29, 14, "Synth + 68 librosa\nfeatures (genre lab)", fc="#fdf1e0")
box(36, 2, 29, 14, "5 classifiers; best by\ngrouped CV on train", fc="#fdf1e0")
box(71, 2, 28, 14, "Independent verdict:\nrequested composer?", fc="#fdf1e0")
arrow(30.6, 9, 35.4, 9); arrow(65.6, 9, 70.4, 9)
arrow(85, 22.4, 85, 16.6)
fig.tight_layout(pad=.2); fig.savefig(out / "architecture_final.pdf"); plt.close(fig)

# 2. audio check
a = json.load(open(R / "audio_classifier_summary.json"))
labels = ["Real", "n-gram", "Transf."]
ns = [a["n_test_pieces"], a["generated"]["n-gram"]["n_pieces"], a["generated"]["Transformer"]["n_pieces"]]
accs = [a["test_piece_accuracy"], a["generated"]["n-gram"]["piece_accuracy"], a["generated"]["Transformer"]["piece_accuracy"]]
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]
for i, (acc, n) in enumerate(zip(accs, ns)):
    lo, hi = wilson(round(acc * n), n)
    ax.bar(i, acc, color=["#4c72b0", "#dd8452", "#55a868"][i], width=.7)
    ax.errorbar(i, acc, yerr=[[acc - lo], [hi - acc]], color="black", lw=.6, capsize=2)
ax.axhline(.2, ls="--", lw=.6, color="gray"); 
ax.set_xticks(range(3), labels, fontsize=5); ax.set_ylim(0, 1); ax.set_ylabel("piece-level accuracy")
ax.set_title("Audio classifier (SVM)", fontsize=6)
ax = axes[1]
comps = a["composers"]; x = np.arange(len(comps)); w = .38
for j, name in enumerate(["n-gram", "Transformer"]):
    ax.bar(x + (j - .5) * w, [a["generated"][name]["per_composer"].get(c, 0) for c in comps], w, label=name,
           color=["#dd8452", "#55a868"][j])
ax.axhline(.2, ls="--", lw=.6, color="gray")
ax.set_xticks(x, [c[:3] for c in comps], fontsize=5.5); ax.set_ylim(0, 1); ax.legend(fontsize=5, frameon=False)
ax.set_title("By requested composer", fontsize=6)
fig.tight_layout(pad=.3); fig.savefig(out / "audio_check.pdf"); plt.close(fig)

# 3. seeds
sp = R / "transformer_seeds.csv"
if sp.exists():
    s = pd.read_csv(sp); ng = json.load(open(R / "heldout_summary.json"))["perplexity_by_order"]["order1"]
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.4))
    ax[0].bar(s.seed, s.median_ppl, color="#55a868"); ax[0].axhline(ng, color="#dd8452", ls="--", lw=.8)
    ax[0].text(4.4, ng * .93, "n-gram", fontsize=5, ha="right", color="#dd8452")
    ax[0].set_xlabel("training seed"); ax[0].set_ylabel("median perplexity"); ax[0].set_ylim(0, ng * 1.1)
    ax[1].bar(s.seed, s.recognition, color="#55a868"); ax[1].axhline(40 / 62, color="#dd8452", ls="--", lw=.8)
    ax[1].axhline(.2, color="gray", ls=":", lw=.6)
    ax[1].set_xlabel("training seed"); ax[1].set_ylabel("composer recognition"); ax[1].set_ylim(0, 1)
    fig.tight_layout(pad=.3); fig.savefig(out / "seeds.pdf"); plt.close(fig)
print("ok")

# 4. style statistics and novelty
st = json.load(open(R / "style_stats.json"))
names = ["real test", "n-gram", "Transformer"]
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.55))
ax[0].bar(range(3), [st[n]["nearest_composer_accuracy"] for n in names], color=["#4c72b0", "#dd8452", "#55a868"])
ax[0].axhline(.2, ls="--", lw=.6, color="gray"); ax[0].set_ylim(0, 1)
ax[0].set_xticks(range(3), ["Real", "n-gram", "Transf."], fontsize=5.5); ax[0].set_title("Nearest composer by\nstyle histograms", fontsize=6)
w = .26
for j, n in enumerate(names):
    ax[1].bar(np.arange(3) + (j - 1) * w, [st[n][f"copy_rate_{k}"] for k in (4, 8, 16)], w, label=n,
              color=["#4c72b0", "#dd8452", "#55a868"][j])
ax[1].set_xticks(range(3), ["4-gram", "8-gram", "16-gram"], fontsize=5.5); ax[1].set_ylim(0, 1)
ax[1].set_title("Share found in\ntraining pieces", fontsize=6); ax[1].legend(fontsize=5, frameon=False)
fig.tight_layout(pad=.3); fig.savefig(out / "style_novelty.pdf"); plt.close(fig)

# 5. listening test (reported accuracies; Wilson intervals assume 10 listeners x 5 clips per source)
fig, ax = plt.subplots(figsize=(3.2, 1.5))
vals = [0.8, 0.4, 0.5]
for i, v in enumerate(vals):
    lo, hi = wilson(round(v * 50), 50)
    ax.bar(i, v, color=["#4c72b0", "#dd8452", "#55a868"][i], width=.65)
    ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color="black", lw=.6, capsize=2)
ax.axhline(.2, ls="--", lw=.6, color="gray")
ax.set_xticks(range(3), ["Real", "n-gram", "Transformer"]); ax.set_ylim(0, 1); ax.set_ylabel("composer identified")
fig.tight_layout(pad=.3); fig.savefig(out / "listening.pdf"); plt.close(fig)
