"""Analyse the listening test: mean plausibility and composer-guess accuracy by source, listener agreement.

Reads listening_test/responses/*.csv and listening_test/answer_key.csv.
Writes results/real/listening_summary.csv and listening_summary.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
files = sorted((ROOT / "listening_test" / "responses").glob("*.csv"))
if not files:
    sys.exit("No responses yet. Run the listening test (streamlit run listening_test.py) first.")
key = pd.read_csv(ROOT / "listening_test" / "answer_key.csv")
r = pd.concat(pd.read_csv(f) for f in files).merge(key, on="id")
r["correct"] = r["guess"] == r["composer"]
n = r.participant.nunique()

by_src = r.groupby("source").agg(plausibility=("plausibility", "mean"), plaus_sd=("plausibility", "std"),
                                 composer_accuracy=("correct", "mean"), ratings=("id", "size")).round(3)
by_comp = r.pivot_table(index="composer", columns="source", values="plausibility", aggfunc="mean").round(2)
# agreement: for each clip, share of listeners choosing the most common guess
agree = r.groupby("id")["guess"].agg(lambda s: s.value_counts(normalize=True).iloc[0]).mean()
print(f"{n} participants, {r.id.nunique()} clips")
print(by_src.to_string(), "\n\nMean plausibility by composer and source\n", by_comp.to_string())
print(f"\nMean listener agreement on composer guess: {agree:.2f} (chance-level ~0.2-0.3)")
if n < 10:
    print(f"WARNING: only {n} participants; the plan called for at least 10.")
# participant-level paired comparison: mean plausibility of real minus generated, bootstrap 95% CI over participants
import numpy as np
pp = r.pivot_table(index="participant", columns="source", values="plausibility", aggfunc="mean")
rng = np.random.default_rng(0)
for gen in [c for c in pp.columns if c != "real"]:
    d = (pp["real"] - pp[gen]).dropna().values
    if len(d) >= 2:
        boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        print(f"real minus {gen}: {d.mean():+.2f} plausibility points, 95% bootstrap CI "
              f"[{np.percentile(boots, 2.5):+.2f}, {np.percentile(boots, 97.5):+.2f}] over {len(d)} participants")
by_src.to_csv(ROOT / "results" / "real" / "listening_summary.csv")

fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
by_src.plausibility.plot.bar(ax=ax[0], yerr=by_src.plaus_sd, color="#1b5e3f", rot=0)
ax[0].set(ylabel="mean plausibility (1-5)", xlabel="", ylim=(1, 5))
by_src.composer_accuracy.plot.bar(ax=ax[1], color="#7fbf6a", rot=0)
ax[1].set(ylabel="composer guess accuracy", xlabel="", ylim=(0, 1)); ax[1].axhline(0.2, ls="--", c="k", lw=.8)
plt.tight_layout(); plt.savefig(ROOT / "results" / "real" / "listening_summary.png", dpi=200)
