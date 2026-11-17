"""Select a composer subset of PianoCoRe and fetch only those MIDI files.

Reads metadata.csv, keeps deduplicated (tier_b), high-quality performances, takes ONE performance per
composition, and downloads just those files from the 2.9 GB Zenodo zip using HTTP range requests.
Writes data/pianocore/midi/<Composer>/*.mid and manifest_{train,test}.csv (split by piece, from the
dataset's own `split` column).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/19186016/files/PianoCoRe-1.0-raw-midi.zip?download=1"
COMPOSERS = {"Bach": "Bach,_Johann_Sebastian", "Mozart": "Mozart,_Wolfgang_Amadeus",
             "Beethoven": "Beethoven,_Ludwig_van", "Chopin": "Chopin,_Frédéric",
             "Debussy": "Debussy,_Claude"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default=str(ROOT / "data/pianocore/metadata.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/pianocore"))
    ap.add_argument("--max-pieces", type=int, default=120, help="per composer")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    cols = ["composer", "composition", "split", "tier_b", "quality_label", "performance_midi_path",
            "performance_note_count", "performance_duration"]
    df = pd.read_csv(a.metadata, usecols=cols)
    print("metadata rows:", len(df))
    print(df[df.composer.isin(COMPOSERS.values())].groupby("composer").composition.nunique())
    df = df[df.composer.isin(COMPOSERS.values()) & (df.tier_b == True) & (df.quality_label == "high quality")]
    df = df[(df.performance_note_count >= 200) & (df.performance_duration <= 900)]
    df = df.sort_values("performance_note_count", ascending=False).groupby(["composer", "composition"]).head(1)
    inv = {v: k for k, v in COMPOSERS.items()}
    df["name"] = df.composer.map(inv)
    parts = []
    for name, g in df.groupby("name"):
        parts.append(g.sample(min(len(g), a.max_pieces), random_state=a.seed))
    sel = pd.concat(parts)
    print(sel.groupby(["name", "split"]).size().unstack(fill_value=0))

    from remotezip import RemoteZip
    rows = []
    with RemoteZip(URL) as z:
        names = set(z.namelist())
        for i, r in enumerate(sel.itertuples()):
            member = "PianoCoRe/raw/" + r.performance_midi_path
            dest = out / "midi" / r.name / f"{r.name.lower()}_{i:04d}.mid"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if member not in names:
                continue
            if not dest.exists():
                dest.write_bytes(z.read(member))
            rows.append({"path": str(dest.relative_to(out / "midi")), "composer": r.name, "split": r.split,
                         "composition": r.composition, "notes": r.performance_note_count})
            if i % 50 == 0:
                print("fetched", i, "/", len(sel), flush=True)
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    print(man.groupby(["composer", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
