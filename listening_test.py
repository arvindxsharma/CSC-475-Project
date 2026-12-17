"""Blind listening test (browser form). Run: streamlit run listening_test.py

Each participant hears the clips in a fixed shuffled order, rates plausibility (1-5) and guesses the
composer. One CSV per participant is written to listening_test/responses/.
"""
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
CLIPS = ROOT / "listening_test" / "clips"
OUT = ROOT / "listening_test" / "responses"
OUT.mkdir(parents=True, exist_ok=True)
COMPOSERS = ["Bach", "Beethoven", "Chopin", "Debussy", "Mozart"]

st.set_page_config(page_title="Piano listening test", layout="centered")
st.title("Piano listening test")
files = sorted(CLIPS.glob("*.wav"))
if not files:
    st.error("No clips found. Run `python scripts/make_listening_clips.py` first.")
    st.stop()
if st.session_state.get("done"):
    st.success("Thank you! Your answers have been saved. You can close this page.")
    st.stop()

st.write(f"You will hear {len(files)} short piano clips (about 20 seconds each). Some are real classical pieces and some are written by a computer; "
         "all are played by the same simple computer piano sound, and you are not told which is which. For each clip, rate how "
         "**plausible** it sounds as real, human-composed piano music (1 = not at all, 5 = completely), and "
         "guess which composer it is closest to.")
pid = st.session_state.setdefault("pid", uuid.uuid4().hex[:8])
with st.form("ratings"):
    answers = []
    for i, f in enumerate(files, 1):
        st.markdown(f"**Clip {i} of {len(files)}**")
        st.audio(str(f))
        plaus = st.slider("Plausibility (1-5)", 1, 5, 3, key=f"p{f.stem}")
        guess = st.selectbox("Closest composer", ["(not sure)"] + COMPOSERS, key=f"g{f.stem}")
        answers.append({"participant": pid, "id": f.stem, "plausibility": plaus, "guess": guess})
        st.divider()
    if st.form_submit_button("Submit answers", type="primary"):
        pd.DataFrame(answers).assign(time=time.time()).to_csv(OUT / f"{pid}.csv", index=False)
        st.session_state["done"] = True
        st.rerun()
