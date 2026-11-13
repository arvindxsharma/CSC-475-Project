"""Streamlit app for the AI Classical Piano Composer project."""

from pathlib import Path

import streamlit as st

from genre.data import load_music4all


def render_dataset_panel() -> None:
    """Load a Music4All sample and keep later stages tied to its settings."""
    st.markdown("#### 1. Load dataset")
    root = st.text_input(
        "Music4All folder",
        value=str(Path(__file__).resolve().parent / "dataset" / "Music4All"),
        help="Select a folder containing id_genres.csv and the extracted audio.",
        key="genre_root",
    ).strip()
    genre_column, limit_column, seed_column = st.columns(3)
    top_k = genre_column.number_input("Top genres", min_value=1, value=3, key="genre_top_k")
    per_genre_limit = limit_column.number_input(
        "Tracks per genre (max)", min_value=1, value=20, key="genre_per_genre_limit"
    )
    seed = seed_column.number_input(
        "Sampling seed", min_value=0, max_value=2**32 - 1, value=0, key="genre_seed"
    )
    config = {"root": root, "top_k": top_k, "per_genre_limit": per_genre_limit, "seed": seed}
    load_requested = st.button("Load dataset", key="genre_load_dataset", disabled=not root)

    if load_requested or st.session_state.get("genre_dataset_config") != config:
        for key in (
            "genre_dataset", "genre_dataset_config", "genre_features",
            "genre_baseline", "genre_comparison",
        ):
            st.session_state.pop(key, None)

    if load_requested:
        try:
            with st.spinner("Checking available audio and selecting tracks..."):
                dataset = load_music4all(**config)
        except (OSError, ValueError) as exc:
            st.error(f"Could not load Music4All. {exc}")
            return
        if dataset.empty:
            st.warning("No tracks with matching audio were found.")
            return
        st.session_state["genre_dataset"] = dataset
        st.session_state["genre_dataset_config"] = config

    dataset = st.session_state.get("genre_dataset")
    if dataset is not None:
        counts = dataset["genre"].value_counts().rename_axis("genre").reset_index(name="tracks")
        st.caption(f"{len(dataset):,} tracks across {len(counts):,} genres")
        st.dataframe(counts, hide_index=True)


st.set_page_config(page_title="AI Piano Composer & Genre Lab", layout="wide")
st.title("AI Classical Piano Composer")

composer_tab, genre_tab = st.tabs(["Composer", "Genre classification lab"])

with composer_tab:
    st.subheader("Composer")

with genre_tab:
    st.subheader("Music4All genre classification")
    render_dataset_panel()
