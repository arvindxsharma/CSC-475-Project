"""Streamlit app for the AI Classical Piano Composer project."""

from pathlib import Path

import streamlit as st

from genre.data import load_music4all
from genre.dataset import build_feature_dataset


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


def render_feature_panel() -> None:
    """Extract features for the current sample and show any skipped tracks."""
    st.markdown("#### 2. Extract features")
    dataset = st.session_state.get("genre_dataset")
    duration = st.number_input(
        "Audio per track (seconds)",
        min_value=0.5, max_value=30.0, value=10.0, step=0.5,
        key="genre_feature_duration",
        disabled=dataset is None,
    )
    extract_requested = st.button(
        "Extract features", key="genre_extract_features", disabled=dataset is None
    )
    if dataset is None:
        st.caption("Load a dataset to extract features.")
        return

    previous = st.session_state.get("genre_features")
    if extract_requested or (previous is not None and previous["duration"] != duration):
        for key in ("genre_features", "genre_baseline", "genre_comparison"):
            st.session_state.pop(key, None)

    if extract_requested:
        try:
            with st.spinner("Extracting audio features..."):
                data = build_feature_dataset(dataset, duration=duration)
        except (OSError, ValueError) as exc:
            st.error(f"Could not extract features. {exc}")
            return
        if data["X"].shape[0]:
            st.session_state["genre_features"] = {"duration": duration, "data": data}
    elif "genre_features" in st.session_state:
        data = st.session_state["genre_features"]["data"]
    else:
        return

    track_count, feature_count = data["X"].shape
    if track_count:
        st.success(f"Processed {track_count:,} tracks with {feature_count:,} features per track.")
    else:
        st.error("No tracks produced usable features.")
    if data["failures"]:
        st.warning(f"Skipped {len(data['failures']):,} tracks during feature extraction.")
        st.dataframe(data["failures"], column_order=("id", "path", "error"), hide_index=True)


st.set_page_config(page_title="AI Piano Composer & Genre Lab", layout="wide")
st.title("AI Classical Piano Composer")

composer_tab, genre_tab = st.tabs(["Composer", "Genre classification lab"])

with composer_tab:
    st.subheader("Composer")

with genre_tab:
    st.subheader("Music4All genre classification")
    render_dataset_panel()
    render_feature_panel()
