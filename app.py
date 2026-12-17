"""Streamlit app: AI Classical Piano Composer + Music4All genre-classification lab."""

import tempfile
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from composer.demo_corpus import TEMPOS, build_demo_corpus
from composer.midi_data import read_midi_notes, write_midi
from composer.model import ComposerModel
from composer.synth import render_wav
from genre.data import load_music4all
from genre.dataset import build_augmented_features, build_feature_dataset, load_feature_dataset
from genre.experiments import (
    compare_classifiers,
    run_augmentation_experiment,
    run_naive_bayes,
    run_scaling_experiment,
    split_ids,
)
from genre.plots import confusion_grid

ROOT = Path(__file__).parent
REAL_MODEL = ROOT / "models" / "pianocore_model.pkl"
MODEL_PATH = REAL_MODEL if REAL_MODEL.exists() else ROOT / "models" / "composer_model.pkl"
RESULTS = ROOT / "results"



@st.cache_resource(show_spinner="Preparing composer model…")
def get_model() -> tuple[ComposerModel, str]:
    if not MODEL_PATH.exists():
        m = ComposerModel(3)
        m.fit_directory(build_demo_corpus(ROOT / "data" / "demo_midi"), log=lambda *_: None)
        m.save(MODEL_PATH)
        MODEL_PATH.with_suffix(".source").write_text("demo")
    src = MODEL_PATH.with_suffix(".source")
    return ComposerModel.load(MODEL_PATH), (src.read_text() if src.exists() else "real")


@st.cache_resource(show_spinner="Loading Transformer…")
def get_transformer():
    path = ROOT / "models" / "transformer.pt"
    if not path.exists():
        return None
    from composer.transformer import ComposerTransformer
    return ComposerTransformer.load(path)


def composer_panel():
    model, source = get_model()
    if source == "demo":
        st.warning("This model was trained on a **procedurally generated placeholder corpus**, not real "
                   "composers' works. Train on PianoCoRe with `python scripts/train_composer.py --midi-dir …` "
                   "for genuinely composer-specific output.")
    if source != "demo":
        st.caption("Model trained on real PianoCoRe performances (train split, split by piece).")
    mode = st.radio("Mode", ["Single piece", "Side by side", "Continue a MIDI prompt"], horizontal=True)
    c1, c2, c3, c4 = st.columns(4)
    composer = c1.selectbox("Composer", model.composers)
    composer2 = None
    if mode == "Side by side":
        others = [c for c in model.composers if c != composer]
        composer2 = c1.selectbox("Second composer", others)
    seconds = c2.slider("Length (seconds)" if mode != "Continue a MIDI prompt" else "New music (seconds)",
                        10, 120, 30, 5)
    creativity = c3.slider("Creativity", 0.0, 1.0, 0.5, 0.05,
                           help="Low = stays close to the composer's most common patterns; high = more surprising.")
    tempo = c4.slider("Tempo (BPM)", 50, 160, TEMPOS.get(composer, 100))
    seed = st.number_input("Seed (same seed → same piece)", 0, 10**6, 42)
    transformer = get_transformer()
    engine = st.radio("Model", ["n-gram", "Transformer"], horizontal=True) if transformer else "n-gram"
    prompt_notes = None
    if mode == "Continue a MIDI prompt":
        up = st.file_uploader("Upload a short MIDI melody (at least 2 notes)", type=["mid", "midi"])
        if up is not None:
            try:
                with tempfile.NamedTemporaryFile(suffix=".mid") as f:
                    f.write(up.getvalue()); f.flush()
                    prompt_notes = read_midi_notes(f.name)[:200]
            except Exception as exc:  # unreadable or empty MIDI
                st.error(f"Could not read that MIDI file: {exc}")
            if prompt_notes is not None and len(prompt_notes) < 2:
                st.error("The prompt needs at least two notes.")
                prompt_notes = None
            elif prompt_notes:
                st.caption(f"Prompt: {len(prompt_notes)} notes. The model continues it in the chosen composer's style.")

    def make(comp, prompt=None):
        gen = transformer if engine == "Transformer" else model
        notes = gen.generate(comp, seconds, creativity, tempo, int(seed), prompt=prompt)
        with tempfile.NamedTemporaryFile(suffix=".mid") as f:
            write_midi(notes, f.name, tempo)
            midi_bytes = Path(f.name).read_bytes()
        return dict(notes=notes, tempo=tempo, midi=midi_bytes, wav=render_wav(notes, tempo),
                    name=f"{comp.lower()}_{int(seed)}", composer=comp, n_prompt=len(prompt) if prompt else 0)

    disabled = mode == "Continue a MIDI prompt" and not prompt_notes
    if st.button("🎼 Compose", type="primary", disabled=disabled):
        if mode == "Side by side":
            st.session_state["pieces"] = [make(composer), make(composer2)]
        elif mode == "Continue a MIDI prompt":
            st.session_state["pieces"] = [make(composer, prompt_notes)]
        else:
            st.session_state["pieces"] = [make(composer)]
        st.session_state["pieces_mode"] = mode
    pieces = st.session_state.get("pieces")
    if pieces and st.session_state.get("pieces_mode") == mode:
        for col, piece in zip(st.columns(len(pieces)), pieces):
            with col:
                show_piece(piece, label=piece["composer"] if len(pieces) > 1 else None)


def show_piece(piece, label=None):
    """Audio player, MIDI download, caption and piano roll for one generated piece."""
    notes = piece["notes"]
    if label:
        st.markdown(f"**{label}**")
    st.audio(piece["wav"], format="audio/wav")
    st.download_button("⬇️ Download MIDI", piece["midi"], f"{piece['name']}.mid", "audio/midi",
                       key=f"dl_{piece['name']}_{piece['composer']}")
    st.caption(f"{len(notes)} notes · {max(n.onset for n in notes) * 60 / piece['tempo'] / 4:.0f}s"
               + (f" · first {piece['n_prompt']} notes are your prompt" if piece["n_prompt"] else ""))
    roll = pd.DataFrame({"time (s)": [n.onset * 60 / piece["tempo"] / 4 for n in notes],
                         "pitch": [n.pitch for n in notes],
                         "part": ["prompt" if i < piece["n_prompt"] else "generated" for i, n in enumerate(notes)]})
    st.scatter_chart(roll, x="time (s)", y="pitch", color="part", height=260)


def render_dataset_panel() -> None:
    """Load a Music4All sample and keep later stages tied to its settings."""
    st.markdown("#### 1. Load dataset")
    project = Path(__file__).resolve().parent
    default_root = project / "dataset" / "Music4All"
    local_available = (default_root / "id_genres.csv").is_file() and any(
        (default_root / folder).is_dir() for folder in ("audios", "audio", "clips")
    )
    use_precomputed = st.checkbox(
        "Use sample Music4All features",
        value=not local_available,
        key="genre_use_precomputed",
        help="Use bundled audio features to train and compare models without audio files.",
    )
    root = st.text_input(
        "Music4All folder",
        value=str(default_root),
        help="Select a folder containing id_genres.csv and the extracted audio.",
        key="genre_root",
        disabled=use_precomputed,
    ).strip()
    genre_column, limit_column, seed_column = st.columns(3)
    top_k = genre_column.number_input(
        "Genres to sample", min_value=1, value=3, key="genre_top_k", disabled=use_precomputed
    )
    per_genre_limit = limit_column.number_input(
        "Tracks per genre (max)", min_value=2, value=20, key="genre_per_genre_limit",
        disabled=use_precomputed,
    )
    seed = seed_column.number_input(
        "Sampling seed", min_value=0, max_value=2**32 - 1, value=0, key="genre_seed",
        disabled=use_precomputed,
    )
    if use_precomputed:
        config = {"precomputed": True, "seed": 0}
    else:
        config = {"root": root, "top_k": top_k, "per_genre_limit": per_genre_limit, "seed": seed}
    load_requested = st.button(
        "Load dataset", key="genre_load_dataset", disabled=not (root or use_precomputed)
    )

    selection_summary = st.empty()
    if load_requested:
        st.session_state.pop("genre_selection_summary", None)

    if load_requested or st.session_state.get("genre_dataset_config") != config:
        for key in (
            "genre_dataset", "genre_dataset_config", "genre_features",
            "genre_baseline", "genre_comparison",
        ):
            st.session_state.pop(key, None)

    if load_requested and use_precomputed:
        try:
            data = load_feature_dataset(project / "genre" / "music4all_features.npz")
            if not data["X"].shape[0]:
                raise ValueError("The bundled feature dataset is empty.")
        except (OSError, ValueError) as exc:
            st.error(f"Could not load sample Music4All features. {exc}")
            return

        st.session_state["genre_features"] = {"duration": 10.0, "data": data}
        st.session_state["genre_dataset_config"] = config
        track_count, feature_count = data["X"].shape
        counts = pd.Series(data["y"]).value_counts().rename_axis("genre").reset_index(name="tracks")
        caption = (
            f"{track_count:,} tracks, {feature_count} features per track, up to 10 seconds each"
        )
        st.session_state["genre_selection_summary"] = (caption, counts)
    elif load_requested:
        try:
            with st.spinner("Checking available audio and selecting tracks..."):
                available = load_music4all(root, top_k=None)
                if available.empty:
                    st.warning("No tracks with matching audio were found.")
                    return

                genre_counts = available["genre"].value_counts()
                genres = pd.Series(sorted(genre_counts[genre_counts >= 2].index))
                if genres.empty:
                    st.warning("No genres have at least two tracks with matching audio.")
                    return

                selected_genres = genres.sample(n=min(top_k, len(genres)), random_state=seed)
                selected_tracks = available[available["genre"].isin(selected_genres)]
                dataset = pd.concat([
                    group.sample(n=min(per_genre_limit, len(group)), random_state=seed)
                    for _, group in selected_tracks.groupby("genre", sort=True)
                ]).sort_values("id", ignore_index=True)
        except (OSError, ValueError) as exc:
            st.error(f"Could not load Music4All. {exc}")
            return

        st.session_state["genre_dataset"] = dataset
        st.session_state["genre_dataset_config"] = config
        counts = dataset["genre"].value_counts().reindex(selected_genres)
        counts = counts.rename_axis("genre").reset_index(name="tracks")
        st.session_state["genre_selection_summary"] = (
            f"Selected genres ({len(dataset):,} tracks)", counts
        )

    summary = st.session_state.get("genre_selection_summary")
    if summary is not None:
        caption, counts = summary
        with selection_summary.container():
            if st.session_state.get("genre_dataset_config") != config:
                st.caption("Last loaded selection. Click Load dataset to apply the new settings.")
            st.caption(caption)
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


def render_baseline_panel() -> None:
    """Train the baseline and retain the split for classifier comparison."""
    st.markdown("#### 3. Train Naive Bayes")
    features = st.session_state.get("genre_features")
    run_requested = st.button(
        "Run Naive Bayes", key="genre_run_baseline", disabled=features is None
    )
    if features is None:
        st.caption("Extract features to train the baseline.")
        return

    if run_requested:
        st.session_state.pop("genre_baseline", None)
        st.session_state.pop("genre_comparison", None)
        data = features["data"]
        X, y = data["X"], data["y"]
        classes = sorted(set(y.tolist()))
        seed = st.session_state["genre_dataset_config"]["seed"]
        test_size = 0.25
        if len(classes) < 2:
            st.error("At least two genres with usable features are required.")
            return
        try:
            with st.spinner("Training and evaluating Naive Bayes..."):
                train, test = split_ids(y, test_size=test_size, seed=seed)
                result = run_naive_bayes(X[train], y[train], X[test], y[test], classes)
        except ValueError as exc:
            st.error(f"Could not run Naive Bayes. {exc}")
            return
        st.session_state["genre_baseline"] = {
            "train_indices": train,
            "test_indices": test,
            "classes": classes,
            "seed": seed,
            "test_size": test_size,
            "result": result,
        }

    baseline = st.session_state.get("genre_baseline")
    if baseline is not None:
        train_count = len(baseline["train_indices"])
        test_count = len(baseline["test_indices"])
        st.caption(f"{train_count:,} training tracks and {test_count:,} test tracks")
        result = baseline["result"]
        accuracy, macro_f1 = st.columns(2)
        accuracy.metric("Accuracy", f"{result['accuracy']:.1%}")
        macro_f1.metric("Macro F1", f"{result['macro_f1']:.3f}")


def render_comparison_panel() -> None:
    """Compare classifiers on the baseline split and show their results."""
    st.markdown("#### 4. Compare classifiers")
    features = st.session_state.get("genre_features")
    baseline = st.session_state.get("genre_baseline")
    ready = features is not None and baseline is not None
    run_requested = st.button(
        "Compare five classifiers", key="genre_run_comparison", disabled=not ready
    )
    if not ready:
        st.caption("Run Naive Bayes to set the train and test split for comparison.")
        return

    classes = baseline["classes"]
    if run_requested:
        st.session_state.pop("genre_comparison", None)
        data = features["data"]
        X, y = data["X"], data["y"]
        train = baseline["train_indices"]
        test = baseline["test_indices"]
        try:
            with st.spinner("Training and evaluating five classifiers..."):
                metrics, cms, predictions = compare_classifiers(
                    X[train], y[train], X[test], y[test], classes, seed=baseline["seed"]
                )
        except ValueError as exc:
            st.error(
                f"Could not compare classifiers. {exc} "
                "Increase tracks per genre if the training set is too small."
            )
            return
        st.session_state["genre_comparison"] = {
            "metrics": metrics,
            "cms": cms,
            "predictions": predictions,
        }

    comparison = st.session_state.get("genre_comparison")
    if comparison is not None:
        st.dataframe(
            comparison["metrics"],
            hide_index=True,
            column_config={
                "classifier": "Classifier",
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.3f"),
                "macro_f1": st.column_config.NumberColumn("Macro F1", format="%.3f"),
            },
        )
        st.pyplot(confusion_grid(comparison["cms"], classes))


def render_scaling_panel() -> None:
    """Benchmark training sizes on the baseline's fixed test tracks."""
    st.markdown("#### 5. Compare training sizes")
    features = st.session_state.get("genre_features")
    baseline = st.session_state.get("genre_baseline")
    ready = features is not None and baseline is not None
    scaling = st.session_state.get("genre_scaling")
    if scaling is not None and (not ready or scaling["baseline"] is not baseline):
        st.session_state.pop("genre_scaling")
        scaling = None

    run_requested = st.button("Run scaling experiment", key="genre_run_scaling", disabled=not ready)
    if not ready:
        st.caption("Run Naive Bayes to set the train and test split for the scaling experiment.")
        return

    if run_requested:
        st.session_state.pop("genre_scaling", None)
        data = features["data"]
        X, y = data["X"], data["y"]
        train, test = baseline["train_indices"], baseline["test_indices"]
        try:
            with st.spinner("Comparing classifiers across training sizes..."):
                metrics = run_scaling_experiment(
                    X[train], y[train], X[test], y[test], baseline["classes"], seed=baseline["seed"]
                )
        except ValueError as exc:
            st.error(f"Could not run the scaling experiment. {exc}")
            return
        scaling = {"baseline": baseline, "metrics": metrics}
        st.session_state["genre_scaling"] = scaling

    if scaling is not None:
        st.caption("Every run uses the same test tracks. Times are medians over three runs.")
        metrics = scaling["metrics"]
        numeric_columns = {
            "n_train": ("Training tracks", ",d"),
            "n_test": ("Test tracks", ",d"),
            "accuracy": ("Accuracy", ".3f"),
            "macro_f1": ("Macro F1", ".3f"),
            "train_s": ("Training (s)", ".4f"),
            "predict_s": ("Prediction (s)", ".4f"),
            "predict_ms_per_track": ("Prediction per track (ms)", ".3f"),
        }
        headers = ["Training fraction", "Classifier"]
        headers.extend(label for label, _ in numeric_columns.values())
        headers.append("Skip reason")
        cells = ['<thead><tr>']
        cells.extend(f'<th scope="col">{label}</th>' for label in headers)
        cells.append("</tr></thead>")

        for fraction, group in metrics.groupby("fraction", sort=False):
            cells.append("<tbody>")
            for row_index, row in enumerate(group.itertuples(index=False)):
                cells.append("<tr>")
                if row_index == 0:
                    cells.append(
                        f'<th scope="rowgroup" rowspan="{len(group)}">{fraction:.0%}</th>'
                    )
                cells.append(f'<th scope="row">{escape(row.classifier)}</th>')
                for column, (_, spec) in numeric_columns.items():
                    value = getattr(row, column)
                    formatted = format(value, spec) if pd.notna(value) else "—"
                    cells.append(f'<td class="scaling-number">{formatted}</td>')
                reason = escape(row.error) if pd.notna(row.error) else ""
                cells.append(f"<td>{reason}</td></tr>")
            cells.append("</tbody>")

        table_body = "".join(cells)
        st.html(
            f"""
            <style>
            .genre-scaling-table {{ overflow-x: auto; }}
            .genre-scaling-table table {{ width: 100%; border-collapse: collapse; font-size: 0.875rem; }}
            .genre-scaling-table th, .genre-scaling-table td {{
                padding: 0.45rem 0.65rem;
                border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
                text-align: left;
                white-space: nowrap;
            }}
            .genre-scaling-table thead, .genre-scaling-table th[scope="rowgroup"] {{
                background: color-mix(in srgb, currentColor 7%, transparent);
            }}
            .genre-scaling-table th[scope="rowgroup"] {{ vertical-align: middle; }}
            .genre-scaling-table th[scope="row"] {{ font-weight: normal; }}
            .genre-scaling-table .scaling-number {{
                text-align: right;
                font-variant-numeric: tabular-nums;
            }}
            </style>
            <div class="genre-scaling-table" role="region" aria-label="Training size results" tabindex="0">
                <table>{table_body}</table>
            </div>
            """
        )


def render_augmentation_panel() -> None:
    """Compare training-only audio augmentation on the baseline's test split."""
    st.markdown("#### 6. Compare audio augmentation")
    dataset = st.session_state.get("genre_dataset")
    features = st.session_state.get("genre_features")
    baseline = st.session_state.get("genre_baseline")
    ready = dataset is not None and features is not None and baseline is not None
    augmentation = st.session_state.get("genre_augmentation")
    if augmentation is not None and (not ready or augmentation["baseline"] is not baseline):
        st.session_state.pop("genre_augmentation")
        augmentation = None

    run_requested = st.button(
        "Run augmentation experiment", key="genre_run_augmentation", disabled=not ready
    )
    if dataset is None:
        st.caption("Load local Music4All audio to run augmentation.")
        return
    if not ready:
        st.caption("Extract features and run Naive Bayes to set the train and test split.")
        return

    if run_requested:
        st.session_state.pop("genre_augmentation", None)
        data = features["data"]
        X, y, ids = data["X"], data["y"], data["ids"]
        train, test = baseline["train_indices"], baseline["test_indices"]
        train_ids, test_ids = ids[train], ids[test]
        try:
            with st.spinner("Augmenting training audio and comparing classifiers..."):
                variants = build_augmented_features(dataset, train_ids, duration=features["duration"])
                metrics = run_augmentation_experiment(
                    X[train], y[train], X[test], y[test], baseline["classes"], variants,
                    train_ids=train_ids, test_ids=test_ids, seed=baseline["seed"],
                )
        except (OSError, ValueError) as error:
            st.error(f"Could not run the augmentation experiment. {error}")
            return
        augmentation = {"baseline": baseline, "metrics": metrics, "failures": variants["failures"]}
        st.session_state["genre_augmentation"] = augmentation

    if augmentation is not None:
        st.caption("Only training tracks are augmented. Every condition uses the same original test tracks.")
        condition_names = {
            "none": "Original only",
            "pitch": "Pitch shift",
            "time": "Time stretch",
            "pitch+time": "Pitch shift + time stretch",
        }
        metrics = augmentation["metrics"]
        st.dataframe(
            metrics.assign(augmentation=metrics["augmentation"].map(condition_names)),
            hide_index=True,
            column_config={
                "augmentation": "Training condition",
                "classifier": "Classifier",
                "n_train": "Training rows",
                "n_augmented": "Augmented rows",
                "n_test": "Test tracks",
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.3f"),
                "macro_f1": st.column_config.NumberColumn("Macro F1", format="%.3f"),
                "train_s": st.column_config.NumberColumn("Training (s)", format="%.4f"),
                "predict_s": st.column_config.NumberColumn("Prediction (s)", format="%.4f"),
                "predict_ms_per_track": st.column_config.NumberColumn(
                    "Prediction per track (ms)", format="%.3f"
                ),
                "error": "Skip reason",
            },
        )
        failures = augmentation["failures"]
        if failures:
            st.warning(f"Failed audio loads or transformations: {len(failures):,}.")
            with st.expander("Show failed audio and transformations"):
                st.dataframe(failures, column_order=("id", "transform", "path", "error"), hide_index=True)


def render_composer_results() -> None:
    """Show the held-out evaluation, creativity study and dataset statistics (from results/real/)."""
    import json

    import numpy as np
    from matplotlib.figure import Figure

    real = RESULTS / "real"
    st.divider()
    st.markdown("### Evaluation results")
    if not (real / "heldout_summary.json").exists():
        st.info("Run `scripts/evaluate_composer.py` and `scripts/evaluate_transformer.py` to see results here.")
        return
    ng = json.loads((real / "heldout_summary.json").read_text())
    tf = json.loads((real / "transformer_summary.json").read_text()) if (real / "transformer_summary.json").exists() else None
    seeds = real / "transformer_seeds_summary.json"
    sd = json.loads(seeds.read_text()) if seeds.exists() else None
    st.caption(f"{ng['n_test_pieces']} held-out PianoCoRe pieces, split by piece. The metrics below are for the "
               "seed-0 Transformer and the n-gram (single run)."
               + (f" Over {sd['n_seeds']} Transformer seeds: perplexity {sd['median_ppl_mean']:.0f} ± "
                  f"{sd['median_ppl_std']:.0f}, recognition {sd['recognition_mean']:.1%} ± "
                  f"{sd['recognition_std']:.1%}." if sd else ""))

    a, b, c = st.columns(3)
    a.metric("n-gram median perplexity (order 1)", f"{ng['perplexity_by_order']['order1']:,.0f}")
    if tf:
        b.metric("Transformer median perplexity", f"{tf['transformer_median_ppl']:,.0f}", help="Lower is better. Not strictly like-for-like: the Transformer's distribution is factorised.")
    c.metric("Recognition: n-gram | Transf.",
             f"{ng['composer_recognition_accuracy']:.1%} | {tf['transformer_recognition']:.1%}" if tf else f"{ng['composer_recognition_accuracy']:.1%}",
             help="Likelihood-based; chance is 20%.")

    left, right = st.columns(2)
    if tf:
        names = list(tf["per_composer_ppl"])
        x = np.arange(len(names))
        fig1 = Figure(figsize=(5.6, 3.6), layout="constrained")
        ax = fig1.subplots()
        for k, (lab, key, col) in enumerate([("Transformer", "ppl_own", "#1b5e3f"), ("n-gram (order 1)", "ngram_ppl_order1", "#99b6a6")]):
            vals = [tf["per_composer_ppl"][n][key] for n in names]
            bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=lab, color=col)
            ax.bar_label(bars, labels=[f"{v:,.0f}" for v in vals], fontsize=7, padding=2)
        ax.set(yscale="log", ylabel="median perplexity (log scale)", xticks=x, xticklabels=names,
               title="Perplexity per composer (lower is better)")
        ax.legend(fontsize=8)
        left.pyplot(fig1)
    fig2 = Figure(figsize=(5.6, 3.6), layout="constrained")
    ax = fig2.subplots()
    ords = list(ng["perplexity_by_order"].items())
    bars = ax.bar([k.replace("order", "order ") for k, _ in ords], [v for _, v in ords], color="#1b5e3f")
    ax.bar_label(bars, labels=[f"{v:,.0f}" for _, v in ords], fontsize=8, padding=2)
    ax.set(ylabel="median perplexity", ylim=(0, max(v for _, v in ords) * 1.15), title="n-gram perplexity by context order")
    right.pyplot(fig2)

    comps = list(ng["confusion"])
    mats = {"n-gram": np.array([[ng["confusion"][r][c2] for c2 in comps] for r in comps])}
    pp = real / "transformer_per_piece.csv"
    if pp.exists():
        d = pd.read_csv(pp)
        mats["Transformer"] = pd.crosstab(d.composer, d.pred).reindex(index=comps, columns=comps, fill_value=0).to_numpy()
    fig = Figure(figsize=(4.6 * len(mats), 4), layout="constrained")
    for ax, (name, m) in zip(fig.subplots(1, len(mats), squeeze=False).ravel(), mats.items()):
        pct = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(pct, vmin=0, vmax=1, cmap="Greens")
        ax.set(title=f"{name}: composer recognition", xlabel="Predicted", ylabel="True",
               xticks=range(len(comps)), yticks=range(len(comps)), xticklabels=comps, yticklabels=comps)
        ax.tick_params(axis="x", rotation=45)
        for i in range(len(comps)):
            for j in range(len(comps)):
                ax.text(j, i, f"{m[i, j]}", ha="center", va="center", color="white" if pct[i, j] > 0.5 else "black")
    st.pyplot(fig)

    cs = real / "creativity_study.csv"
    if cs.exists():
        st.markdown("**Creativity study** (150 generated 30-second pieces vs. real test pieces)")
        st.dataframe(pd.read_csv(cs).rename(columns={
            "source": "Source", "pieces": "Pieces", "notes_per_s": "Notes/s", "mean_abs_step": "Mean |pitch step|",
            "distinct_trigram": "Distinct 3-patterns", "recognition": "Recognition (circular for generated)"}), hide_index=True)
    ac = real / "audio_classifier_summary.json"
    if ac.exists():
        a = json.loads(ac.read_text())
        st.markdown("**Independent audio check (uses the genre lab's features and classifiers)**")
        st.caption(
            "Real pieces are rendered to audio and described with the genre lab's 68 librosa features. One of the "
            "genre lab's five classifiers (chosen by cross-validation on training pieces only) learns the composer, "
            "then judges generated pieces. This judge never saw the generators' likelihoods.")
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Real test pieces ({a['best_classifier']})", f"{a['test_piece_accuracy']:.0%}",
                  help=f"{a['n_test_pieces']} held-out pieces; chance {a['chance']:.0%}")
        for col, name in zip((m2, m3), a["generated"]):
            col.metric(f"Generated, {name}", f"{a['generated'][name]['piece_accuracy']:.0%}",
                       help="Share of generated pieces whose requested composer was predicted")
        comps_ac = a["composers"]
        st.dataframe(pd.DataFrame(
            {name: {c: a["generated"][name]["per_composer"].get(c, float("nan")) for c in comps_ac}
             for name in a["generated"]}).style.format("{:.0%}"))
        st.caption("Top features of a random forest: " + ", ".join(f"{n}" for n, _ in a["rf_top_features"][:6])
                   + f". Accuracy on real test windows without tempo and loudness features: "
                     f"{a['test_window_accuracy_without_tempo_loudness']:.0%} "
                     f"(with them: {a['test_window_accuracy']:.0%}).")
    ss = real / "style_stats.json"
    if ss.exists():
        st.markdown("**Style statistics and novelty** (no classifier, no likelihood)")
        sj = json.loads(ss.read_text())
        st.dataframe(pd.DataFrame(sj).T.rename(columns={
            "n": "Pieces", "js_own": "JS distance to own composer", "js_other": "JS distance to other composers",
            "nearest_composer_accuracy": "Nearest composer correct", "copy_rate_4": "Copied 4-grams",
            "copy_rate_8": "Copied 8-grams", "copy_rate_16": "Copied 16-grams"}).round(3))
        st.caption("Copied n-grams: share of token n-grams that also occur in that composer's training pieces. "
                   "The n-gram's style comes largely from copying; the Transformer is novel but less composer-specific.")
    ca = real / "context_ablation.csv"
    if ca.exists():
        cdf = pd.read_csv(ca).groupby("window").median_ppl.agg(["mean", "std"]).round(1)
        with st.expander("Transformer context-length ablation (inference-time window, 3 seeds)"):
            st.dataframe(cdf.rename(columns={"mean": "Median perplexity (mean)", "std": "Std over seeds"}))
    ds = real / "dataset_stats.csv"
    if ds.exists():
        with st.expander("Dataset statistics (PianoCoRe subset)"):
            st.dataframe(pd.read_csv(ds).drop(columns=["median_bpm"]), hide_index=True)
            st.caption("Tempo is omitted: PianoCoRe files carry no tempo events, so tools report MIDI's default of 120 BPM.")


st.set_page_config(page_title="AI Piano Composer & Genre Lab", layout="wide")
st.title("AI Classical Piano Composer")

composer_tab, genre_tab = st.tabs(["Composer", "Genre classification lab"])

with composer_tab:
    composer_panel()
    render_composer_results()

with genre_tab:
    st.subheader("Music4All genre classification")
    render_dataset_panel()
    if not st.session_state["genre_use_precomputed"]:
        render_feature_panel()
    render_baseline_panel()
    render_comparison_panel()
    render_scaling_panel()
    render_augmentation_panel()
