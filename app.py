"""Minimal Streamlit layout for the AI Classical Piano Composer project."""

import streamlit as st

st.set_page_config(page_title="AI Piano Composer & Genre Lab", layout="wide")
st.title("AI Classical Piano Composer")

composer_tab, genre_tab = st.tabs(["Composer", "Genre classification lab"])

with composer_tab:
    st.subheader("Composer")

with genre_tab:
    st.subheader("Music4All genre classification")
    st.selectbox(
        "Genre",
        ["Classical", "Electronic", "Rock", "Jazz", "Hip-hop"],
        index=None,
        placeholder="Select a genre",
    )
