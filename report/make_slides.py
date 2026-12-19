"""Build the composer presentation slides (python-pptx), styled like the genre slides.

Run: python report/make_slides.py   -> report/composer_slides.pptx
(requires python-pptx; convert to PDF with: soffice --headless --convert-to pdf)
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).parent
FIG = HERE / "figs"
FULL = os.environ.get("FULL") == "1"   # FULL=1: intro + composer + genre slides + demo video + closing
OUT = HERE / ("CSC475_Final_Presentation.pptx" if FULL else "composer_slides.pptx")
GENRE_PDF = Path.home() / "Downloads" / "AI Classical Piano Composer — Genre Classification Lab.pdf"
DEMO_URL = "https://drive.google.com/file/d/1c2H78hQ7jQi2cgfrNa_n-ygh0hgsqJiJ/view?usp=sharing"

BG, DARK, TILE = RGBColor(0xF5, 0xF3, 0xEB), RGBColor(0x13, 0x38, 0x2B), RGBColor(0xE4, 0xEB, 0xDF)
ACC, GREY, LIGHT = RGBColor(0x1B, 0x5E, 0x3F), RGBColor(0x55, 0x66, 0x5D), RGBColor(0x99, 0xB6, 0xA6)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def png(name, dpi=300):
    out = FIG / f"_{name}.png"
    if not out.exists():
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", str(FIG / f"{name}.pdf"), str(out)[:-4]], check=True)
    return out


def text(slide, x, y, w, h, s, size=14, bold=False, color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
        r.font.color.rgb = color
    return tb


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def new_slide(eyebrow, title, sub=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    text(s, 0.5, 0.45, 9, 0.3, eyebrow, 12, True, ACC)
    text(s, 0.5, 0.85, 12.3, 0.7, title, 32, True)
    if sub:
        text(s, 0.5, 1.6, 12.3, 0.4, sub, 16, False, GREY)
    return s


def tile(slide, x, y, w, h, label, big, small=None, big_size=24):
    rect(slide, x, y, w, h, TILE)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.3, label, 12, True, ACC)
    text(slide, x + 0.25, y + 0.55, w - 0.5, 0.7, big, big_size, True)
    if small:
        text(slide, x + 0.25, y + 0.55 + big_size / 72 * 1.6, w - 0.5, h - 1.3, small, 14, False, GREY)


def output_bar(slide, msg, y=6.45):
    rect(slide, 0.5, y, 12.33, 0.55, TILE)
    text(slide, 0.75, y + 0.16, 1.0, 0.3, "OUTPUT", 11, True, ACC)
    text(slide, 1.85, y + 0.14, 10.8, 0.3, msg, 15, True)


def arrow(slide, x, y):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(0.35), Inches(0.3))
    a.fill.solid(); a.fill.fore_color.rgb = LIGHT; a.line.fill.background(); a.shadow.inherit = False


# 0. introduction (full deck only) -------------------------------------------------------------
if FULL:
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
    rect(s, 8.2, 0, 5.133, 7.5, DARK)
    random.seed(9)
    for gy in (1.5, 3.0, 4.5, 6.0):
        rect(s, 8.2, gy, 5.133, 0.012, RGBColor(0x2C, 0x55, 0x45))
    xx = 8.5
    while xx < 13.0:
        yy = random.uniform(1.3, 5.7); hh = random.uniform(0.25, 0.9)
        rect(s, xx, yy, 0.07, hh, random.choice([LIGHT, RGBColor(0x7F, 0xBF, 0x6A), RGBColor(0xE6, 0xF5, 0xB0)]))
        xx += 0.115
    text(s, 0.7, 0.8, 7, 0.3, "CSC 475  /  FALL 2026  /  UNIVERSITY OF VICTORIA", 12, True, ACC)
    text(s, 0.7, 1.7, 7.2, 1.9, "AI Classical\nPiano Composer", 46, True)
    text(s, 0.7, 3.75, 7.2, 0.5, "Composer generation and genre classification", 18, False, GREY)
    rect(s, 0.7, 4.7, 7.0, 0.012, LIGHT)
    text(s, 0.7, 4.95, 3.4, 0.3, "Arvind Sharma", 18, True)
    text(s, 0.7, 5.3, 3.4, 0.3, "V01098252", 14, False, GREY)
    text(s, 0.7, 5.65, 3.4, 0.3, "Composer generation and web app", 12, False, GREY)
    text(s, 4.2, 4.95, 3.5, 0.3, "Sunghun Cho", 18, True)
    text(s, 4.2, 5.3, 3.5, 0.3, "V01114159", 14, False, GREY)
    text(s, 4.2, 5.65, 3.5, 0.3, "Genre classification lab", 12, False, GREY)

if FULL:
    # combined agenda (replaces both the composer agenda and the genre agenda)
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = DARK
    text(s, 0.9, 0.9, 4.5, 0.8, "Agenda", 38, True, BG)
    text(s, 0.9, 1.7, 4.5, 0.4, "Composer, genre lab and demo", 16, False, LIGHT)
    cols = [("PART 1  /  COMPOSER  /  ARVIND", ["Real data: PianoCoRe MIDI", "Two models: n-gram and Transformer",
                                               "Results on held-out pieces", "Creativity control", "App walkthrough"]),
            ("PART 2  /  GENRE LAB  /  SUNGHUN", ["Load data and extract features", "Train and compare classifiers",
                                                  "Compare training sizes", "Run audio augmentation", "Demo video"])]
    for c, (head, items_) in enumerate(cols):
        x0 = 5.6 + c * 3.8
        text(s, x0, 0.9, 3.6, 0.3, head, 11, True, RGBColor(0x7F, 0xBF, 0x6A))
        for i, it in enumerate(items_):
            y0 = 1.55 + i * 1.0
            text(s, x0, y0, 0.6, 0.4, f"{i + 1 + c * 5:02d}", 18, True, LIGHT)
            text(s, x0 + 0.65, y0 + 0.03, 2.95, 0.7, it, 15, True, BG)

# 1. title ------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
rect(s, 6.75, 0, 6.583, 7.5, DARK)
random.seed(4)
for gy in (1.5, 3.0, 4.5, 6.0):
    rect(s, 6.75, gy, 6.583, 0.012, RGBColor(0x2C, 0x55, 0x45))
x = 7.15
while x < 12.9:  # little piano-roll "notes"
    y = random.uniform(1.4, 5.6); h = random.uniform(0.25, 0.9)
    rect(s, x, y, 0.07, h, random.choice([LIGHT, RGBColor(0x7F, 0xBF, 0x6A), RGBColor(0xE6, 0xF5, 0xB0)]))
    x += 0.115
text(s, 0.7, 1.0, 5, 0.3, "PART 1  /  COMPOSER" if FULL else "AI CLASSICAL PIANO COMPOSER", 12, True, ACC)
text(s, 0.7, 2.55, 5.8, 1.7, "Composer\nStudio", 44, True)
text(s, 0.7, 4.45, 5.8, 0.4, "Style-conditioned piano generation", 18, False, GREY)
text(s, 0.7, 6.0, 5, 0.3, "Arvind Sharma", 16, True)
text(s, 0.7, 6.35, 5, 0.3, "CSC 475  /  Fall 2026", 12, False, GREY)

# 2. agenda -----------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
text(s, 0.7, 0.8, 4, 0.5, "Agenda", 34, True)
text(s, 0.7, 1.4, 4, 0.4, "Composer walkthrough", 16, False, GREY)
items = ["Real data: PianoCoRe MIDI", "Turn notes into tokens", "Two models: n-gram and Transformer",
         "Results on held-out pieces", "Creativity control", "App walkthrough and demo"]
for i, it in enumerate(items):
    y = 1.0 + i * 0.95
    text(s, 6.2, y, 0.8, 0.5, f"{i + 1:02d}", 26, True, LIGHT)
    text(s, 7.2, y + 0.05, 5.6, 0.5, it, 20, True)

# 3. data -------------------------------------------------------------------------------------
s = new_slide("Data", "Real piano music")
tile(s, 0.5, 2.3, 3.9, 2.2, "Pieces", "408", "real piano pieces", 36)
tile(s, 4.72, 2.3, 3.9, 2.2, "Composers", "5", "Bach, Beethoven, Chopin, Mozart, Debussy", 36)
tile(s, 8.93, 2.3, 3.9, 2.2, "Notes", "1.6 million", "to learn from", 36)
text(s, 0.5, 5.0, 12.3, 0.6, "346 pieces to train on, 62 kept aside for testing.", 20, False, GREY)
output_bar(s, "Test pieces are never used for training")

# 4. tokens -----------------------------------------------------------------------------------
s = new_slide("Tokens", "Turn notes into four-part tokens", "Every note becomes one token on a 16th-note grid")
w = 2.85
for i, (lab, big, sm) in enumerate([("Pitch step", "±24", "semitone leap from the previous note"),
                                    ("Onset gap", "0 to 16", "sixteenth notes since the previous onset"),
                                    ("Duration", "1 to 32", "sixteenth notes"),
                                    ("Velocity", "8 levels", "how hard the key is struck")]):
    tile(s, 0.5 + i * (w + 0.31), 2.4, w, 2.3, lab, big, sm)
text(s, 0.5, 5.1, 12.3, 1.0, "Pitch is stored as a step, so a piece sounds the same in any key: the model learns "
     "melodic shapes, not absolute notes. Generated pitches are folded into MIDI 36 to 96.", 16, False, GREY)
output_bar(s, "213,248 possible tokens; transposition-invariant")

# 5. models -----------------------------------------------------------------------------------
s = new_slide("Models", "Two ways to write music")
tile(s, 0.5, 2.3, 6.0, 2.6, "Simple", "n-gram", "Guesses the next note from the last few notes.", 36)
tile(s, 6.83, 2.3, 6.0, 2.6, "Neural network", "Transformer", "Learns from all five composers in one model.", 36)
text(s, 0.5, 5.3, 12.3, 0.6, "Creativity slider: low is safe, high is more surprising.", 20, False, GREY)
output_bar(s, "Both models write notes one at a time")

# 6. results ----------------------------------------------------------------------------------
s = new_slide("Results", "The Transformer is better", "Tested on 62 pieces it never saw")
tile(s, 0.5, 2.3, 3.9, 2.4, "Perplexity (lower is better)", "499 vs 2,176", "Transformer (5 runs) vs n-gram", 30)
tile(s, 4.72, 2.3, 3.9, 2.4, "Guess the composer", "64% vs 65%", "Chance would be 20%", 30)
tile(s, 8.93, 2.3, 3.9, 2.4, "Speed", "1 to 5 seconds", "for a 30-second piece", 30)
text(s, 0.5, 5.1, 12.3, 0.6, "The Transformer was trained 5 times: 499 \u00b1 13. The composer-guess gap is within noise.", 18, False, GREY)
output_bar(s, "Much better fit, about the same composer guessing")

# 6b. who is recognised ----------------------------------------------------------------------
def confusion_png():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    real = HERE.parent / "results" / "real"
    ng = json.loads((real / "heldout_summary.json").read_text())
    comps = list(ng["confusion"])
    mats = {"n-gram": np.array([[ng["confusion"][r][c] for c in comps] for r in comps])}
    d = pd.read_csv(real / "transformer_per_piece.csv")
    mats["Transformer"] = pd.crosstab(d.composer, d.pred).reindex(index=comps, columns=comps, fill_value=0).to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.1), facecolor="#F5F3EB")
    for ax, (name, m) in zip(axs, mats.items()):
        pct = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(pct, vmin=0, vmax=1, cmap="Greens")
        ax.set(title=f"{name}  ({np.trace(m)}/{m.sum()} correct)", xlabel="Predicted", ylabel="True",
               xticks=range(5), yticks=range(5), xticklabels=comps, yticklabels=comps)
        ax.tick_params(axis="x", rotation=40)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, m[i, j], ha="center", va="center", color="white" if pct[i, j] > .5 else "black")
    plt.tight_layout()
    out = FIG / "_cm.png"; fig.savefig(out, dpi=200, facecolor=fig.get_facecolor()); plt.close(fig)
    return out


s = new_slide("Results", "Guessing the composer", "Which composer's model fits each piece best?")
s.shapes.add_picture(str(confusion_png()), Inches(0.5), Inches(2.2), height=Inches(4.1))
text(s, 10.4, 2.5, 2.5, 3.5, "About 2 out of 3 are right.\n\nMozart is often mixed up with Beethoven.", 16, False, GREY)
output_bar(s, "n-gram 64.5%, Transformer 60 to 66% over 5 runs: about the same")

# 7. creativity -------------------------------------------------------------------------------
s = new_slide("Creativity", "The creativity slider", "150 pieces written at three settings")
rows = [("Setting", "Notes per second", "New patterns"), ("Low (0.1)", "8.8", "0.95"), ("Medium (0.5)", "8.0", "0.99"),
        ("High (0.9)", "7.3", "0.99"), ("Real music", "6.8", "0.95")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.5), Inches(2.4), Inches(5.6), Inches(2.4)).table
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = DARK if r == 0 else (TILE if r % 2 else BG)
        cell.text = v
        p = cell.text_frame.paragraphs[0]
        p.runs[0].font.size, p.runs[0].font.name = Pt(15), FONT
        p.runs[0].font.bold = r == 0
        p.runs[0].font.color.rgb = BG if r == 0 else DARK
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
text(s, 0.5, 5.1, 5.6, 1.0, "Higher creativity: fewer notes and less repetition.", 18, False, GREY)
s.shapes.add_picture(str(png("pianoroll")), Inches(6.5), Inches(2.3), width=Inches(6.3))
output_bar(s, "Low is safe. High is more surprising.")

# 7b. linking the two parts ---------------------------------------------------------------------
s = new_slide("Link", "Linking the composer and the genre lab", "Sunghun's audio tools judge my generated music")
tile(s, 0.5, 2.3, 3.9, 2.4, "Genre lab code, reused", "68 features", "Plus his 5 classifiers, trained on real pieces only", 30)
tile(s, 4.72, 2.3, 3.9, 2.4, "Real test pieces", "58%", "Right composer (chance 20%)", 30)
tile(s, 8.93, 2.3, 3.9, 2.4, "Generated pieces", "30%", "Both models (chance 20%)", 30)
text(s, 0.5, 5.1, 12.3, 0.9, "Audio classifier: little composer style. Human listeners: 80% real, 40% n-gram, 50% Transformer.", 18, False, GREY)
output_bar(s, "An independent check changed the conclusion")

# 7c. novelty ----------------------------------------------------------------------------------
s = new_slide("Style", "Does it copy?", "Share of 4-note patterns that also appear in the training pieces")
tile(s, 0.5, 2.3, 3.9, 2.4, "Real test pieces", "1.7%", None, 36)
tile(s, 4.72, 2.3, 3.9, 2.4, "n-gram", "82%", "Mostly copied", 36)
tile(s, 8.93, 2.3, 3.9, 2.4, "Transformer", "0.1%", "New, but less composer-like", 36)
text(s, 0.5, 5.1, 12.3, 0.9, "The n-gram looks like the composer because it copies.", 18, False, GREY)
output_bar(s, "Style by copying, or novelty without style")

# 8. app --------------------------------------------------------------------------------------
s = new_slide("App", "Make a piece in the browser")
for i, (n, big, sm) in enumerate([("1", "Choose", "a composer"), ("2", "Set", "length and creativity"), ("3", "Press", "Compose")]):
    x = 0.5 + i * 4.3
    tile(s, x, 2.3, 3.7, 1.9, f"Step {n}", big, sm, 30)
    if i < 2:
        arrow(s, x + 3.78, 3.1)
tile(s, 0.5, 4.5, 3.9, 1.5, "Listen", "Play it", None, 26)
tile(s, 4.72, 4.5, 3.9, 1.5, "Save", "Download MIDI", None, 26)
tile(s, 8.93, 4.5, 3.9, 1.5, "See", "Piano roll", None, 26)
output_bar(s, "Also: two composers side by side, or continue your own MIDI melody")

# 9. limits -----------------------------------------------------------------------------------
s = new_slide("Summary", "Summary")
tile(s, 0.5, 2.0, 6.0, 2.6, "Done", "A working composer", "Real data, two models and a web app.", 32)
tile(s, 6.83, 2.0, 6.0, 2.6, "Next", "More testing", "A bigger listening test, and a richer audio judge.", 32)
if not FULL:
    text(s, 0.5, 5.0, 12.3, 1.0, "Thank you. Questions?", 28, True)

if FULL:
    # Sunghun's genre slides, inserted as full-slide images
    if GENRE_PDF.exists():
        subprocess.run(["pdftoppm", "-r", "160", "-png", str(GENRE_PDF), str(FIG / "_genre")], check=True)
        for img in sorted(FIG.glob("_genre-*.png")):
            if img.stem.endswith("-2"):   # his agenda slide: replaced by the combined agenda
                continue
            g = prs.slides.add_slide(BLANK)
            g.shapes.add_picture(str(img), 0, 0, width=prs.slide_width, height=prs.slide_height)
    # demo video
    s = new_slide("Demo", "Demo video", "A recorded walkthrough of the app: composing a piece and running the genre lab")
    rect(s, 0.5, 2.5, 12.33, 2.1, TILE)
    text(s, 0.8, 2.75, 3, 0.3, "WATCH", 12, True, ACC)
    tb = text(s, 0.8, 3.15, 11.7, 0.6, DEMO_URL, 20, True, ACC)
    tb.text_frame.paragraphs[0].runs[0].hyperlink.address = DEMO_URL
    text(s, 0.8, 3.95, 11.7, 0.4, "Google Drive link (click to open)", 14, False, GREY)
    text(s, 0.5, 5.0, 12.3, 1.0, "Live app:  streamlit run app.py   (Composer tab and Genre classification lab tab)", 16, False, GREY)
    # closing
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = DARK
    text(s, 0.9, 2.6, 11.5, 1.0, "Thank you. Questions?", 44, True, BG)
    text(s, 0.9, 3.9, 11.5, 0.5, "Arvind Sharma (V01098252)   ·   Sunghun Cho (V01114159)", 18, False, LIGHT)
    text(s, 0.9, 4.4, 11.5, 0.5, "AI Classical Piano Composer  ·  CSC 475  ·  Fall 2026", 14, False, LIGHT)

if FULL:
    # Keep the talk to about 15 minutes: drop the composer agenda, divider and token slides
    # (token details are summarised on the models slide).
    skip = ("Composer walkthrough", "Style-conditioned piano generation", "Turn notes into four-part tokens")
    ids = prs.slides._sldIdLst
    for sld_id, slide in list(zip(list(ids), list(prs.slides))):
        txt = " ".join(sh.text_frame.text for sh in slide.shapes if sh.has_text_frame)
        if any(k in txt for k in skip):
            prs.part.drop_rel(sld_id.rId)
            ids.remove(sld_id)

prs.save(OUT)
print("saved", OUT)
