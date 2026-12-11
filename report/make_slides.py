"""Build the composer presentation slides (python-pptx), styled like the genre slides.

Run: python report/make_slides.py   -> report/composer_slides.pptx
(requires python-pptx; convert to PDF with: soffice --headless --convert-to pdf)
"""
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
OUT = HERE / "composer_slides.pptx"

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
text(s, 0.7, 1.0, 5, 0.3, "AI CLASSICAL PIANO COMPOSER", 12, True, ACC)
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
s = new_slide("Data", "Real piano performances, split by piece", "PianoCoRe MIDI, fetched by HTTP range requests (no 2.9 GB download)")
tile(s, 0.5, 2.3, 3.9, 1.7, "Pieces", "408", "five composers")
tile(s, 4.72, 2.3, 3.9, 1.7, "Notes", "1.58 million", "performed MIDI notes")
tile(s, 8.93, 2.3, 3.9, 1.7, "Split", "By piece", "train / test, no leakage")
rows = [("Composer", "Train", "Test"), ("Bach", "89", "14"), ("Beethoven", "88", "17"), ("Chopin", "83", "18"),
        ("Mozart", "59", "11"), ("Debussy", "27", "2")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.5), Inches(4.3), Inches(6.2), Inches(2.0)).table
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = DARK if r == 0 else (TILE if r % 2 else BG)
        cell.text = v
        p = cell.text_frame.paragraphs[0]
        p.runs[0].font.size, p.runs[0].font.name = Pt(13), FONT
        p.runs[0].font.bold = r == 0
        p.runs[0].font.color.rgb = BG if r == 0 else DARK
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
text(s, 7.2, 4.4, 5.6, 1.8, "Pieces from the same work never appear in both train and test.\n\n"
     "Debussy has only 2 test pieces, so its numbers are anecdotal.", 15, False, GREY)
output_bar(s, "408 MIDI files, train and test sets per composer")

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
s = new_slide("Models", "Two generators, same tokens", "Both are trained once per composer and sampled with a creativity setting")
tile(s, 0.5, 2.1, 6.0, 2.0, "Baseline", "n-gram (Markov)",
     "One model per composer. Context orders 0 to 3 with back-off to shorter contexts.", 22)
tile(s, 6.83, 2.1, 6.0, 2.0, "Neural", "Composer-conditioned Transformer",
     "4 layers, width 256, 3.3 M parameters. A composer embedding is added at every position; "
     "four softmax heads predict the four token fields. Trained once in about 8 minutes on an Apple GPU.", 22)
img = png("architecture")
text(s, 0.5, 4.35, 5, 0.3, "Pipeline", 12, True, ACC)
s.shapes.add_picture(str(img), Inches(0.5), Inches(4.7), width=Inches(6.2))
text(s, 7.2, 4.8, 5.6, 1.5, "Creativity c in [0, 1] sets the sampling temperature T = 0.4 + 1.4c. "
     "For the n-gram, c also sets the chance of dropping to a shorter context.", 17, False, GREY)

# 6. results ----------------------------------------------------------------------------------
s = new_slide("Results", "The Transformer fits real music far better", "62 held-out pieces; lower perplexity is better")
tile(s, 0.5, 2.3, 3.9, 2.2, "Median perplexity", "497 vs 2,176", "Transformer vs best n-gram (order 1). Lower on all 62 pieces.", 28)
tile(s, 4.72, 2.3, 3.9, 2.2, "Composer recognition", "66.1% vs 64.5%", "Transformer 41/62, n-gram 40/62. Chance is 20%.", 28)
tile(s, 8.93, 2.3, 3.9, 2.2, "Generation time", "1 to 5 s", "for a 30-second piece", 28)
text(s, 0.5, 4.85, 12.3, 1.5, "Higher n-gram orders did worse than order 1 (2,176 → 2,639 at order 3): four-field tokens make long contexts sparse.\n\n"
     "Limitation: each model is a single training run with one seed and no error bars. The perplexity gap is large; "
     "the one-piece recognition difference is within noise.", 15, False, GREY)
output_bar(s, "Perplexity and recognition from one run; multi-seed runs are future work")

# 7. creativity -------------------------------------------------------------------------------
s = new_slide("Creativity", "One slider trades repetition for surprise", "150 generated 30-second n-gram pieces, 10 per composer per setting")
rows = [("Creativity", "Notes/s", "Distinct 3-patterns"), ("0.1", "8.76", "0.953"), ("0.5", "8.04", "0.987"),
        ("0.9", "7.33", "0.989"), ("Real pieces", "6.83", "0.954")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.5), Inches(2.4), Inches(5.6), Inches(2.4)).table
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = DARK if r == 0 else (TILE if r % 2 else BG)
        cell.text = v
        p = cell.text_frame.paragraphs[0]
        p.runs[0].font.size, p.runs[0].font.name = Pt(14), FONT
        p.runs[0].font.bold = r == 0
        p.runs[0].font.color.rgb = BG if r == 0 else DARK
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
text(s, 0.5, 5.0, 5.6, 1.4, "Higher creativity gives sparser, less repetitive music. At c = 0.1 the repetition level matches real pieces (0.953 vs 0.954).",
     15, False, GREY)
s.shapes.add_picture(str(png("pianoroll")), Inches(6.5), Inches(2.3), width=Inches(6.3))
text(s, 6.5, 6.05, 6.3, 0.3, "Generated pieces: Bach c=0.3, Chopin c=0.3 and c=0.9", 12, False, GREY)
output_bar(s, "Creativity changes density and repetition in a measurable way")

# 8. app --------------------------------------------------------------------------------------
s = new_slide("App walkthrough", "Compose a piece in the browser", "Open the Composer tab:  streamlit run app.py")
steps = [("1", "Choose", "Composer, length 10 to 120 s"), ("2", "Shape", "Creativity, tempo and seed"),
         ("3", "Pick model", "n-gram or Transformer"), ("4", "Compose", "Click “Compose”")]
for i, (n, big, sm) in enumerate(steps):
    x = 0.5 + i * 3.15
    tile(s, x, 2.3, 2.8, 2.0, f"Step {n}", big, sm, 24)
    if i < 3:
        arrow(s, x + 2.88, 3.2)
tile(s, 0.5, 4.55, 4.0, 1.6, "Listen", "Browser playback", None, 22)
tile(s, 4.67, 4.55, 4.0, 1.6, "Save", "MIDI download", None, 22)
tile(s, 8.83, 4.55, 4.0, 1.6, "See", "Piano-roll view", None, 22)
output_bar(s, "Same seed gives the same piece, so a demo is repeatable")

# 9. limits -----------------------------------------------------------------------------------
s = new_slide("Wrap-up", "What works, and what comes next")
tile(s, 0.5, 1.9, 6.0, 2.6, "Done", "End-to-end composer",
     "Real PianoCoRe data, n-gram and Transformer models, perplexity and recognition evaluation, creativity study and a working web app.", 22)
tile(s, 6.83, 1.9, 6.0, 2.6, "Limits and next steps", "Be honest about the evidence",
     "Single training run, Debussy has 2 test pieces, factorised sampling is less repetitive than real music. "
     "Next: multi-seed runs and a listening test.", 22)
text(s, 0.5, 5.0, 12.3, 1.0, "Thank you. Questions?", 28, True)

prs.save(OUT)
print("saved", OUT)
