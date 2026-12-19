# AI Classical Piano Composer

**CSC 475 (Fall 2026) – Project Design Specification**

**Team:** Arvind Sharma (MADS, V01098252), Sunghun Cho (MADS, V01114159). Christopher Rudzki (undergraduate) was part of the original design specification but is no longer on the team; his work packages were redistributed (see *Final status*).

---

## Quick start

### Clone and run

Install Git and Python 3.11, then clone the repository and open the project folder.

```sh
git clone https://github.com/arvindxsharma/CSC-475-Project.git
cd CSC-475-Project
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux**

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) if Streamlit does not open your browser. Press Ctrl+C in the terminal to stop the app.

### Run the genre classification demo

1. Open the **Genre classification lab** tab.
2. Select **Use sample Music4All features** and click **Load dataset**. The bundled file contains features for 60 tracks across electronic, pop, and rock, so this demo requires no audio download.
3. Click **Run Naive Bayes** to train and evaluate the baseline.
4. Click **Compare five classifiers** to view accuracy, macro F1, and confusion matrices for the five models.

If you have Music4All audio locally, clear **Use sample Music4All features** and set **Music4All folder** to the folder containing `id_genres.csv` and the extracted `audios/` directory. Use **Genres to sample** to select how many genres to draw at random among those with local audio. **Tracks per genre (max)** caps the number of tracks in each selected genre. Click **Load dataset** to see the selected genres, then click **Extract features** before running Naive Bayes.

### Run the composer demo

1. Open the **Composer** tab.
2. Choose a composer, a length (10 to 120 s), a creativity level, a tempo and a seed. If `models/transformer.pt` exists, choose the model (n-gram or Transformer).
3. Click **Compose**, listen in the browser, download the MIDI file, and inspect the piano roll. The same seed gives the same piece.

The app uses `models/pianocore_model.pkl` (n-gram trained on real PianoCoRe) when it exists. Otherwise it trains a small model on a procedurally generated placeholder corpus and shows a warning. To rebuild the real models:

```sh
python scripts/prepare_pianocore.py          # fetch 408 MIDI files (5 composers) by HTTP range requests
python scripts/train_composer.py --midi-dir data/pianocore/midi --metadata data/pianocore/manifest.csv --out models/pianocore_model.pkl
python scripts/train_transformer.py          # about 8 minutes on an Apple GPU
python scripts/evaluate_composer.py          # held-out perplexity and composer recognition (n-gram)
python scripts/evaluate_transformer.py       # same, for the Transformer
python scripts/creativity_study.py           # 150 generated pieces, creativity vs. repetition
python scripts/transformer_seeds.py          # trains seeds 1-4 (about 8 min each) and evaluates all five seeds
python scripts/context_ablation.py           # Transformer context-length ablation (about 30 min)
python scripts/style_stats.py                # style histograms and novelty (copied n-grams), no classifier
python scripts/composer_scaling.py           # genre-lab scaling experiment on composer audio
python scripts/composer_augmentation.py      # genre-lab augmentation experiment on composer audio
python scripts/audio_composer_classifier.py  # independent audio check; reuses the genre lab (needs NUMBA_CPU_NAME=generic on some Macs; the script sets it)
```

Results are written to `results/real/`. The trained models, data and results are not stored in git.

### Run the listening test

```sh
python scripts/make_listening_clips.py   # 15 blind clips (5 composers x n-gram / Transformer / real) + answer key
streamlit run listening_test.py          # participants rate plausibility (1-5) and guess the composer
python scripts/analyze_listening.py      # means by source, guess accuracy, listener agreement
python scripts/dataset_stats.py          # PianoCoRe subset statistics and preprocessing timing
```

The clips and answer key are generated; the test was run with at least 10 listeners: the requested composer was identified for 80% of real clips, 40% of n-gram clips and 50% of Transformer clips (chance 20%). Response files are not committed (they are gitignored).

---

## Final status (December 2026)

The team is now two people, and the work was redivided: **Arvind Sharma owns everything related to the composer** (data preparation and tokenisation, n-gram baseline, Transformer, creativity control, evaluation, web app) and **Sunghun Cho owns the genre classification lab** (PI1 to PI5 of the Music4All pipeline). The original Chris work packages (data preparation, listening test) were absorbed by Arvind. The composer classifier (original WP6) is now implemented as an **independent audio check** that reuses Sunghun's genre-lab code unchanged (`scripts/audio_composer_classifier.py`); the blind listening test was run (see the status table).

| Component | Status |
|---|---|
| PianoCoRe data (408 pieces, 5 composers, split by piece) | Done |
| n-gram baseline with creativity control | Done |
| Composer-conditioned Transformer (3.3 M parameters) | Done |
| Held-out evaluation (62 test pieces) | Done: median perplexity 497 (Transformer) vs. 2,176 (best n-gram); composer recognition 66.1% vs. 64.5% (chance 20%); the Transformer comparison is repeated over five training seeds (`scripts/transformer_seeds.py`, results in `results/real/transformer_seeds_summary.json`) |
| Creativity study (150 generated pieces) | Done |
| Streamlit app (playback, MIDI download, piano roll, model choice) | Done |
| Genre classification lab (Music4All, PI1 to PI5) | Done (Sunghun) |
| Independent audio check (genre-lab features + classifiers trained on real pieces) | Done: SVM reaches 58% piece accuracy on real test pieces but recognises the requested composer in only 30% of generated pieces for both models (chance 20%) |
| Listening test (blind, 15 clips, at least 10 listeners) | Done: composer identified for 80% of real, 40% of n-gram and 50% of Transformer clips (chance 20%); raw response files are not committed |
| Side-by-side generation (two composers, same settings) and prompt continuation (upload a MIDI melody; either model continues it) | Done (app modes; test `test_prompt_continuation`) |
| Transformer context-length ablation (inference-time window, 3 seeds) | Done (`scripts/context_ablation.py`) |

Limitations: the n-gram and the audio check are single runs (only the Transformer has seeds); Debussy has only 2 test pieces; generated pieces are "recognised" by the same models that produced them, so that number is circular; Transformer perplexity is over a factorised distribution and is not strictly like-for-like with the n-gram.

---

## 1. Project Description

We are building a web application that generates short, original piano pieces in the style of a selected classical composer. The user chooses a composer, a length, and a creativity level, then listens to the result in the browser or downloads it as a MIDI file. The app is written in Python with Streamlit.

**Motivation.** Two years ago there was news that a previously unknown piece by Mozart had been discovered. That made us curious about a different question: can a model write completely *new* works in the style of Mozart, and of other famous composers?

**What the system does.**

1. Data preparation: read composer-labelled piano MIDI, quantise it, and convert it to model-readable tokens.
2. Composer-conditioned generation: a model that writes new music given a composer label, with a creativity control (sampling temperature).
3. Evaluation: check whether the output is both musically plausible and recognisably in the requested style, using objective metrics, a composer classifier, and a small listening test.
4. Web interface: a Streamlit app with in-browser playback and MIDI download.

The project also contains a Music4All genre-classification pipeline (audio features, classifier comparison, timing/scaling, data augmentation). This is a seperate component that trains on audio rather than MIDI. We included this because it exercises the same audio and evaluation tooling as the main composer, genre and style recognition are the tool we use to judge generated music, and it gives us a controlled setting to study augmentation (pitch shifting and time stretching).

---

## 2. Datasets

| Dataset | Used for | Details |
|---|---|---|
| **PianoCoRe** [1] | Composer-conditioned generation, composer classifier | 250,046 piano performance MIDI files of 5,625 pieces by 483 composers, with composer and composition metadata (metadata.csv, composers.csv) and tiered subsets (C, deduplicated B, aligned A/A\*). Released on Zenodo under CC BY-NC-SA 4.0 (non-commercial research use). |
| **Music4All** [2] | Genre classification | 109,269 songs with metadata, tags, genre information and 30-second audio clips. Access is obtained from the dataset authors. |
| MAESTRO [7], GiantMIDI-Piano [20] | Optional extra piano data and comparison | Large piano MIDI corpora; PianoCoRe already unifies several open corpora, so these are only used if we need extra material or a comparison. |

PianoCoRe lists composer names in 'Last,_First' form, so we will normalise names and keep only composers with enough pieces (target: at least 5 composers with 100 or more distinct pieces each).

---

## 3. Tools

| Tool | Purpose |
|---|---|
| Python 3.13 | Main language |
| Streamlit | Web interface, playback, MIDI download |
| mido, pretty_midi [9] | MIDI reading and writing |
| MidiTok [8] | MIDI tokenisation schemes (REMI, Compound Word) for the Transformer |
| PyTorch | Transformer training (planned) |
| librosa [10] | Audio loading, features, pitch shifting, time stretching |
| scikit-learn [11] | Naive Bayes, logistic regression, k-NN, SVM, random forest, metrics |
| matplotlib | Plots and confusion matrices |
| pytest | Automated tests |
| GitHub | Repository for code and this README |

---

## 4. Method and Design

### 4.1 Music generation

**Representation.** Notes are quantised to a 16th-note grid. Each note becomes a token of four values relative to the previous note: pitch interval, gap since the previous onset, duration, and a velocity bucket. Relative pitch makes the representation transposition-invariant. The Transformer stage will compare this scheme with MidiTok's REMI [8].

**Models.**

- Baseline (planned): a per-composer n-gram model with back-off, in the tradition of statistical music generation. Creativity maps to sampling temperature (0.4 to 1.8) and the probability of dropping to a shorter context.
- Main model (planned): a decoder-only Transformer over the same token vocabulary, conditioned on a composer token, following Music Transformer [3] and Pop Music Transformer [4].

**Evaluation.** Generated pieces are judged by (1) objective statistics (pitch-class histogram distance, rhythm and interval distributions compared to the real composer's pieces), (2) a composer classifier trained on PianoCoRe and applied to generated pieces (checking for the "horse" problem described in [16]), and (3) a small blind listening test.

### 4.2 Genre classification

**Representation and data preparation.** Music4All audio clips are converted into 68 features (MFCC, chroma, spectral contrast and shape, zero-crossing rate, RMS, and tempo). The data are split into 75% training and 25% testing with stratification.

**Models and evaluation.** Five classifiers—Naive Bayes, logistic regression, k-NN, SVM, and random forest—are trained and evaluated on the same split. Their performance is compared using accuracy, macro F1, and confusion matrices.

**Timing and scaling.** Training and prediction times are measured using 10%, 25%, 50%, and 100% of the training data, while keeping the test set fixed.

**Data augmentation.** Pitch shifting by ±2 semitones and time stretching with rates of 0.9 and 1.1 are applied only to training tracks, after the split. Models trained with and without augmentation are evaluated on the same untouched test tracks.

---

## 5. Timeline

Dates after Oct 15 are our own plan and should be adjusted to the course calendar.

| Dates (2026) | Objective |
|---|---|
| Oct 16 – 25 | Obtain PianoCoRe and Music4All; inspect metadata; choose composers and subset; real-data loaders working |
| Oct 26 – Nov 8 | Tokenised PianoCoRe dataset (Chris); n-gram baseline trained on real data (Arvind); Music4All feature extraction and five-classifier comparison (Sunghun) |
| Nov 9 – 22 | Transformer training and generation (Arvind); timing/scaling, augmentation study and composer classifier (Sunghun); listening-test design and clip selection (Chris) |
| Nov 23 – Dec 1 | Objective metrics (Sunghun); listening test run (Chris); app polish (Arvind) |
| Dec 2 – 8 | Final experiments, writing the final report in ISMIR format, demo |
---

## 6. Related Work

**Symbolic music generation.** Early statistical approaches model music as Markov or n-gram sequences; our baseline follows this line and is a deliberately simple reference point. Deep learning has since become dominant, as surveyed by Briot, Hadjeres and Pachet [17]. Models such as DeepBach [18] generate music in a specific composer's style (Bach chorales) and allow user steering. For piano, Transformer models capture longer structure: Music Transformer [3] uses relative attention to model expressive piano music, Pop Music Transformer [4] introduces beat-based tokens, and Compound Word Transformer [5] reduces sequence length by grouping tokens. Oore et al. [6] and the MAESTRO dataset [7] address expressive performance. MidiTok [8] provides reusable tokenisers for these schemes. Unlike much of this work, we condition generation on a *selectable composer* across many composers, and expose the choice and a creativity control through a simple web interface.

**Datasets.** MAESTRO [7] provides about 200 hours of virtuoso piano recordings aligned with MIDI, and GiantMIDI-Piano [20] provides transcribed classical piano MIDI. PianoCoRe [1] combines and refines several corpora into the largest composer-annotated piano MIDI collection, which is why we choose it. For audio genre classification, Music4All [2] offers 30-second clips with genre tags for over 100,000 songs.

**Genre classification and augmentation.** Genre classification from audio features goes back to Tzanetakis and Cook [12], who used timbral, rhythmic and pitch features with simple classifiers; our feature set and classifier comparison follow this tradition using librosa [10] and scikit-learn [11]. Deep learning approaches are reviewed in [19]. Data augmentation by pitch shifting and time stretching has been shown to help in singing-voice detection [15], environmental sound classification [13], and has a general framework for music [14]. We test whether it helps our feature-based classifiers.

**Evaluation caveats.** Sturm [16] shows that high accuracy in music classification can come from confounds rather than musical understanding. We therefore evaluate the composer classifier on held-out pieces, split by piece rather than by performance (PianoCoRe contains many performances of the same piece), and complement it with human listening.

---

## 7. Team Roles and Workload

The two MADS students take on more of the project than the undergraduate teammate. We split the work into work packages (WP) so that each person owns a clear, independent part with a defined hand-off to the others.

| Work package | Owner |
|---|---|
| WP1: PianoCoRe data preparation and tokenisation | Chris |
| WP2: n-gram baseline generator on real data | Arvind |
| WP3: Transformer generator, composer conditioning, creativity control | Arvind |
| WP4: Streamlit web app, playback, MIDI download | Arvind |
| WP5: Music4All genre classification, timing/scaling, augmentation | Sunghun |
| WP6: Composer classifier and objective style metrics (evaluation) | Sunghun |
| WP7: Listening test (design, run, analysis) | Chris |
| WP8: README, progress and final report | Shared; Arvind edits, each member writes their own section |


1. Chris delivers a tokenised, split-by-piece PianoCoRe dataset (a documented file format and loader) by Nov 8; Arvind's and Sunghun's models train on it.
2. Until then, Arvind and Sunghun will use a small hand-picked set of real MIDI files so they are not blocked.
3. Sunghun delivers the composer classifier and metric scripts by Nov 22; Chris uses the metrics to choose clips for the listening test.


## 8. Individual objective

### Arvind Sharma
---

**Objective 1: implement a composer-conditioned piano generation system**

- PI1 (basic): train the n-gram baseline on real PianoCoRe data for at least 5 composers and generate pieces for each, saved as valid MIDI files
- PI2 (basic): implement the creativity control (temperature and back-off) and show that the same seed reproduces the same piece
- PI3 (expected): train a Transformer on the tokenised PianoCoRe data with a composer conditioning token and generate pieces for all selected composers
- PI4 (expected): compare the n-gram baseline and the Transformer using perplexity on held-out pieces and the objective style metrics
- PI5 (advanced): study how creativity level and context length affect repetition, pitch-class distribution and the composer classifier's confidence

**Objective 2: build the web application**

- PI1 (basic): Streamlit app where the user selects composer, length and creativity and generates a piece
- PI2 (basic): in-browser playback and MIDI file download of the generated piece
- PI3 (expected): show a piano-roll visualisation and display which model and dataset produced the piece
- PI4 (expected): cache models and keep generation time under 10 seconds for a 30-second piece, measured and reported
- PI5 (advanced): add side-by-side generation for two composers from the same seed and a "continue this melody" option from an uploaded MIDI prompt

### Sunghun Cho
---

**Objective 1: implement a functional genre classification system for the Music4All dataset**

- PI1 (basic): load and process the Music4All dataset including audio
- PI2 (basic): train a Naive Bayes classifier for genre prediction
- PI3 (expected): compare different classifiers in terms of classification accuracy and show the corresponding confusion matrices
- PI4 (expected): calculate timing statistics for training and prediction for each classifier, and run different subsets of the dataset to get a better sense of scaling
- PI5 (advanced): implement data augmentation by pitch shifting and time stretching and see how it affects training and prediction

**Objective 2: build the evaluation framework for generated music (composer classifier and objective metrics)**

- PI1 (basic): extract pitch-class, interval and rhythm features from PianoCoRe MIDI for the selected composers
- PI2 (basic): train a baseline classifier that predicts composer, with train/test split by piece
- PI3 (expected): compare at least three classifiers, report accuracy and confusion matrices, and implement objective metrics (pitch-class histogram, interval histogram, note-duration distribution) for real and generated pieces
- PI4 (expected): apply the classifier and metrics to generated pieces from the n-gram and Transformer models and report how often the intended composer is recognised
- PI5 (advanced): test robustness with transposition augmentation and a held-out-composer analysis, and measure novelty (longest note sequence copied from the training pieces), discussing the "horse" risk [16]

### Christopher Rudzki
---

**Objective 1: prepare the PianoCoRe data for modelling**

- PI1 (basic): download PianoCoRe and load 'metadata.csv'; report counts of pieces and performances per composer
- PI2 (basic): select composers and a subset, filter by the dataset's quality labels, and parse the MIDI files into notes
- PI3 (expected): tokenise the data (our relative-pitch scheme and MidiTok REMI) with a train/validation/test split by piece
- PI4 (expected): report dataset statistics (duration, note count, pitch range, tempo) and timing for preprocessing on subsets of the data
- PI5 (advanced): implement data augmentation (transposition and tempo scaling) and measure its effect on baseline model perplexity

**Objective 2: run a listening test on the generated music**

- PI1 (basic): select generated clips (several per composer, plus real excerpts as a reference) and prepare them as audio files
- PI2 (basic): build a simple blind rating form (plausibility and "which composer does this sound like") that works in a web browser
- PI3 (expected): run the test with at least 10 participants and collect the results in a table
- PI4 (expected): analyse the ratings (mean scores per composer and per model, agreement between listeners) and present them in plots
- PI5 (advanced): relate the listening scores to the objective metrics and the composer classifier from Sunghun's evaluation framework, and report where they agree or disagree


## Bibliography

[1] I. Borovik. PianoCoRe: Combined and Refined Piano MIDI Dataset. *Transactions of the International Society for Music Information Retrieval*, 9(1):144–163, 2026. https://doi.org/10.5334/tismir.333

[2] I. A. P. Santana, F. Pinhelli, J. Donini, L. G. Catharin, R. B. Mangolin, Y. M. e G. da Costa, V. D. Feltrim, and M. A. Domingues. Music4All: A new music database and its applications. In *Proc. International Conference on Systems, Signals and Image Processing (IWSSIP)*, 2020.

[3] C.-Z. A. Huang, A. Vaswani, J. Uszkoreit, N. Shazeer, I. Simon, C. Hawthorne, A. M. Dai, M. D. Hoffman, M. Dinculescu, and D. Eck. Music Transformer: Generating music with long-term structure. In *Proc. International Conference on Learning Representations (ICLR)*, 2019.

[4] Y.-S. Huang and Y.-H. Yang. Pop Music Transformer: Beat-based modeling and generation of expressive pop piano compositions. In *Proc. ACM International Conference on Multimedia*, 2020.

[5] W.-Y. Hsiao, J.-Y. Liu, Y.-C. Yeh, and Y.-H. Yang. Compound Word Transformer: Learning to compose full-song music over dynamic directed hypergraphs. In *Proc. AAAI Conference on Artificial Intelligence*, 2021.

[6] S. Oore, I. Simon, S. Dieleman, D. Eck, and K. Simonyan. This time with feeling: Learning expressive musical performance. *Neural Computing and Applications*, 32:955–967, 2020.

[7] C. Hawthorne, A. Stasyuk, A. Roberts, I. Simon, C.-Z. A. Huang, S. Dieleman, E. Elsen, J. Engel, and D. Eck. Enabling factorized piano music modeling and generation with the MAESTRO dataset. In *Proc. ICLR*, 2019.

[8] N. Fradet, J.-P. Briot, F. Chhel, A. El Fallah Seghrouchni, and N. Gutowski. MidiTok: A Python package for MIDI file tokenization. In *Extended Abstracts for the Late-Breaking Demo Session of the 22nd International Society for Music Information Retrieval Conference (ISMIR)*, 2021.

[9] C. Raffel and D. P. W. Ellis. Intuitive analysis, creation and manipulation of MIDI data with pretty_midi. In *ISMIR Late-Breaking and Demo Papers*, 2014.

[10] B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, and O. Nieto. librosa: Audio and music signal analysis in Python. In *Proc. Python in Science Conference (SciPy)*, 2015.

[11] F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12:2825–2830, 2011.

[12] G. Tzanetakis and P. Cook. Musical genre classification of audio signals. *IEEE Transactions on Speech and Audio Processing*, 10(5):293–302, 2002.

[13] J. Salamon and J. P. Bello. Deep convolutional neural networks and data augmentation for environmental sound classification. *IEEE Signal Processing Letters*, 24(3):279–283, 2017.

[14] B. McFee, E. J. Humphrey, and J. P. Bello. A software framework for musical data augmentation. In *Proc. ISMIR*, 2015.

[15] J. Schlüter and T. Grill. Exploring data augmentation for improved singing voice detection with neural networks. In *Proc. ISMIR*, 2015.

[16] B. L. Sturm. A simple method to determine if a music information retrieval system is a "horse". *IEEE Transactions on Multimedia*, 16(6):1636–1644, 2014.

[17] J.-P. Briot, G. Hadjeres, and F.-D. Pachet. *Deep Learning Techniques for Music Generation*. Springer, 2020.

[18] G. Hadjeres, F. Pachet, and F. Nielsen. DeepBach: A steerable model for Bach chorales generation. In *Proc. International Conference on Machine Learning (ICML)*, 2017.

[19] K. Choi, G. Fazekas, K. Cho, and M. Sandler. A tutorial on deep learning for music information retrieval. arXiv:1709.04396, 2017.

[20] Q. Kong, B. Li, J. Chen, and Y. Wang. GiantMIDI-Piano: A large-scale MIDI dataset for classical piano music. *Transactions of the International Society for Music Information Retrieval*, 5(1):87–98, 2022.
