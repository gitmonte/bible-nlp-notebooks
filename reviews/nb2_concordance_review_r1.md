VERDICT: PASS

| # | Item | Result | Evidence |
|---|------|--------|----------|
| 1 | Runs start to finish | PASS | `.venv/bin/python notebooks/nb2_concordance.py` exited 0 (wall 1m10s, notebook `runtime_sec` 61.2). `.venv/bin/marimo export html notebooks/nb2_concordance.py -o exports/nb2_concordance.html` exited 0 (wall 1m6s, `runtime_sec` 58.5). Stdout has the self-checks, 31,102 verses, and the final metrics JSON. The HTML export has no traceback. Cache load only: `tokens 915,474 verses 31,102` from `data/cache/spacy_tokens.parquet`. |
| 2 | micrograd and PyTorch twin | PASS | `train_micrograd` builds `MLP(n_in, [4, 2])` (ReLU hidden, linear output). `build_torch` is `Linear → ReLU → Linear` and copies those initial weights and biases in neuron order, after the same `INIT_SCALE` of 0.2. Both use full-batch SGD and the mean, over verses, of the sum of squared errors on prayer and sin. Joshua picked lr 0.2 and epoch 8; the twin is trained at that lr for the same 8 epochs. `loss_max_abs_diff` is 8.882e-16 (train and Joshua tune). The notebook raises if that gap exceeds `1e-4`. `check_twin` also checks a 2-epoch toy forward pass before the real fit. |
| 3 | Loss curves (train and tune) | PASS | The `loss_table` cell plots micrograd train, micrograd tune (Joshua), PyTorch train, and PyTorch tune on one axes titled "Same network, two libraries". The HTML export contains that figure as one `image/png`. The per-epoch table is under "Loss comparison". Epoch 1 train MSE is 0.3479 (before the step). Epoch 8 train is 0.2757 and Joshua tune is 0.0769. The two libraries overlap. |
| 4 | Acts test metrics, baseline, no leakage | PASS | Constants: train `Gen`+`Exod`, tune `Josh`, test `Acts`. `select_lemmas` keeps Genesis and Exodus verses only. `fit_models` ranks learning rate, epoch, and the two cutoffs by Joshua F1. Acts is scored after that lock. The training log prints `joshua_f1` and does not print Acts until the final metrics. Baseline is lemma `pray` for prayer and lemma `sin` for sin. Acts is 1,007 verses. Precision, recall, F1, and accuracy for baseline, micrograd, and PyTorch, per label, are in `data/results/nb2_metrics.json` under `acts`. micrograd and PyTorch share the same confusion counts. |
| 5 | Animations | PASS | `measures_figure` is a Plotly bar chart with Play, Pause, and a slider. The HTML export's `marimo-plotly` figure has 119 frames (slider `Gen.1` through `Rev.14`). Frame 0 is about 47.9 / 0.4 / 0.7 per 100 verses; frame 60 is about 44.3 / 2.7 / 4.3. `gifs/nb2_wordcloud.gif` is 433,660 bytes (0.41 MB), 8 frames, 8 distinct hashes, 450 ms, 720×400. The Law frame is Moses / Egypt / offering; a later frame is the Gospels (Jesus, disciple). `gifs/nb2_measures.gif` is 344,215 bytes (0.33 MB), 119 frames, 119 distinct hashes, 450 ms, 512×288, from `Gen.1` to `Rev.14`. |
| 6 | Code readability | PASS | Named functions do one job (`archaic_lemma`, `inherited_subjects`, `verse_is_sin`, `concordance`, `select_lemmas`, `train_micrograd`, `build_torch`, `measures_figure`). Three code comments in 1,991 lines. The longest function is `fit_models` at about 96 lines. Display cells are short. The setup block is a long list of lookup tables, and it is still a list of named constants. |
| 7 | Plain-English explanations | PASS | Markdown covers the verse file, what spaCy stored, the three King James repairs, the God / prayer / sin rules and their limits, the per-100-verses rate, and why Nave's is a topical index. "A small network copies the labels" states the book split, the bag of 24 train-only lemmas, the shared loss, and the keyword baseline. The rendered "Acts, scored once" cell says the largest prayer weights and the largest sin weights land on son, come, harden. "Where this falls short" states Acts keyword F1 0.81 / 0.62 against micrograd F1 0.22 / 0.02, says PyTorch matches because it is the same model, and gives Nave F1 0.23 / 0.23 plus the grammar, capitals, word-order, and subsample limits. |
| 8 | Plan and builder brief | PASS | Step 6: `scripts/parse_spacy.py` uses `en_core_web_lg`, `nlp.pipe` with `n_process=1`, ner disabled, and refuses to start while `extract_places.py` is running. The cache has `osisRef`, `token_index`, `text`, `lemma`, `pos`, `tag`, `dep`, `head_index` for 31,102 verses. Archaic lemmas, joined-verb subjects, and negation are checked on toy sentences and on Ps.78.56, Deut.32.15, Num.11.2, and Exod.8.12. Concordance is shown for pray, sin, and forsake. God, prayer, and sin are counted per verse and per chapter, including per 100 verses. Nave prayer and sin lists are scored with precision, recall, F1, and agreement, with the curated-index note. Step 7: one MLP, two outputs, 24 lemmas chosen on Genesis and Exodus, keyword baseline, Acts metrics, PyTorch twin. Step 8: eight story-order word-cloud frames, a rolling Plotly chart plus GIF, and `data/cache/nb2_verse_measures.parquet` with `osisRef`, `book`, `chapter`, `god_refs`, `prayer_label`, `sin_label`. Sources: `Verses.csv`, the spaCy cache, `NavesTopicalDictionary.csv`, `Books.csv`. |
| 9 | No personal data or Colab-breaking paths | PASS | Source and HTML export contain no `/home` path, credential, or token. One `DATA_DIR`, found by walking up from the file or cwd until `data/theographic/Verses.csv` exists. `RECOMPUTE_SPACY=1` rebuilds the cache when it is missing. |

## FIXES REQUIRED

None.

## NITS (optional)

1. `cloud_frame` points at `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf` and falls back to WordCloud's default font when that file is missing, so Colab still runs. The path is in the notebook source, so it also appears in the HTML code island. A relative font, or no `font_path`, would keep the export free of a machine path.
2. "Acts, scored once" still says "If those are the same words the teacher searches for" and "Where it beats the single keyword, it has picked up a few extra teacher words (cry, iniquity, and so on)." This fit's top weights are son, come, and harden, and both labels lose to the keyword. The next cell states those F1 numbers. The sentence can say that directly.
3. `fit_models` is about 96 lines, and the setup block is about 170 lines of tables. Both are readable. Splitting the learning-rate search from the Acts score would make the fit easier to edit.
4. Measure-GIF titles look like `Gen.1 (Gen)` because the chapter field is already `Gen.1`. The book in parentheses repeats the chapter label.
5. `check_twin` prints two toy lines (`lr=0.1`) before the real training log. The check is useful. A quiet assertion would keep the log to the real run.
6. WordCloud layout is unseeded, so the word-cloud GIF changed from 445,131 bytes on the script run to 433,660 bytes on the export. Both files are 8 distinct frames.

## Metrics observed

Fresh script run, then HTML export (same seed, same Acts counts). Figures below are from `data/results/nb2_metrics.json` after the export re-execution.

- spaCy cache: `en_core_web_lg`, 31,102 verses, 915,474 tokens. Notebook runtime 58.5 s on the export pass (61.2 s on the script pass).
- Teacher labels: 9,064 verses with a God reference, 12,237 God-name hits, 618 prayer verses, 1,293 sin verses.
- Demo verses: Ps.78.56 god 2, prayer 0, sin 1 (provoked inherits "they"; "kept" negated). Deut.32.15 god 1, sin 1 (forsook → forsake). Num.11.2 prayer 1 ("prayed unto the LORD"). Exod.8.12 prayer 1 ("cried unto the LORD").
- Nave's, whole Bible. Prayer headings PRAYER, LORD'S PRAYER, PRAYERFULNESS, INTERCESSION. Sin headings SIN, UNPARDONABLE SIN, POPULAR SINS, SINNER.

| Label | Precision | Recall | F1 | Agreement | TP | FP | FN | Predicted | Nave |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prayer | 0.481 | 0.153 | 0.232 | 0.937 | 297 | 321 | 1,645 | 618 | 1,942 |
| Sin | 0.269 | 0.194 | 0.226 | 0.923 | 348 | 945 | 1,444 | 1,293 | 1,792 |

- Features (Genesis and Exodus only, 24): pray, sin, say, lord, hearken, moses, iniquity, great, servant, pharaoh, people, heart, child, god, speak, find, son, keep, harden, well, brother, aaron, come, grace.
- Training: 320 of 2,746 Genesis+Exodus verses, 112 of them marked prayer or sin, hidden 4, lr 0.2, 8 epochs, seed 0. Joshua mean F1 at the chosen epoch 0.198. Cutoffs 0.261 (prayer) and 0.182 (sin).
- Loss: max abs difference 8.882e-16. Epoch 8 train 0.2757, Joshua tune 0.0769.
- Largest weight magnitudes: prayer son, come, harden, sin, well. Sin son, come, harden, moses, great.
- Acts (1,007 verses):

| Model | Label | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Keyword baseline | Prayer | 1.000 | 0.684 | 0.813 | 0.988 | 26 | 0 | 12 | 969 |
| Keyword baseline | Sin | 1.000 | 0.444 | 0.615 | 0.990 | 8 | 0 | 10 | 989 |
| micrograd | Prayer | 0.353 | 0.158 | 0.218 | 0.957 | 6 | 11 | 32 | 958 |
| micrograd | Sin | 0.011 | 0.056 | 0.019 | 0.898 | 1 | 86 | 17 | 903 |
| PyTorch | Prayer | 0.353 | 0.158 | 0.218 | 0.957 | 6 | 11 | 32 | 958 |
| PyTorch | Sin | 0.011 | 0.056 | 0.019 | 0.898 | 1 | 86 | 17 | 903 |

- GIFs, after the export rewrote them: `gifs/nb2_wordcloud.gif` 433,660 bytes, 8 distinct frames. `gifs/nb2_measures.gif` 344,215 bytes, 119 distinct frames. Plotly chart in the HTML: 119 frames. Peaks named in the notebook: God around Deut.18, prayer around 1Kgs.20, sin around Lev.21.
