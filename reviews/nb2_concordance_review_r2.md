VERDICT: PASS

| # | Item | Result | Evidence |
|---|------|--------|----------|
| 1 | Runs start to finish | PASS | `.venv/bin/python notebooks/nb2_concordance.py` exited 0 (wall 6m15s, notebook `runtime_sec` 365.1). `.venv/bin/marimo export html notebooks/nb2_concordance.py -o exports/nb2_concordance.html` exited 0 (wall 6m16s, `runtime_sec` 367.1). No traceback in either log or in the HTML. Cache load only: `tokens 915,474 verses 31,102` from `data/cache/spacy_tokens.parquet`. |
| 2 | micrograd and PyTorch twin | PASS | `train_micrograd` builds `MLP(n_in, [8, 2])` (ReLU hidden, linear output) and scales the initial parameters by `INIT_SCALE` 0.2. `build_torch` is `Linear → ReLU → Linear` and copies those weights and biases in neuron order. Both use full-batch SGD and the mean, over verses, of the sum of squared errors on prayer and sin. Joshua picked lr 0.6 and epoch 36 from the shared search (`LRS` 0.4 and 0.6, 36 epochs, seed 0). PyTorch is then trained from that run's initial weights, on the same matrix and row order, for the same 36 epochs. Export `loss_max_abs_diff` is 6.800e-15 (train and Joshua tune). The notebook raises if that gap exceeds `1e-4`. `check_twin` checks a toy forward pass before the real fit. |
| 3 | Loss curves (train and tune) | PASS | The loss cell plots micrograd train, micrograd tune (Joshua), PyTorch train, and PyTorch tune on one axes titled "Same network, two libraries". The HTML export embeds that figure as `image/png` (670×390). The per-epoch table is under "Loss comparison". Epoch 1 train MSE is 0.5373 (before the step) and Joshua tune is 0.2274. Epoch 36 train is 0.0368 and Joshua tune is 0.0096. The rendered cell states the largest gap on either curve is 6.800e-15. |
| 4 | Acts test metrics, baseline, no leakage | PASS | Constants: train `Gen`+`Exod`, tune `Josh`, test `Acts`. `select_features` keeps Genesis and Exodus verses only. `fit_models` ranks learning rate, epoch, and the two cutoffs by Joshua F1, then scores Acts. The training log prints `joshua_f1` and does not print Acts until the final metrics. Baseline is lemma `pray` for prayer and lemma `sin` for sin. Acts is 1,007 verses. Precision, recall, F1, and accuracy for baseline, micrograd, and PyTorch, per label, are in `data/results/nb2_metrics.json` under `acts`. |
| 5 | Animations | PASS | `measures_figure` is a Plotly bar chart. The HTML `marimo-plotly` figure has Play, Pause, 119 frames, and 119 slider steps labeled `Gen.1` through `Rev.14`. Frame 0 is 47.9 / 0.4 / 0.7 per 100 verses; frame 60 is 44.3 / 2.7 / 4.3; frame 118 is 40.9 / 0.9 / 3.0. All 119 rounded value triples differ. `gifs/nb2_wordcloud.gif` is 426,910 bytes (0.41 MB), 8 frames, 8 distinct hashes, 450 ms, 720×400. Frame 0 is Law (lord, god, Moses, Egypt, Pharaoh). Frame 4 is Gospels (Jesus, disciple). `gifs/nb2_measures.gif` is 260,381 bytes (0.25 MB), 119 frames, 119 distinct hashes, 450 ms, 512×288, titles `Gen.1` through `Rev.14`. |
| 6 | Code readability | PASS | Named functions do one job (`archaic_lemma`, `inherited_subjects`, `verse_is_sin`, `concordance`, `select_features`, `train_micrograd`, `build_torch`, `measures_figure`). Four code comments in 2,173 lines. The longest function is `fit_models` at about 135 lines. Display cells are short. The setup block is a long list of named lookup tables. |
| 7 | Plain-English explanations | PASS | Markdown covers the verse file, what spaCy stored, the three King James repairs, the God / prayer / sin rules and their limits (including capitalised `Father` versus a human father), the per-100-verses rate, and why Nave's is a topical index. "A small network copies the labels" states the book split, the train-only trigger list, the shared loss, and the keyword baseline. The rendered "Acts, scored once" cell says the largest prayer weights are pray (1.10), cry_call_unto (0.74), sin (0.37), and the largest sin weights are sin (0.95), iniquity (0.70), negated_obedience (0.69). "Where this falls short" says the network is copying the teacher, names the 10 missed Acts prayer verses and the 2 missed sin verses, and says Nave's is a different question. |
| 8 | Plan and builder brief | PASS | Step 6: `scripts/parse_spacy.py` uses `en_core_web_lg`, `nlp.pipe` with `n_process=1`, ner disabled, and refuses to start while `extract_places.py` is running. The cache has `osisRef`, `token_index`, `text`, `lemma`, `pos`, `tag`, `dep`, `head_index` for 31,102 verses. Archaic lemmas, joined-verb subjects, and negation are checked on toy sentences and on Ps.78.56, Deut.32.15, Num.11.2, and Exod.8.12. Concordance is shown for pray, sin, and forsake. God, prayer, and sin are counted per verse and per chapter, including per 100 verses. Nave prayer and sin lists are scored with precision, recall, F1, and agreement, with the curated-index note. Step 7: one MLP, two outputs, 19 inputs chosen on Genesis and Exodus (trigger lemmas that occur there, three fix-up flags, eight context lemmas), keyword baseline, Acts metrics, PyTorch twin. Step 8: eight story-order word-cloud frames, a rolling Plotly chart plus GIF, and `data/cache/nb2_verse_measures.parquet` with `osisRef`, `book`, `chapter`, `god_refs`, `prayer_label`, `sin_label` (31,102 rows). Sources: `Verses.csv`, the spaCy cache, `NavesTopicalDictionary.csv`, `Books.csv`. |
| 9 | No personal data or Colab-breaking paths | PASS | `notebooks/nb2_concordance.py` and `exports/nb2_concordance.html` contain no `/home` path, no `/usr` path, and no credential or token. One `DATA_DIR`, found by walking up from the file or cwd until `data/theographic/Verses.csv` exists. `RECOMPUTE_SPACY=1` rebuilds the cache when it is missing. Printed paths are relative (`data/cache/spacy_tokens.parquet` is described in the markdown; the run log does not print a machine path). |
| 10 | Imitation stated, Nave F1 next to teacher F1 | PASS | "A small network copies the labels" says the inputs are the teacher's trigger lemmas plus the three fix-up flags, then: "It is still imitating spaCy. The Nave numbers are the outside check." "Where this falls short", directly after the two Acts tables, says a high score against the teacher means the network reproduced the rule's own words, and that Nave's agreement is a different question. The "Acts, scored once" table is F1 against the spaCy teacher for baseline, micrograd, and PyTorch. The next section, "Acts against Nave's lists", is F1 against Nave for teacher, baseline, micrograd, and PyTorch. Both tables are in the HTML, in that order, with the numbers filled in. |
| 11 | Twin predictions match | PASS | Same initial vector, same `train_x` / `train_y` rows, same lr 0.6, same 36 epochs. Export per-epoch losses match to a max absolute gap of 6.800e-15. Acts decisions are taken from the epoch-36 snapshot on both sides (`predict_scores` and `load_state_dict(states[epoch-1])`) with the same Joshua cutoffs (0.675 prayer, 0.189 sin). micrograd and PyTorch have the same tp/fp/fn/tn on both labels against the teacher and against Nave. `fit_models` raises if those tp/fp counts differ. The script run and the export run produced the same confusion counts. |
| 12 | NB1 nits fixed | PASS | `notebooks/nb1_places.py`, `notebooks/nb2_concordance.py`, `exports/nb1_places.html`, and `exports/nb2_concordance.html` contain no `/home` or `/usr` path. NB1 stdout in the export is `loaded 19295 spans from data/cache/gliner_places.parquet`. The NB1 "What micrograd learned" cell builds the gazetteer sentence from the fitted importance frame (`_rank_phrase`). The rendered export says the largest influences are the previous word being 'toward' (2.76), 'in' (2.28), 'unto' (2.26), and 'at' (2.19), which matches `data/results/nb1_metrics.json` `top_features`. The same cell says the OpenBible gazetteer feature is rank 20 of 26 (weight 1.59) and the Theographic gazetteer feature is rank 21 of 26 (weight 1.55). `FEATURE_NAMES` has 26 entries. NB1 was not re-executed in this check. |

## FIXES REQUIRED

None.

## NITS (optional)

1. `fit_models` is about 135 lines, and the setup block is about 180 lines of tables. Both are readable. Splitting the Joshua search from the Acts score would make the fit easier to edit.
2. `check_twin` prints two toy lines (`lr=0.1`) before the real training log. The check is useful. A quiet assertion would keep the log to the real run.
3. Train loss in the curve is the loss before that epoch's step. Tune loss is the loss after the step. Both libraries do this the same way, so the gap stays about 1e-15. Epoch 1's train value 0.537 is the loss at the initial weights.
4. `above_cut` treats a score within 1e-6 under the cutoff as a yes, so a float that lands on the cutoff stays on the same side for both libraries. The published Acts counts match. The markdown does not mention that band.
5. "Where this falls short" says "The other 1 contain a trigger". The count is right. The verb does not agree.

## Metrics observed

Fresh script run, then HTML export. Confusion counts match. The loss gap moved in the last digit (script 7.883e-15, export 6.800e-15). Figures below are from `data/results/nb2_metrics.json` after the export.

- spaCy cache: `en_core_web_lg`, 31,102 verses, 915,474 tokens. Notebook runtime 367.1 s on the export pass (365.1 s on the script pass).
- Teacher labels: 9,064 verses with a God reference, 12,237 God-name hits, 618 prayer verses, 1,293 sin verses.
- Demo verses: Ps.78.56 god 2, prayer 0, sin 1. Deut.32.15 god 1, sin 1 (forsook → forsake). Num.11.2 prayer 1. Exod.8.12 prayer 1.
- Nave's, whole Bible. Prayer headings PRAYER, LORD'S PRAYER, PRAYERFULNESS, INTERCESSION. Sin headings SIN, UNPARDONABLE SIN, POPULAR SINS, SINNER.

| Label | Precision | Recall | F1 | Agreement | TP | FP | FN | Predicted | Nave |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prayer | 0.481 | 0.153 | 0.232 | 0.937 | 297 | 321 | 1,645 | 618 | 1,942 |
| Sin | 0.269 | 0.194 | 0.226 | 0.923 | 348 | 945 | 1,444 | 1,293 | 1,792 |

- Features (Genesis and Exodus only, 19): pray, sin, iniquity, transgression, wickedness, rebel, provoke, tempt, cry_call_unto, negated_obedience, directed_at_god, hearken, great, heart, find, keep, harden, well, grace.
- Triggers with no Genesis or Exodus verse: prayer, supplication, supplicate, intercede, rebellion, disobey, forsake.
- Training: 480 of 2,746 Genesis+Exodus verses (240 marked rows, 112 unique marked verses, the rest repeated), hidden 8, lr 0.6, 36 epochs, seed 0. Joshua mean F1 at the chosen epoch 0.944. Cutoffs 0.675 (prayer) and 0.189 (sin).
- Loss: max abs difference 6.800e-15. Epoch 36 train 0.0368, Joshua tune 0.0096.
- Largest weight magnitudes: prayer pray 1.10, cry_call_unto 0.74, sin 0.37. Sin sin 0.95, iniquity 0.70, negated_obedience 0.69.
- Acts against the spaCy teacher (1,007 verses). PyTorch matches micrograd on every count.

| Model | Label | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Keyword baseline | Prayer | 1.000 | 0.684 | 0.813 | 0.988 | 26 | 0 | 12 | 969 |
| Keyword baseline | Sin | 1.000 | 0.444 | 0.615 | 0.990 | 8 | 0 | 10 | 989 |
| micrograd | Prayer | 1.000 | 0.737 | 0.848 | 0.990 | 28 | 0 | 10 | 969 |
| micrograd | Sin | 1.000 | 0.889 | 0.941 | 0.998 | 16 | 0 | 2 | 989 |
| PyTorch | Prayer | 1.000 | 0.737 | 0.848 | 0.990 | 28 | 0 | 10 | 969 |
| PyTorch | Sin | 1.000 | 0.889 | 0.941 | 0.998 | 16 | 0 | 2 | 989 |

- Acts against Nave's lists. PyTorch matches micrograd on every count.

| Model | Label | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| spaCy teacher | Prayer | 0.474 | 0.474 | 0.474 | 0.960 | 18 | 20 | 20 | 949 |
| spaCy teacher | Sin | 0.222 | 0.444 | 0.296 | 0.981 | 4 | 14 | 5 | 984 |
| Keyword baseline | Prayer | 0.500 | 0.342 | 0.406 | 0.962 | 13 | 13 | 25 | 956 |
| Keyword baseline | Sin | 0.500 | 0.444 | 0.471 | 0.991 | 4 | 4 | 5 | 994 |
| micrograd | Prayer | 0.464 | 0.342 | 0.394 | 0.960 | 13 | 15 | 25 | 954 |
| micrograd | Sin | 0.250 | 0.444 | 0.320 | 0.983 | 4 | 12 | 5 | 986 |
| PyTorch | Prayer | 0.464 | 0.342 | 0.394 | 0.960 | 13 | 15 | 25 | 954 |
| PyTorch | Sin | 0.250 | 0.444 | 0.320 | 0.983 | 4 | 12 | 5 | 986 |

- Uncovered Acts positives (no selected trigger): prayer 9 of 38 (examples Acts.1.14, Acts.2.42, Acts.3.1, Acts.6.4, Acts.10.4, Acts.10.31). Sin 0 of 18.
- GIFs after the export: `gifs/nb2_wordcloud.gif` 426,910 bytes, 8 distinct frames. `gifs/nb2_measures.gif` 260,381 bytes, 119 distinct frames. Plotly chart in the HTML: 119 frames.
