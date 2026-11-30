VERDICT: PASS

| # | Item | Result | Evidence |
|---|------|--------|----------|
| 1 | Runs start to finish | PASS | One fresh export, not two. `pgrep` already showed `.venv/bin/marimo export html notebooks/nb3_joint.py -o exports/nb3_joint.html` (pid 2409919, started 06:28:53, notebook mtime 06:26:05). It was gone by 06:44:42. The last cell wrote `data/results/nb3_metrics.json` at 06:44:25 (`runtime_sec` 926.0) and the HTML was rewritten at 06:44:26 (2,004,000 bytes, ends with `</html>`). The HTML has no traceback, no `MarimoRuntimeError`, and no `"type": "error"`. Cached GLiNER and spaCy files were loaded (`spans 19295 from data/cache/gliner_places.parquet`). The script was not run a second time; this export executes every cell. |
| 2 | micrograd and PyTorch twin | PASS | `train_micrograd` builds `MLP(n_in, [8, 1])` (ReLU hidden, linear output, matching `micrograd.nn.MLP`), scales the initial parameters by 0.2, and returns that vector. `build_torch` is `Linear → ReLU → Linear` in float64 and copies those weights and biases in neuron order. Both use full-batch SGD and mean squared error. Joshua picks the learning rate (0.4 for A, B, and C) and the epoch; PyTorch is trained from that run's initial weights for 36 epochs. Stdout: `max abs loss diff 2.998e-15`. The notebook raises if the gap exceeds `1e-4`. The rendered "Where this falls short" cell states the same gap, **2.998e-15**. |
| 3 | Loss curves (train and tune) | PASS | `loss_figure` plots micrograd train, PyTorch train, micrograd Joshua, and PyTorch Joshua for Places only, Lemmas only, and Places and lemmas. The HTML contains the title "Train loss and Joshua loss" and the series names "micrograd train", "pytorch train", "micrograd Joshua", and "pytorch Joshua". Places train loss goes 0.4984 → 0.2498 and sits on the class-mean floor. Lemmas go 0.5211 → 0.0524. Both go 0.4715 → 0.0542. Joshua tune is on the same axes. |
| 4 | Acts test metrics, baseline, no leakage | PASS | Constants: train `Gen`+`Exod`, tune `Josh`, test `Acts`. `select_features` keeps Genesis and Exodus verses only and raises if the selection leaves those books. `fit_set` ranks learning rate, epoch, and the cutoff by Joshua F1, then scores Acts. The training log prints `joshua_f1` and prints the Acts score line only after that choice. Acts is 1,007 verses, 54 positives. The rendered table has precision, recall, F1, and accuracy for the majority class, the train base rate, the trigger-lemma rule, and micrograd and PyTorch for places, lemmas, and both. |
| 5 | Animations | PASS | `map_figure` is a Plotly `Scattergeo` with Play, Pause, and a slider (`updatemenus` and `animate` are in the HTML; hover text includes a birthplace hover label, 2,361 hits). `gifs/nb3_joint_map.gif`, written during this run at 06:29:12, is 351,767 bytes (0.35 MB), 66 frames, 66 distinct hashes, 420 ms, 608×344. The rendered map note says 66 frames and 0.4 MB. |
| 6 | Code readability | PASS | Named functions do one job (`regions_for`, `build_places`, `smooth_story`, `select_features`, `train_micrograd`, `build_torch`, `fit_set`, `rule_vs_models`, `comparison_text`). About 12 comments in 2,160 lines. The longest function, `fit_set`, is about 80 lines. Display cells are short. The setup block is a long list of named tables. |
| 7 | Plain-English explanations | PASS | Markdown covers the join, the gazetteer rule, the 0.7 decay, the book frames, and the double-count limit. "What the network is asked to predict" states the prayer-or-sin label, the book split, and the three feature sets. "What the three models learned" is filled from `learned_text` and `comparison_text`. "Where this falls short" says a small loss gap is not evidence about Acts, that the labels are notebook 2's rules, and that place boxes are not proof the prayer happened at that place. |
| 8 | Plan and builder brief | PASS | Step 9: join on `osisRef`, three offset bubbles (God, prayer, sin), book frames, decay 0.7, Theographic people and events in the hover, GIF, and a plain-English read of Egypt, the wilderness, Jerusalem, and Babylon. Step 10, as updated by `briefs/FIX_NB3_r2.md` (this replaces the "exclude trigger lemmas" line in `briefs/NB3.md`): target `prayer_label OR sin_label`; A place flags, B the notebook 2 trigger list plus three fix-up flags plus eight train-only context lemmas, C A stacked on B (27 inputs, under 30); micrograd then PyTorch; Acts table; loss curves; loss-match check. Sources used: `gliner_places.parquet`, `nb2_verse_measures.parquet`, `spacy_tokens.parquet`, OpenBible `ancient.jsonl`, Theographic Places, People, Events, and Books. |
| 9 | No personal data or Colab-breaking paths | PASS | No credentials, names, or tokens in the notebook. One data root: walk up from the file or the working directory until `data/theographic/Verses.csv` exists, then `DATA_DIR = ROOT / "data"`. Printed paths go through `rel`. See item 12 for the path scan. |
| 10 | Twin claim for A, B, and C | PASS | One `take_sample` (seed 0, 480 rows) is shared by places, lemmas, and both, in that row order. Each `fit_set` reseeds, trains micrograd, and copies that run's initial vector into PyTorch. Per-epoch train and Joshua losses match to a max absolute gap of 2.998e-15 across all three (108 `abs_diff` values, from 1.041e-17 to 2.998e-15). Acts score gaps: places 3.886e-16, lemmas 4.441e-16, both 7.772e-16. Micrograd and PyTorch confusion counts match on every row (places 46/707/8/246, lemmas 44/8/10/945, both 41/2/13/951). `fit_set` raises if the yes/no decisions differ, and this run did not raise. |
| 11 | A/B/C comparison is intact | PASS | Train loss falls and then levels: places flat at 0.2498 from early epochs (class-mean floor 0.250), lemmas 0.521 → 0.052, both 0.472 → 0.054. Acts F1 is places 0.114, lemmas 0.830, both 0.845. The combined model is not worse than its parts. The generated paragraph says the place flags did not separate the label (loss 0.250 vs 0.250) and that places on top of lemmas change Acts F1 by +0.015, "not a real gain on this test". The rendered table shows the majority class (F1 0.000, accuracy 0.946) and the train base rate (expected F1 0.046). Those sentences are built from `fitted`, not typed as constants. |
| 12 | No absolute paths | PASS | `notebooks/nb3_joint.py`, `exports/nb3_joint.html`, `data/results/nb3_metrics.json`, and `gifs/nb3_joint_map.gif` contain no `/home` and no `/usr`. The metrics writer raises if the JSON text contains either. |
| 13 | Trigger rule stated as the upper bound, next to the table | PASS | The cell directly above the Acts table ("Acts, scored once") renders: "The trigger-lemma rule beats every trained model on Acts: F1 0.952 versus 0.845 for places and lemmas, 0.830 for lemmas only, and 0.114 for places only, because the labels were produced by those same rules, so the rule is close to an upper bound and the network did not discover the label." The same paragraph is repeated under "What the three models learned", which also states the place lesson: places alone sit on the class-mean loss (0.250 versus 0.250), and adding places changes Acts F1 by +0.015, which is not a real gain. The text does not say the network beats or discovers the label. |
| 14 | Map is the centerpiece | PASS | The Plotly map is displayed before any model section. The next markdown, "How to read the map", gives the Egypt / wilderness / Jerusalem / Babylon reading, then the caveats. "What the network is asked to predict" and "Acts, scored once" come after that. In the HTML, the figure title sits before "How to read the map", which sits before "Acts, scored once". |
| 15 | `loss_max_abs_diff` in scientific notation | PASS | `data/results/nb3_metrics.json` has `"loss_max_abs_diff": 2.998e-15`. All 108 per-epoch `abs_diff` values are in scientific notation (none are `0.0` or `0.0000`). The JSON printed in the HTML matches. The on-screen loss table stores `abs_diff` as strings such as `"3.886e-16"`. The limitations cell shows **2.998e-15**. |

## FIXES REQUIRED

None.

## NITS (optional)

1. `fit_set` is about 80 lines, and the setup block is about 166 lines of lookup tables. Both are readable. Splitting the Joshua search from the Acts score would make `fit_set` easier to edit.
2. `above_cut` treats a score within 1e-6 under the cutoff as a yes. This run's score gaps are about 1e-16, so the band did not change an Acts decision. The markdown does not mention the band.
3. Lemma and joint train loss are still easing down at epoch 36 (lemmas 0.0588 at epoch 31 to 0.0524 at epoch 36; both 0.0588 to 0.0542). The curves have bent over. They are not a hard plateau. Places is flat at the class-mean floor, and the text says so.
4. Map frames are one per book (66), which the builder brief allows ("each book or every ~10 chapters"), not one per chapter.
5. The trigger baseline checks teacher trigger lemmas only, not the three fix-up flags, so it misses 4 of 54 Acts positives (recall 0.926). The rendered text calls it close to an upper bound, which matches that gap.

## Metrics observed

One fresh HTML export. Notebook runtime 926.0 s. No second script run.

- Verses 31,102. Prayer 618, sin 1,293, either 1,870. GLiNER spans loaded: 19,295. Gazetteer hits: 8,578 rows, 1,268 places, 1,262 with coordinates. GIF 351,767 bytes, 66 frames.
- Target: `prayer_label OR sin_label`.
- Lemmas (19), Genesis and Exodus only: pray, sin, iniquity, transgression, wickedness, rebel, provoke, tempt, cry_call_unto, negated_obedience, directed_at_god, hearken, great, heart, find, keep, harden, well, grace.
- Absent from the training books: prayer, supplication, supplicate, intercede, rebellion, disobey, forsake.
- Training: 480 of 2,746 Genesis+Exodus verses (240 marked rows, 112 unique marked verses repeated), hidden 8, lr 0.4, epoch 36, seed 0. Joshua positives 17 of 658. Acts positives 54 of 1,007.
- Loss max abs difference: 2.998e-15. JSON field: `2.998e-15`.
- Acts score max abs difference: places 3.886e-16, lemmas 4.441e-16, both 7.772e-16.
- Map: Egypt largest in Deuteronomy (30% of smoothed weight in the first five books; God peak Deuteronomy, prayer Joshua, sin Ezekiel). Wilderness largest in Deuteronomy (38% in the first five books). Jerusalem largest in 2 Chronicles (34% in the exile books). Babylon largest in Jeremiah (56% in the exile books).

| Model | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 0.000 | 0.000 | 0.000 | 0.946 | 0 | 0 | 54 | 953 |
| Train base rate (expected) | 0.054 | 0.041 | 0.046 | 0.910 | 2.20 | 38.87 | 51.80 | 914.13 |
| Trigger lemmas | 0.980 | 0.926 | 0.952 | 0.995 | 50 | 1 | 4 | 952 |
| Places, micrograd | 0.061 | 0.852 | 0.114 | 0.290 | 46 | 707 | 8 | 246 |
| Places, PyTorch | 0.061 | 0.852 | 0.114 | 0.290 | 46 | 707 | 8 | 246 |
| Lemmas, micrograd | 0.846 | 0.815 | 0.830 | 0.982 | 44 | 8 | 10 | 945 |
| Lemmas, PyTorch | 0.846 | 0.815 | 0.830 | 0.982 | 44 | 8 | 10 | 945 |
| Places and lemmas, micrograd | 0.953 | 0.759 | 0.845 | 0.985 | 41 | 2 | 13 | 951 |
| Places and lemmas, PyTorch | 0.953 | 0.759 | 0.845 | 0.985 | 41 | 2 | 13 | 951 |

Joshua F1 at the chosen epoch: places 0.074, lemmas 0.710, both 0.875. Chosen cutoffs: 0.500, 0.453, 0.436. Train loss at that epoch: places 0.250, lemmas 0.052, both 0.054, against a class-mean loss of 0.250.
