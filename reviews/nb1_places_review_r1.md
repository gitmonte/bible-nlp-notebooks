VERDICT: PASS

| # | Item | Result | Evidence |
|---|------|--------|----------|
| 1 | Runs start to finish | PASS | `.venv/bin/python notebooks/nb1_places.py` printed `EXIT:0` (wall 3m49, notebook `runtime_sec` 215.5). `.venv/bin/marimo export html notebooks/nb1_places.py -o exports/nb1_places.html` printed `EXIT:0` (about 225s). That second run rewrote `data/results/nb1_metrics.json` (`runtime_sec` 219.5). No traceback. Cache load only: `loaded 19295 spans from data/cache/gliner_places.parquet`. |
| 2 | micrograd and PyTorch twin | PASS | `train_micrograd` builds `MLP(n_in, [nh, 1])` (ReLU hidden, linear output). `build_torch` is `Linear → ReLU → Linear` and copies those initial parameters in Neuron order (weights, then bias). Both use mean squared error and full-batch SGD at the same learning rate for the same epoch count. Chosen run: hidden 8, lr 0.05, 16 epochs. `loss_by_epoch` max abs train gap `4.44e-16`; max abs Joshua tune gap `5.55e-16`. Notebook raises if the train gap exceeds `1e-5`. |
| 3 | Loss curves (train and tune) | PASS | Cell `loss_table` plots micrograd train, micrograd tune (Joshua), PyTorch train, and PyTorch tune on one axes titled "Same network, two libraries". HTML export contains that figure as `image/png`. The per-epoch table is shown under "Loss comparison". Epoch 1 train MSE is 2.043 (before the step); epoch 16 train is 0.118 and tune is 0.145. The two libraries overlap on the plot. |
| 4 | Acts test metrics, baseline, no leakage | PASS | Split constants: train `Gen`+`Exod`, tune `Josh`, test `Acts`. `choose_model` receives only train and Joshua arrays. The decision threshold and the GLiNER score cutoff both come from `best_f1_threshold` on Joshua. Acts is scored after that lock (`prf` on `test_y`). Log line: `training on 350 of 1749 Genesis+Exodus spans`. Acts (634 spans): every-span GLiNER F1 0.713; Joshua-tuned GLiNER score F1 0.851; micrograd F1 0.911; PyTorch F1 0.911 (same confusion counts). Precision, recall, F1, and accuracy are all in `data/results/nb1_metrics.json` under `acts`. |
| 5 | Animations | PASS | `animation` is a Plotly `scattergeo` with 66 book frames, Play/Pause, and a 66-step slider. The HTML export's `marimo-plotly` figure has 66 frames (Genesis through Revelation) and those buttons. `gifs/nb1_places_map.gif` is 385,102 bytes (0.37 MB), 66 frames, 66 distinct frame hashes, 400 ms each, 720×396. Genesis and Acts frames are maps with sized, labeled points. |
| 6 | Code readability | PASS | Named functions do one job (`feature_row`, `best_f1_threshold`, `train_micrograd`, `build_torch`, `map_trace`, `render_gif_frame`). The longest function is about 46 lines. Four comments in 1,414 lines. The training cell (~97 lines) and the map cell (~113 lines) are the long ones; each is still a single step and calls those functions. |
| 7 | Plain-English explanations | PASS | Markdown cells cover the question and the data, what GLiNER is (not trained here), gold labels versus the Theographic check, the book split, the loss comparison, and "Acts, scored once". "What micrograd learned" names the largest influences from the fitted weights (previous word "toward" / "in" / "unto" / "at") and states the 350-row subsample. "Where this falls short" gives Acts false-positive and false-negative counts, the Israel/Judah/Benjamin people-versus-place problem, GLiNER misses, and spelling mismatches, plus the two Acts mistake tables. |
| 8 | Plan and builder brief | PASS | Step 3: cache from `scripts/extract_places.py` (`urchade/gliner_medium-v2.1`, label `place`, threshold 0.3, resumable checkpoints, 31,102 verses). Notebook reports name match to both gazetteers (both 922, OpenBible only 336, Theographic only 52, neither 3,493) and label agreement 18,199/19,295 (94.3%). Step 4: OpenBible verse tags are `y_ob`; Theographic verse links are the second check; features are score, capitalization, prepositions, both gazetteers, length, first word (26 inputs). Step 5: book-order Plotly map of classifier-accepted places, OpenBible coordinates with Theographic fallback, GIF at `gifs/nb1_places_map.gif`. Metrics file is `data/results/nb1_metrics.json`. Sources: `Verses.csv`, `ancient.jsonl`, `Places.csv`, `Books.csv`, and the GLiNER cache. |
| 9 | No personal data or Colab-breaking paths | PASS | Source has no `/home`, credentials, or tokens. One `DATA_DIR`, found by walking up from the file or cwd until `data/theographic/Verses.csv` exists. `RECOMPUTE_PLACES=1` reruns extraction when the cache is missing. |

## FIXES REQUIRED

None.

## NITS (optional)

1. `load_spans` prints the resolved `SPAN_CACHE`. The HTML stdout therefore contains `~/projects/utsa-bible-nlp/data/cache/gliner_places.parquet`. The path is not hardcoded and would not break Colab. Printing `data/cache/gliner_places.parquet` would keep the export free of the machine path.
2. "What micrograd learned" says gazetteer features will sit near the top and that the model is leaning on lists. On this fit the top eight are `prev_toward`, `prev_in`, `prev_unto`, `prev_at`, `next_prep`, `n_words`, `next_cap`, `prev_towards` (about 2.04 to 2.76). The sentence should describe those weights.
3. The feature prose lists the previous-word prepositions and leaves out `towards`, which is in `PREPS` and in the top eight.
4. The training cell and the map cell are long enough to split if someone edits them later. They are still readable.

## Metrics observed

Fresh script run, then HTML export (same seed, same Acts numbers). Figures below are from `data/results/nb1_metrics.json` after the export re-execution.

- GLiNER: 31,102 verses, 19,295 spans, 13,197 verses with a span, 4,803 unique names, model `urchade/gliner_medium-v2.1`, threshold 0.3.
- Gazetteer name match: both 922, OpenBible only 336, Theographic only 52, neither 3,493 (OpenBible 1,258, Theographic 974).
- Label agreement: 18,199/19,295 = 0.943. Both yes 5,822, OpenBible only 1,024, Theographic only 72, both no 12,377.
- Training: 350 of 1,749 Genesis+Exodus spans, hidden 8, lr 0.05, 16 epochs, seed 0, MSE. Joshua F1 at the chosen epoch 0.921. Decision threshold 0.283. GLiNER score cutoff tuned on Joshua 0.698.
- Loss: max abs train difference 4.441e-16. Max abs tune difference 5.551e-16. Epoch 16 train 0.1180, tune 0.1450.
- Acts (634 spans, 351 OpenBible positives):

| Model | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLiNER, every span | 0.554 | 1.000 | 0.713 | 0.554 | 351 | 283 | 0 | 0 |
| GLiNER, score ≥ 0.698 | 0.805 | 0.903 | 0.851 | 0.825 | 317 | 77 | 34 | 206 |
| micrograd, score ≥ 0.283 | 0.850 | 0.983 | 0.911 | 0.894 | 345 | 61 | 6 | 222 |
| PyTorch, score ≥ 0.283 | 0.850 | 0.983 | 0.911 | 0.894 | 345 | 61 | 6 | 222 |

- Map: 66 frames, 10,123 accepted spans, 8,233 plotted (8,077 OpenBible coordinates, 156 Theographic), 1,890 accepted spans with no coordinates. GIF `gifs/nb1_places_map.gif`, 385,102 bytes, 66 distinct frames.
