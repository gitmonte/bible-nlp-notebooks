# UTSA Bible NLP

Three notebooks read the King James Version and train a small model in [micrograd](https://github.com/karpathy/micrograd) first, then the same model in PyTorch. The point is to show the pieces, not to chase a state-of-the-art score.

## Notebooks

1. **Places** (`notebooks/nb1_places.py`). GLiNER marks place names. A micrograd classifier decides whether a marked span is really a place in that verse, using OpenBible verse tags as the labels and Theographic as a second gazetteer.
2. **Concordance** (`notebooks/nb2_concordance.py`). spaCy labels references to God, prayer, and sin, with a King James fix-up layer. Nave's Topical Bible is an outside check. micrograd then copies the spaCy prayer and sin labels from lemma features.
3. **Joint** (`notebooks/nb3_joint.py`). Places and the three measures share a verse id. A map shows God, prayer, and sin growing and shrinking by place. A third model asks whether place flags, lemma flags, or both can copy the prayer-or-sin label.

## Notebook 3

The centerpiece is the map, one frame per book (66 frames, 0.4 MB). At each place, three bubbles (God, prayer, and sin) grow and shrink as the story moves. Each new book keeps 0.7 of the previous weight. The file is [`gifs/nb3_joint_map.gif`](gifs/nb3_joint_map.gif).

Egypt is largest in Deuteronomy. 30% of its smoothed weight sits in the first five books. Its God bubble peaks in Deuteronomy, prayer in Joshua, and sin in Ezekiel. Wilderness is largest in Deuteronomy. 38% of its smoothed weight sits in the first five books. Its God bubble peaks in Deuteronomy, prayer in Judges, and sin in Deuteronomy. Jerusalem is largest in 2 Chronicles. 34% of its smoothed weight sits in the exile books. Its God bubble peaks in 2 Chronicles, prayer in 2 Kings, and sin in 2 Kings. Babylon is largest in Jeremiah. 56% of its smoothed weight sits in the exile books. Its God bubble peaks in Jeremiah, prayer in Jeremiah, and sin in Jeremiah.

Read that as vocabulary sitting next to place names. A verse can name Egypt while the action is somewhere else, and a verse with two places credits both.

The trigger-word rule beats the trained models on Acts: F1 0.9524 versus 0.8454 for places and lemmas together, 0.8302 for lemmas only, and 0.114 for places only. The labels were produced by those same rules, so the rule is close to an upper bound and the network did not discover the label. The place network's training loss at the epoch Joshua chose is 0.2498, next to 0.25 for a model that ignores the columns and predicts the sample's positive rate. The place flags did not separate the label. Places on top of the lemma list change Acts F1 by +0.0152 (lemmas 0.8302, both 0.8454). That is not a real gain on this test. Micrograd and PyTorch match on every Acts count. The largest loss gap across the three feature sets is 2.998e-15.

Region rates change between the training books and Acts: any kept place is on 21% of training verses and 27% of Acts; Egypt is on 7% of training verses and 1% of Acts; Jerusalem is on 5% of training verses and 8% of Acts; a place outside those boxes is on 3% of training verses and 15% of Acts. Joshua, which sets the cutoff, is different again: any kept place is on 59% of Joshua and 21% of the training books; Canaan is on 52% of Joshua and 5% of the training books.

Acts has 54 positives out of 1007 verses. The majority class has F1 0.0 and accuracy 0.9464. Flagging verses at the Genesis and Exodus positive rate has expected F1 0.0463.

## Run locally

From the project root, with a virtual environment:

```bash
python -m venv .venv
.venv/bin/python -m pip install marimo micrograd torch spacy plotly kaleido wordcloud imageio pyarrow pandas matplotlib pillow gliner
.venv/bin/python -m spacy download en_core_web_lg
.venv/bin/python notebooks/nb1_places.py
.venv/bin/python notebooks/nb2_concordance.py
.venv/bin/python notebooks/nb3_joint.py
.venv/bin/marimo edit notebooks/nb1_places.py
```

Run one notebook at a time. If `data/` is missing the source files, the notebook downloads them. Cached heavy steps live in `data/cache/`. Notebook 3 reads `data/cache/gliner_places.parquet`, `data/cache/nb2_verse_measures.parquet`, and `data/cache/spacy_tokens.parquet`, so run notebooks 1 and 2 first. Set `RECOMPUTE_PLACES=1` or `RECOMPUTE_SPACY=1` to rebuild those caches.

## Colab

`colab/nb1_places.ipynb`, `colab/nb2_concordance.ipynb`, and `colab/nb3_joint.ipynb` are Jupyter exports without stored outputs. Each file starts with an Open in Colab badge whose link is still `COLAB_URL_PLACEHOLDER` (no repository URL yet). On Colab, the first code cell installs the packages and downloads the four datasets into `data/`. The joint notebook needs the cache files from notebooks 1 and 2, so run those two first.

## Folder layout

- `notebooks/` — Marimo notebook sources
- `colab/` — Jupyter exports for Colab
- `scripts/` — one-time GLiNER and spaCy passes
- `data/results/` — metrics JSON written by the notebooks
- `data/cache/` — parquet caches created on first run
- `gifs/` — map, word cloud, and measures animations
- `exports/` — HTML from `marimo export html`, created when you export

Raw datasets are not stored here. They download into `data/` at runtime. Licenses are also listed in `ATTRIBUTION.md`.

## Data sources

| Source | URL | License and attribution |
| --- | --- | --- |
| King James text | Verse text is `verseText` in Theographic `Verses.csv` (punctuation kept). A cross-check copy is [scrollmapper/bible_databases](https://github.com/scrollmapper/bible_databases) `formats/csv/KJV.csv`. | KJV text is public domain. The scrollmapper repository is MIT. |
| OpenBible.info Bible Geocoding | [openbibleinfo/Bible-Geocoding-Data](https://github.com/openbibleinfo/Bible-Geocoding-Data) (`data/ancient.jsonl`, `data/modern.jsonl`) | CC BY 4.0 |
| Theographic Bible Metadata | [robertrouse/theographic-bible-metadata](https://github.com/robertrouse/theographic-bible-metadata) (`CSV/`: Books, Chapters, Verses, People, Places, Events) | CC BY-SA 4.0 |
| Nave's Topical Bible | [BradyStephenson/bible-data](https://github.com/BradyStephenson/bible-data) `NavesTopicalDictionary.csv` | Nave's (1897) is public domain. This compilation is CC BY 4.0. Attribution: Brady Stephenson. (2026). *BibleData: Structured Datasets from the Holy Bible* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.19539956 |
| micrograd | [karpathy/micrograd](https://github.com/karpathy/micrograd) | Andrej Karpathy, MIT |

## Headline results

Numbers are read from `data/results/nb1_metrics.json`, `data/results/nb2_metrics.json`, and `data/results/nb3_metrics.json`. Floats there are rounded to four decimal places, except the joint notebook's loss gap, which is stored in scientific notation because it is far below 0.0001. Acts is the held-out book. PyTorch matches micrograd on every Acts count below.

| Notebook | Score | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Places, Acts | GLiNER, every span kept | 0.5536 | 1.0 | 0.7127 |
| Places, Acts | GLiNER, score cutoff tuned on Joshua | 0.8046 | 0.9031 | 0.851 |
| Places, Acts | micrograd and PyTorch | 0.8498 | 0.9829 | 0.9115 |
| Concordance, Acts vs spaCy | Keyword "pray" | 1.0 | 0.6842 | 0.8125 |
| Concordance, Acts vs spaCy | Keyword "sin" | 1.0 | 0.4444 | 0.6154 |
| Concordance, Acts vs spaCy | micrograd and PyTorch, prayer | 1.0 | 0.7368 | 0.8485 |
| Concordance, Acts vs spaCy | micrograd and PyTorch, sin | 1.0 | 0.8889 | 0.9412 |
| Joint, Acts, prayer or sin | Trigger-lemma rule | 0.9804 | 0.9259 | 0.9524 |
| Joint, Acts, prayer or sin | Places only, micrograd and PyTorch | 0.0611 | 0.8519 | 0.114 |
| Joint, Acts, prayer or sin | Lemmas only, micrograd and PyTorch | 0.8462 | 0.8148 | 0.8302 |
| Joint, Acts, prayer or sin | Places and lemmas, micrograd and PyTorch | 0.9535 | 0.7593 | 0.8454 |

Places: the saved maximum absolute training-loss gap between micrograd and PyTorch is 0.0. Training used 350 of 1749 Genesis and Exodus spans, hidden size 8, learning rate 0.05, 16 epochs. Joshua F1 was 0.9213 and the Acts cutoff was 0.2828.

Concordance against Nave's on the whole Bible: prayer F1 0.232 (precision 0.4806, recall 0.1529), sin F1 0.2256 (precision 0.2691, recall 0.1942). On Acts against Nave's, the spaCy teacher scores prayer F1 0.4737 and sin F1 0.2963. micrograd and PyTorch score prayer F1 0.3939 and sin F1 0.32. The saved maximum absolute training-loss gap is 0.0, four-decimal rounding of the printed gap 7.383e-15, which is far below 0.0001. Training used 480 of 2746 Genesis and Exodus rows, hidden size 8, learning rate 0.6, 36 epochs.

Joint: hidden size 8, 36 epochs, learning rate 0.4 on the combined model (Joshua chose the same rate for each feature set). Sample 480 of 2746 Genesis and Exodus rows.

## Known limitations

- GLiNER only proposes names. The place classifier cannot recover a name GLiNER never marked.
- Israel, Judah, and Benjamin are lands and also people. The two gazetteers disagree on some verses, and the model can only copy the OpenBible label.
- The concordance network is trained to copy spaCy. A high F1 against the teacher means the rules were reproduced, not that the labels are a complete list of prayer or sin.
- Nave's is an 1897 topical index. It misses verses the rules mark, and it includes verses the rules miss. It is not ground truth.
- 9 of 38 Acts prayer verses use only lemmas that never appear in Genesis or Exodus, so those inputs are absent from the model.
- micrograd is pure Python, so the notebooks train on a capped sample of the training books.
- On the joint task the trigger-lemma rule scores higher than the networks because the prayer-or-sin labels come from those rules. Place flags alone sit on the class-mean loss. Adding them on top of the lemmas is a change of +0.0152 F1 on Acts.
- A place name in a verse is not evidence that the prayer happened at that place.

## Reviews and checks

The `reviews/` folder holds the readiness checks and review notes written while the notebooks were built. They are included so the snapshot has the inspection trail, not only the finished notebooks.
