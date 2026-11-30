# Reading places, prayer, and sin in the King James text

## Goal

This project is three short notebooks on the King James Version. Each supervised model is built in micrograd first and then repeated in PyTorch with the same shape, the same starting weights, and the same full-batch steps. The aim is to see what a small model can learn from a few hand-built features, and to check that the two libraries agree.

## Data

The verse text is the King James Version, 31102 verses, taken from Theographic `Verses.csv` so the punctuation stays intact. Verse ids look like `Gen.1.1`. Story order is the row order of that file.

OpenBible's ancient place list supplies coordinates and the verse-to-place tags used as labels in the places notebook. Theographic's place list is a second gazetteer (names, aliases, verse links, and backup coordinates). Nave's Topical Bible, via the BibleData compilation, is the outside check for prayer and sin. Licenses: Theographic is CC BY-SA 4.0, OpenBible is CC BY 4.0, the Nave's compilation is CC BY 4.0 (Nave's itself is public domain), and the King James text is public domain. micrograd is by Andrej Karpathy, MIT.

Training rows are Genesis and Exodus. Joshua is used only to pick the hidden size, learning rate, epoch, and yes/no cutoff. Acts is scored once.

## Notebook 1: places

GLiNER (`urchade/gliner_medium-v2.1`) reads every verse and returns spans it thinks are places, at a low cutoff of 0.3. That pass is cached. It produced 19295 spans in 13197 verses (4803 distinct names). Nothing in the notebook trains GLiNER.

On each span the label is yes when the name is one of the places OpenBible lists on that verse. Theographic's links are only a second opinion. The two labels agree on 18199 of 19295 spans (rate 0.9432).

The classifier's features are small: GLiNER's score, capitalization, a short list of prepositions before or after the span, whether each gazetteer contains the name, and a few shape flags. The loss is mean squared error. micrograd trains first on 350 of 1749 Genesis and Exodus spans. PyTorch then starts from those same initial weights. Joshua chose hidden size 8, learning rate 0.05, 16 epochs, and a cutoff of 0.2828 (Joshua F1 0.9213).

On Acts, keeping every GLiNER span scores F1 0.7127 (precision 0.5536, recall 1.0). A GLiNER score cutoff tuned on Joshua scores F1 0.851 (precision 0.8046, recall 0.9031). micrograd and PyTorch both score precision 0.8498, recall 0.9829, F1 0.9115, accuracy 0.8943. The saved maximum absolute training-loss gap is 0.0, which is the four-decimal rounding of a gap far below 0.0001. The map keeps a place only when the micrograd score clears the Joshua cutoff. It has 66 frames. Of 10123 accepted spans, 8233 had coordinates (8077 from OpenBible, 156 from Theographic) and 1890 had none, so they are not drawn.

![Places across the books](gifs/nb1_places_map.gif)

## Notebook 2: concordance and three measures

spaCy (`en_core_web_lg`) splits every verse into words and records a dictionary form and a grammar link. A fix-up layer then repairs King James spelling (forsook to forsake, saith to say), copies a subject across verbs joined by "and", and treats "kept not" and "hearkened not" as negation. Those repaired links are the teacher. They mark references to God, prayer, and sin.

Across the whole Bible the teacher marks 9064 verses that name God (12237 names), 618 prayer verses, and 1293 sin verses. Against Nave's headings the same rules score prayer F1 0.232 (precision 0.4806, recall 0.1529) and sin F1 0.2256 (precision 0.2691, recall 0.1942). That gap is expected. Nave's is a curated topical index, not a complete list.

The network does not train on Nave's. It trains on the teacher's own prayer and sin columns. Inputs are 0/1 flags: trigger lemmas that occur in Genesis or Exodus after the spelling fix, plus three flags from the same fix-up layer (`cry_call_unto`, `negated_obedience`, `directed_at_god`), plus up to eight context lemmas. Trigger lemmas with no verse in those two books are left out: prayer, supplication, supplicate, intercede, rebellion, disobey, forsake. The sample is 480 rows from 2746 training verses (112 unique marked verses, repeated so the marked half matches the unmarked half). Hidden size is 8. Joshua chose learning rate 0.6 and epoch 36 (mean F1 0.9444). Cutoffs are 0.6754 for prayer and 0.1885 for sin.

On Acts, against the teacher, a keyword rule ("pray" / "sin") scores prayer F1 0.8125 (precision 1.0, recall 0.6842) and sin F1 0.6154 (precision 1.0, recall 0.4444). micrograd and PyTorch both score prayer F1 0.8485 (precision 1.0, recall 0.7368) and sin F1 0.9412 (precision 1.0, recall 0.8889). The same predictions against Nave's on Acts: the teacher has prayer F1 0.4737 and sin F1 0.2963; the keyword rule has prayer F1 0.4063 and sin F1 0.4706; micrograd and PyTorch have prayer F1 0.3939 and sin F1 0.32. 9 of 38 Acts prayer verses use only lemmas that never appear in Genesis or Exodus, so the model has no input for them.

The word cloud is one frame per block of books. The measures chart is the rate of God, prayer, and sin per 100 verses, smoothed across the story, in 119 windows.

![Word cloud by block of books](gifs/nb2_wordcloud.gif)

![God, prayer, and sin across the story](gifs/nb2_measures.gif)

## Notebook 3: one map, then three models

The centerpiece is the joint map, [`gifs/nb3_joint_map.gif`](gifs/nb3_joint_map.gif). Each frame is one book (66 frames, 0.4 MB). A place that GLiNER marked is kept when the name is on the OpenBible list or the Theographic list. OpenBible supplies the coordinates first. At that coordinate the notebook draws three offset bubbles, for references to God, for prayer, and for sin. The counts are smoothed: each new book keeps 0.7 of the previous weight and adds the verses in that book. Bubbles below the draw floor are left off the frame.

Egypt is largest in Deuteronomy. 30% of its smoothed weight sits in the first five books. Its God bubble peaks in Deuteronomy, prayer in Joshua, and sin in Ezekiel. Wilderness is largest in Deuteronomy. 38% of its smoothed weight sits in the first five books. Its God bubble peaks in Deuteronomy, prayer in Judges, and sin in Deuteronomy. Jerusalem is largest in 2 Chronicles. 34% of its smoothed weight sits in the exile books. Its God bubble peaks in 2 Chronicles, prayer in 2 Kings, and sin in 2 Kings. Babylon is largest in Jeremiah. 56% of its smoothed weight sits in the exile books. Its God bubble peaks in Jeremiah, prayer in Jeremiah, and sin in Jeremiah.

Egypt's weight sits mostly in the opening books, then thins out. The wilderness does the same, with sin peaking in Deuteronomy beside the law. Jerusalem grows later: the combined weight peaks in 2 Chronicles, and prayer and sin peak in 2 Kings. Babylon gathers in the exile books, and all three bubbles peak in Jeremiah. That is growth and shrink by place across the story, not a claim that the speaker was standing in the place the verse names.

The model is a smaller question on the same join. The label is positive when notebook 2 marked prayer or sin. God-mentions alone stay negative. Three feature sets are trained separately, each in micrograd and then in a PyTorch twin: place flags only (eight numbers), the notebook 2 lemma list (trigger lemmas that occur in Genesis and Exodus, three fix-up flags, and up to eight context lemmas), and both stacked together (27 inputs). Training uses 480 rows from 2746 Genesis and Exodus verses, hidden size 8, 36 epochs. Joshua picks the learning rate and the epoch. Acts is scored once (54 positives out of 1007).

The trigger-word rule beats the trained models on Acts: F1 0.9524 versus 0.8454 for places and lemmas together, 0.8302 for lemmas only, and 0.114 for places only. The labels were produced by those same rules, so the rule is close to an upper bound and the network did not discover the label. The place network's training loss at the epoch Joshua chose is 0.2498, next to 0.25 for a model that ignores the columns and predicts the sample's positive rate. The place flags did not separate the label. Places on top of the lemma list change Acts F1 by +0.0152 (lemmas 0.8302, both 0.8454). That is not a real gain on this test. Micrograd and PyTorch match on every Acts count. The largest loss gap across the three feature sets is 2.998e-15.

Region rates change between the training books and Acts: any kept place is on 21% of training verses and 27% of Acts; Egypt is on 7% of training verses and 1% of Acts; Jerusalem is on 5% of training verses and 8% of Acts; a place outside those boxes is on 3% of training verses and 15% of Acts. Joshua, which sets the cutoff, is different again: any kept place is on 59% of Joshua and 21% of the training books; Canaan is on 52% of Joshua and 5% of the training books.

![God, prayer, and sin by place](gifs/nb3_joint_map.gif)

## What micrograd and PyTorch showed

In each notebook the PyTorch twin copies micrograd's initial weights and takes the same full-batch steps. The places file stores a maximum absolute loss gap of 0.0 at four decimal places. The concordance file stores 0.0, four-decimal rounding of the printed gap 7.383e-15, which is far below 0.0001. The joint file stores 2.998e-15. At that precision the two libraries match, and their Acts predictions match as well. A small loss gap says the twin is the same calculation. It does not say the calculation is right about Acts.

## Limitations

The place model never sees a name GLiNER missed, and shared names (Israel, Judah, Benjamin) stay noisy because the gazetteers sometimes tag the people and sometimes the land. The concordance model is an imitation of the spaCy rules. Beating the keyword baseline on Acts means it used more of the teacher's own trigger words, not that it found a deeper definition of prayer or sin. Nave's remains a partial index: low recall against it is mostly verses the editor filed under other wording, and low precision is mostly verses the editor did not file. Both models train on a capped sample so micrograd can finish.

The joint model has a sharper limit. The trigger-lemma rule scores F1 0.9524 and the best network scores F1 0.8454, because the labels were built from those rules. Places alone do not carry the label (Acts F1 0.114, training loss 0.2498 against a class-mean loss of 0.25). Stacking places on the lemmas changes Acts F1 by +0.0152. A verse that names Jerusalem can be a genealogy. The map shows where the words sit, not where a prayer was spoken.
