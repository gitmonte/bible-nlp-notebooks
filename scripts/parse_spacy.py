#!/usr/bin/env python3
"""Cache spaCy tokens for every KJV verse.

Writes data/cache/spacy_tokens.parquet with one row per token:
osisRef, token_index, text, lemma, pos, tag, dep, head_index.

The model name is one setting. Lemma fix-ups live in the notebook, so this
file stores spaCy's own lemmas. Refuses to start while extract_places.py is
running. Set RECOMPUTE_SPACY=1 to rebuild a finished cache.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

SPACY_MODEL = "en_core_web_lg"

ROOT = Path(__file__).resolve().parents[1]
VERSES = ROOT / "data" / "theographic" / "Verses.csv"
OUT = ROOT / "data" / "cache" / "spacy_tokens.parquet"
OLD = ROOT / "old"
BATCH = 64
EXPECTED = 31102


def schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("osisRef", pa.string()),
            ("token_index", pa.int16()),
            ("text", pa.string()),
            ("lemma", pa.string()),
            ("pos", pa.string()),
            ("tag", pa.string()),
            ("dep", pa.string()),
            ("head_index", pa.int16()),
        ]
    )


def archive(path: Path) -> None:
    if not path.exists():
        return
    OLD.mkdir(parents=True, exist_ok=True)
    dest = OLD / f"{path.name}.{time.strftime('%H%M%S')}"
    shutil.copy2(path, dest)
    print(f"copied {path.name} -> {dest}", flush=True)


def places_running() -> bool:
    found = subprocess.run(
        ["pgrep", "-f", "extract_places.py"],
        capture_output=True,
        text=True,
    )
    return found.returncode == 0


def cache_verse_count(path: Path) -> int:
    if not path.exists():
        return 0
    import pandas as pd

    return int(pd.read_parquet(path, columns=["osisRef"])["osisRef"].nunique())


def load_verses():
    import pandas as pd

    verses = pd.read_csv(
        VERSES,
        encoding="utf-8-sig",
        usecols=["osisRef", "verseText"],
    )
    if len(verses) != EXPECTED:
        raise SystemExit(f"expected {EXPECTED} verses, found {len(verses)}")
    verses["verseText"] = verses["verseText"].fillna("").astype(str)
    return verses


def flush(buf: list, writer, tmp: Path):
    if not buf:
        return writer
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = schema()
    table = pa.table(
        {
            "osisRef": [r[0] for r in buf],
            "token_index": [r[1] for r in buf],
            "text": [r[2] for r in buf],
            "lemma": [r[3] for r in buf],
            "pos": [r[4] for r in buf],
            "tag": [r[5] for r in buf],
            "dep": [r[6] for r in buf],
            "head_index": [r[7] for r in buf],
        },
        schema=cols,
    )
    if writer is None:
        writer = pq.ParquetWriter(tmp, cols, compression="snappy")
    writer.write_table(table)
    buf.clear()
    return writer


def main() -> None:
    if places_running():
        raise SystemExit("extract_places.py is running; not loading spaCy")
    import torch

    torch.set_num_threads(3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("RECOMPUTE_SPACY", "") != "1" and cache_verse_count(OUT) == EXPECTED:
        print(f"already done: {OUT}", flush=True)
        return
    if places_running():
        raise SystemExit("extract_places.py is running; not loading spaCy")

    import spacy

    verses = load_verses()
    print(f"loading {SPACY_MODEL}", flush=True)
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])
    print(f"pipes {nlp.pipe_names}", flush=True)

    tmp = OUT.with_suffix(".tmp.parquet")
    writer = None
    buf: list = []
    n = 0
    t0 = time.time()
    pairs = nlp.pipe(
        zip(verses["verseText"], verses["osisRef"]),
        as_tuples=True,
        batch_size=BATCH,
        n_process=1,
    )
    for doc, osis in pairs:
        if len(doc) == 0:
            buf.append((osis, 0, "", "", "", "", "", 0))
        for tok in doc:
            buf.append(
                (
                    osis,
                    tok.i,
                    tok.text,
                    tok.lemma_,
                    tok.pos_,
                    tok.tag_,
                    tok.dep_,
                    tok.head.i,
                )
            )
        n += 1
        if n % 2000 == 0:
            writer = flush(buf, writer, tmp)
            elapsed = time.time() - t0
            rate = n / elapsed if elapsed else 0
            eta = (EXPECTED - n) / rate if rate else 0
            print(
                f"{n}/{EXPECTED} elapsed={elapsed:.0f}s eta={eta:.0f}s",
                flush=True,
            )
    writer = flush(buf, writer, tmp)
    if writer is None:
        raise SystemExit("spaCy produced no tokens")
    writer.close()

    got = cache_verse_count(tmp)
    if got != EXPECTED:
        raise SystemExit(f"expected {EXPECTED} verses in cache, got {got}")
    archive(OUT)
    tmp.replace(OUT)
    elapsed = time.time() - t0
    print(f"wrote {OUT} verses={got} seconds={elapsed:.0f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"parse_spacy failed: {exc}", file=sys.stderr, flush=True)
        raise
