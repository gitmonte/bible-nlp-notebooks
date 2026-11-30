"""GLiNER place spans for every KJV verse. Resumable; writes data/cache/gliner_places.parquet."""

import json
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
OLD = ROOT / "old"
VERSES = ROOT / "data" / "theographic" / "Verses.csv"
OUT = CACHE / "gliner_places.parquet"
PARTIAL = CACHE / "gliner_places_partial.parquet"
PROGRESS = CACHE / "gliner_places_progress.json"

MODEL = "urchade/gliner_medium-v2.1"
LABELS = ["place"]
THRESHOLD = 0.3
BATCH = 32
INFER_BATCH = 16
CKPT_EVERY = 10
COLUMNS = ["osisRef", "book", "chapter", "span", "start", "end", "score"]


def archive(path: Path) -> None:
    if not path.exists():
        return
    OLD.mkdir(parents=True, exist_ok=True)
    dest = OLD / f"{path.name}.{time.strftime('%H%M%S')}"
    path.replace(dest)
    print(f"moved {path.name} -> {dest}", flush=True)


def load_verses() -> pd.DataFrame:
    verses = pd.read_csv(
        VERSES,
        encoding="utf-8-sig",
        usecols=["osisRef", "book", "chapter", "verseText"],
    )
    if len(verses) != 31102:
        raise SystemExit(f"expected 31102 verses, found {len(verses)}")
    return verses


def load_resume(n: int) -> tuple[int, list[dict]]:
    if not (PROGRESS.exists() and PARTIAL.exists()):
        if PROGRESS.exists() or PARTIAL.exists():
            archive(PROGRESS)
            archive(PARTIAL)
        return 0, []
    prog = json.loads(PROGRESS.read_text())
    start = int(prog["next_index"])
    if start < 0 or start > n:
        archive(PROGRESS)
        archive(PARTIAL)
        return 0, []
    rows = pd.read_parquet(PARTIAL).to_dict("records")
    print(f"resume at verse {start}/{n} with {len(rows)} spans", flush=True)
    return start, rows


def write_checkpoint(rows: list[dict], next_index: int) -> None:
    frame = pd.DataFrame(rows, columns=COLUMNS)
    tmp = PARTIAL.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(PARTIAL)
    PROGRESS.write_text(json.dumps({"next_index": next_index, "spans": len(rows)}))


def main() -> None:
    torch.set_num_threads(3)
    CACHE.mkdir(parents=True, exist_ok=True)
    verses = load_verses()
    n = len(verses)
    if OUT.exists() and PROGRESS.exists():
        prog = json.loads(PROGRESS.read_text())
        if int(prog.get("next_index", 0)) >= n:
            print(f"already done: {OUT}", flush=True)
            return
    start, rows = load_resume(n)
    if start >= n:
        pd.DataFrame(rows, columns=COLUMNS).to_parquet(OUT, index=False)
        print(f"wrote {OUT} rows={len(rows)}", flush=True)
        return

    from gliner import GLiNER

    t_load = time.time()
    model = GLiNER.from_pretrained(MODEL)
    print(f"loaded {MODEL} in {time.time() - t_load:.1f}s", flush=True)

    t0 = time.time()
    done_at_start = start
    i = start
    batch_i = 0
    while i < n:
        chunk = verses.iloc[i : i + BATCH]
        texts = [(" " if not isinstance(t, str) or not t.strip() else t) for t in chunk["verseText"]]
        preds = model.inference(texts, LABELS, threshold=THRESHOLD, batch_size=INFER_BATCH)
        if len(preds) != len(texts):
            raise RuntimeError(f"GLiNER returned {len(preds)} rows for {len(texts)} verses at index {i}")
        for (_, verse), ents in zip(chunk.iterrows(), preds):
            for ent in ents:
                if ent.get("label") != "place":
                    continue
                rows.append(
                    {
                        "osisRef": verse["osisRef"],
                        "book": verse["book"],
                        "chapter": verse["chapter"],
                        "span": ent["text"],
                        "start": int(ent["start"]),
                        "end": int(ent["end"]),
                        "score": float(ent["score"]),
                    }
                )
        i += len(chunk)
        batch_i += 1
        if batch_i % CKPT_EVERY == 0 or i >= n:
            write_checkpoint(rows, i)
            elapsed = time.time() - t0
            rate = (i - done_at_start) / elapsed if elapsed else 0
            eta = (n - i) / rate if rate else 0
            print(
                f"{i}/{n} spans={len(rows)} elapsed={elapsed:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    frame = pd.DataFrame(rows, columns=COLUMNS)
    tmp = OUT.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(OUT)
    write_checkpoint(rows, n)
    print(f"wrote {OUT} rows={len(frame)}", flush=True)


if __name__ == "__main__":
    main()
