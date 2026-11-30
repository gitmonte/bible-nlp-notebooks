import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import json
    import os
    import random
    import re
    import subprocess
    import sys
    import time
    from collections import defaultdict
    from io import BytesIO
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import torch
    from PIL import Image
    from micrograd.engine import Value
    from micrograd.nn import MLP

    torch.set_num_threads(3)

    def ensure_datasets(data_dir, only=None):
        # ponytail: only= is for a one-file test; the notebook call fetches every missing file.
        import urllib.request
        from pathlib import Path

        files = {
            "kjv/KJV.csv": "https://raw.githubusercontent.com/scrollmapper/bible_databases/master/formats/csv/KJV.csv",
            "naves/NavesTopicalDictionary.csv": "https://raw.githubusercontent.com/BradyStephenson/bible-data/main/NavesTopicalDictionary.csv",
            "openbible/ancient.jsonl": "https://raw.githubusercontent.com/openbibleinfo/Bible-Geocoding-Data/main/data/ancient.jsonl",
            "openbible/modern.jsonl": "https://raw.githubusercontent.com/openbibleinfo/Bible-Geocoding-Data/main/data/modern.jsonl",
            "theographic/Books.csv": "https://raw.githubusercontent.com/robertrouse/theographic-bible-metadata/master/CSV/Books.csv",
            "theographic/Chapters.csv": "https://raw.githubusercontent.com/robertrouse/theographic-bible-metadata/master/CSV/Chapters.csv",
            "theographic/Events.csv": "https://raw.githubusercontent.com/robertrouse/theographic-bible-metadata/master/CSV/Events.csv",
            "theographic/People.csv": "https://raw.githubusercontent.com/robertrouse/theographic-bible-metadata/master/CSV/People.csv",
            "theographic/Places.csv": "https://raw.githubusercontent.com/robertrouse/theographic-bible-metadata/master/CSV/Places.csv",
            "theographic/Verses.csv": "https://raw.githubusercontent.com/robertrouse/theographic-bible-metadata/master/CSV/Verses.csv",
        }
        data_dir = Path(data_dir)
        wanted = files if only is None else {key: files[key] for key in only}
        for rel, url in wanted.items():
            dest = data_dir / rel
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(dest.suffix + ".partial")
            print(f"downloading {rel}", flush=True)
            try:
                with urllib.request.urlopen(url, timeout=180) as resp:
                    partial.write_bytes(resp.read())
            except Exception as exc:
                partial.unlink(missing_ok=True)
                raise RuntimeError(f"could not download {rel}") from exc
            partial.replace(dest)

    def _project_root():
        try:
            start = Path(__file__).resolve().parent
        except NameError:
            start = Path.cwd()
        candidates = []
        for cand in (start, *start.parents, Path.cwd(), *Path.cwd().parents):
            if cand not in candidates:
                candidates.append(cand)
        for cand in candidates:
            if (cand / "notebooks" / "nb1_places.py").exists() or (
                cand / "notebooks" / "nb2_concordance.py"
            ).exists():
                return cand
        for cand in candidates:
            if (cand / "data" / "theographic" / "Verses.csv").exists():
                return cand
        return Path.cwd()

    ROOT = _project_root()
    DATA_DIR = ROOT / "data"
    ensure_datasets(DATA_DIR)
    SPAN_CACHE = DATA_DIR / "cache" / "gliner_places.parquet"
    METRICS_PATH = DATA_DIR / "results" / "nb1_metrics.json"
    GIF_PATH = ROOT / "gifs" / "nb1_places_map.gif"
    # Set RECOMPUTE_PLACES=1 to ignore the cache and run scripts/extract_places.py.
    RECOMPUTE = os.environ.get("RECOMPUTE_PLACES", "") == "1"

    SEED = 0
    # ponytail: cap rows so pure-Python micrograd stays under about 10 minutes.
    TRAIN_CAP = 350
    MAX_EPOCHS = 16
    HIDDEN_SIZES = (4, 8)
    LEARNING_RATES = (0.01, 0.05)
    PREPS = (
        "in",
        "into",
        "to",
        "unto",
        "from",
        "out",
        "of",
        "at",
        "upon",
        "toward",
        "towards",
        "by",
        "near",
    )
    TRAIN_BOOKS = ("Gen", "Exod")
    TUNE_BOOK = "Josh"
    TEST_BOOK = "Acts"
    FEATURE_NAMES = [
        "gliner_score",
        "cap_first",
        "all_caps",
        "title_case",
        "n_words",
        "n_chars",
        "is_first",
        "has_hyphen",
        "openbible_gazetteer",
        "theographic_gazetteer",
        *[f"prev_{p}" for p in PREPS],
        "next_prep",
        "next_cap",
        "next_end",
    ]


@app.function
def norm_name(text):
    s = str(text).lower()
    s = re.sub(r"[’'`]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = " ".join(s.split())
    if s.startswith("the "):
        s = s[4:]
    return s


@app.function
def name_key(text):
    return norm_name(text).replace(" ", "")


@app.function
def place_keys(names):
    out = set()
    for name in names:
        if name is None or (isinstance(name, float) and np.isnan(name)):
            continue
        key = name_key(name)
        if len(key) >= 2:
            out.add(key)
    return out


@app.function
def put_coord(store, key, lat, lon, priority):
    old = store.get(key)
    if old is None or priority < old[2]:
        store[key] = (float(lat), float(lon), priority)


@app.function
def load_openbible():
    verse_names = defaultdict(set)
    all_names = set()
    coords = {}
    path = DATA_DIR / "openbible" / "ancient.jsonl"
    with path.open() as handle:
        for line in handle:
            place = json.loads(line)
            names = [place.get("friendly_id") or ""]
            names.extend((place.get("translation_name_counts") or {}).keys())
            keys = place_keys(names)
            all_names |= keys
            primary = name_key(place.get("friendly_id") or "")
            latlon = None
            for ident in place.get("identifications") or []:
                for res in ident.get("resolutions") or []:
                    raw = res.get("lonlat") or ""
                    if "," not in raw:
                        continue
                    lon_s, lat_s = raw.split(",", 1)
                    try:
                        latlon = (float(lat_s), float(lon_s))
                    except ValueError:
                        continue
                    break
                if latlon:
                    break
            if latlon:
                for key in keys:
                    put_coord(coords, key, latlon[0], latlon[1], 0 if key == primary else 1)
            for verse in place.get("verses") or []:
                osis = verse.get("osis")
                if osis:
                    verse_names[osis] |= keys
    return verse_names, all_names, coords


@app.function
def load_theographic_places():
    table = pd.read_csv(DATA_DIR / "theographic" / "Places.csv", encoding="utf-8-sig")
    by_id = {}
    all_names = set()
    coords = {}
    for row in table.itertuples(index=False):
        names = [getattr(row, "kjvName", "")]
        aliases = getattr(row, "aliases", "")
        if isinstance(aliases, str) and aliases.strip():
            names.extend(part.strip() for part in aliases.split(","))
        keys = place_keys(names)
        by_id[getattr(row, "placeLookup")] = keys
        all_names |= keys
        primary = name_key(getattr(row, "kjvName", "") or "")
        lat = pd.to_numeric(getattr(row, "latitude"), errors="coerce")
        lon = pd.to_numeric(getattr(row, "longitude"), errors="coerce")
        if pd.notna(lat) and pd.notna(lon):
            for key in keys:
                put_coord(coords, key, lat, lon, 0 if key == primary else 1)
    return by_id, all_names, coords


@app.function
def load_verses():
    verses = pd.read_csv(
        DATA_DIR / "theographic" / "Verses.csv",
        encoding="utf-8-sig",
        usecols=["osisRef", "book", "chapter", "verseText", "places"],
    )
    if len(verses) != 31102:
        raise RuntimeError(f"expected 31102 verses, found {len(verses)}")
    return verses


@app.function
def theographic_verse_names(verses, by_id):
    verse_names = defaultdict(set)
    for osis, raw in zip(verses["osisRef"], verses["places"]):
        if not isinstance(raw, str) or not raw.strip():
            continue
        keys = set()
        for part in raw.split(","):
            keys |= by_id.get(part.strip(), set())
        if keys:
            verse_names[osis] = keys
    return verse_names


@app.function
def load_spans():
    if RECOMPUTE or not SPAN_CACHE.exists():
        print("running scripts/extract_places.py", flush=True)
        subprocess.check_call(
            [sys.executable, str(ROOT / "scripts" / "extract_places.py")],
            cwd=str(ROOT),
        )
    spans = pd.read_parquet(SPAN_CACHE)
    missing = {"osisRef", "book", "chapter", "span", "start", "end", "score"} - set(spans.columns)
    if missing:
        raise RuntimeError(f"span cache missing columns {sorted(missing)}")
    try:
        shown = SPAN_CACHE.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        shown = SPAN_CACHE.name
    print(f"loaded {len(spans)} spans from {shown}", flush=True)
    return spans


@app.function
def neighbors(text, start, end):
    left = text[:start]
    right = text[end:]
    prev_m = re.search(r"([A-Za-z]+)\W*$", left)
    next_m = re.match(r"\W*([A-Za-z]+)", right)
    prev = prev_m.group(1).lower() if prev_m else ""
    nxt = next_m.group(1).lower() if next_m else ""
    is_first = re.search(r"[A-Za-z]", left) is None
    next_cap = bool(next_m and next_m.group(1)[:1].isupper())
    return prev, nxt, is_first, next_cap


@app.function
def feature_row(text, start, end, score, span, ob_all, th_all):
    if end > start:
        prev, nxt, is_first, next_cap = neighbors(text, start, end)
        surface = text[start:end]
    else:
        prev, nxt, is_first, next_cap = "", "", False, False
        surface = str(span)
    letters = [c for c in surface if c.isalpha()]
    words = [w for w in re.split(r"[^A-Za-z]+", surface) if w]
    key = name_key(span)
    values = [
        float(score),
        1.0 if letters and letters[0].isupper() else 0.0,
        1.0 if letters and all(c.isupper() for c in letters) else 0.0,
        1.0 if words and all(w[:1].isupper() for w in words) else 0.0,
        min(len(words), 6) / 6.0,
        min(len(surface), 24) / 24.0,
        1.0 if is_first else 0.0,
        1.0 if "-" in str(span) else 0.0,
        1.0 if key in ob_all else 0.0,
        1.0 if key in th_all else 0.0,
    ]
    values.extend(1.0 if prev == prep else 0.0 for prep in PREPS)
    values.append(1.0 if nxt in PREPS else 0.0)
    values.append(1.0 if next_cap else 0.0)
    values.append(1.0 if nxt == "" else 0.0)
    return values


@app.function
def build_examples(spans, verses, ob_verse, th_verse, ob_all, th_all):
    text_of = dict(zip(verses["osisRef"], verses["verseText"]))
    rows = []
    feats = []
    for rec in spans.itertuples(index=False):
        text = text_of.get(rec.osisRef, "")
        if not isinstance(text, str):
            text = ""
        start, end = int(rec.start), int(rec.end)
        if not (0 <= start < end <= len(text)):
            pos = text.find(str(rec.span)) if rec.span else -1
            start, end = (pos, pos + len(str(rec.span))) if pos >= 0 else (0, 0)
        key = name_key(rec.span)
        rows.append(
            {
                "osisRef": rec.osisRef,
                "book": rec.book,
                "chapter": rec.chapter,
                "span": rec.span,
                "start": start,
                "end": end,
                "score": float(rec.score),
                "name_key": key,
                "y_ob": 1 if key and key in ob_verse.get(rec.osisRef, ()) else 0,
                "y_th": 1 if key and key in th_verse.get(rec.osisRef, ()) else 0,
                "verseText": text,
            }
        )
        feats.append(feature_row(text, start, end, rec.score, rec.span, ob_all, th_all))
    work = pd.DataFrame(rows)
    work["row_id"] = np.arange(len(work))
    matrix = np.asarray(feats, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError(f"feature matrix shape {getattr(matrix, 'shape', None)}")
    return work, matrix


@app.function
def gazetteer_counts(spans, ob_all, th_all):
    both = ob_only = th_only = neither = 0
    for span in spans["span"].dropna().unique():
        key = name_key(span)
        in_ob = key in ob_all
        in_th = key in th_all
        if in_ob and in_th:
            both += 1
        elif in_ob:
            ob_only += 1
        elif in_th:
            th_only += 1
        else:
            neither += 1
    return {
        "unique_names": both + ob_only + th_only + neither,
        "both": both,
        "openbible_only": ob_only,
        "theographic_only": th_only,
        "neither": neither,
        "match_openbible": both + ob_only,
        "match_theographic": both + th_only,
    }


@app.function
def prf(y_true, y_pred):
    y = np.asarray(y_true).astype(int)
    pred = np.asarray(y_pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(y) if len(y) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@app.function
def best_f1_threshold(y_true, scores):
    y = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0:
        return 0.5, 0.0
    positives = int(y.sum())
    if positives == 0:
        return float(scores.max() + 1.0), 0.0
    order = np.argsort(-scores, kind="mergesort")
    labels = y[order]
    ordered = scores[order]
    tp = 0
    fp = 0
    best_f = 0.0
    best_t = float(ordered[-1] + 1.0)
    i = 0
    n = len(labels)
    while i < n:
        j = i
        while j < n and ordered[j] == ordered[i]:
            if labels[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / positives
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        if f1 > best_f:
            best_f = f1
            best_t = float(ordered[i])
        i = j
    return best_t, best_f


@app.function
def unpack(params, nin, nh):
    idx = 0
    w1 = np.empty((nh, nin), dtype=np.float64)
    b1 = np.empty(nh, dtype=np.float64)
    for j in range(nh):
        w1[j] = params[idx : idx + nin]
        idx += nin
        b1[j] = params[idx]
        idx += 1
    w2 = np.asarray(params[idx : idx + nh], dtype=np.float64)
    idx += nh
    b2 = float(params[idx])
    return w1, b1, w2, b2


@app.function
def predict_scores(params, matrix, nh):
    if len(matrix) == 0:
        return np.zeros(0, dtype=np.float64)
    w1, b1, w2, b2 = unpack(params, matrix.shape[1], nh)
    hidden = np.maximum(0.0, matrix @ w1.T + b1)
    return hidden @ w2 + b2


@app.function
def feature_importance(params, nin, nh):
    w1, _b1, w2, _b2 = unpack(params, nin, nh)
    scores = np.abs(w2) @ np.abs(w1)
    order = np.argsort(-scores)
    return pd.DataFrame(
        {"feature": [FEATURE_NAMES[i] for i in order], "importance": scores[order]}
    )


@app.function
def take_sample(frame, n, seed):
    if len(frame) <= n:
        out = frame
    else:
        rng = np.random.default_rng(seed)
        parts = []
        for _label, group in frame.groupby("y_ob"):
            k = int(round(n * len(group) / len(frame)))
            k = min(max(k, 1), len(group))
            chosen = np.sort(rng.choice(len(group), size=k, replace=False))
            parts.append(group.iloc[chosen])
        out = pd.concat(parts, ignore_index=True)
        if len(out) > n:
            keep = np.sort(rng.choice(len(out), size=n, replace=False))
            out = out.iloc[keep]
    return out.sort_values(["osisRef", "start", "span"]).reset_index(drop=True)


@app.function
def train_micrograd(matrix, labels, tune_x, tune_y, nh, lr, epochs, seed):
    random.seed(seed)
    model = MLP(matrix.shape[1], [nh, 1])
    init = [p.data for p in model.parameters()]
    hist = []
    snaps = []
    n = len(labels)
    for epoch in range(1, epochs + 1):
        model.zero_grad()
        total = Value(0.0)
        for i in range(n):
            pred = model([Value(float(v)) for v in matrix[i]])
            total = total + (pred - float(labels[i])) ** 2
        loss = total * (1.0 / n)
        loss.backward()
        for param in model.parameters():
            param.data -= lr * param.grad
        snap = [p.data for p in model.parameters()]
        tune_scores = predict_scores(snap, tune_x, nh)
        tune_loss = float(np.mean((tune_scores - tune_y) ** 2))
        threshold, tune_f1 = best_f1_threshold(tune_y, tune_scores)
        hist.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.data),
                "tune_loss": tune_loss,
                "tune_f1": float(tune_f1),
                "threshold": float(threshold),
            }
        )
        snaps.append(snap)
        print(
            f"nh={nh} lr={lr} epoch {epoch} train {loss.data:.4f} "
            f"tune {tune_loss:.4f} joshua_f1 {tune_f1:.3f}",
            flush=True,
        )
    return init, hist, snaps


@app.function
def build_torch(init, nin, nh):
    net = torch.nn.Sequential(
        torch.nn.Linear(nin, nh),
        torch.nn.ReLU(),
        torch.nn.Linear(nh, 1),
    ).double()
    idx = 0
    with torch.no_grad():
        for j in range(nh):
            net[0].weight[j] = torch.tensor(init[idx : idx + nin], dtype=torch.float64)
            idx += nin
            net[0].bias[j] = float(init[idx])
            idx += 1
        net[2].weight[0] = torch.tensor(init[idx : idx + nh], dtype=torch.float64)
        idx += nh
        net[2].bias[0] = float(init[idx])
        idx += 1
    if idx != len(init):
        raise RuntimeError(f"init length {len(init)} unpacked as {idx}")
    return net


@app.function
def train_torch(init, matrix, labels, tune_x, tune_y, nh, lr, epochs):
    net = build_torch(init, matrix.shape[1], nh)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    x = torch.tensor(np.ascontiguousarray(matrix), dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    xt = torch.tensor(np.ascontiguousarray(tune_x), dtype=torch.float64)
    yt = torch.tensor(tune_y, dtype=torch.float64)
    hist = []
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        pred = net(x).squeeze(-1)
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            tune_loss = ((net(xt).squeeze(-1) - yt) ** 2).mean()
        hist.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.detach()),
                "tune_loss": float(tune_loss),
            }
        )
    return net, hist


@app.function
def choose_model(train_x, train_y, tune_x, tune_y):
    best = None
    for nh in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            init, hist, snaps = train_micrograd(
                train_x, train_y, tune_x, tune_y, nh, lr, MAX_EPOCHS, SEED
            )
            # Epoch 1 can win on F1 while the scores are still the random start.
            # ponytail: require the training loss to fall below 0.5 before an epoch can win.
            fitted = [
                row
                for row in hist
                if np.isfinite(row["train_loss"]) and row["train_loss"] < 0.5
            ]
            pool = fitted or [
                row for row in hist if np.isfinite(row["train_loss"]) and row["train_loss"] <= 100
            ]
            for row in pool:
                snap = snaps[row["epoch"] - 1]
                rank = (row["tune_f1"], -row["tune_loss"], -row["epoch"])
                if best is None or rank > best["rank"]:
                    best = {
                        "rank": rank,
                        "nh": nh,
                        "lr": lr,
                        "epoch": row["epoch"],
                        "threshold": row["threshold"],
                        "tune_f1": row["tune_f1"],
                        "init": init,
                        "hist": hist[: row["epoch"]],
                        "snap": snap,
                    }
    if best is None:
        raise RuntimeError("every micrograd run diverged")
    return best


@app.function
def check_basics():
    assert name_key("Beer-sheba") == name_key("Beersheba")
    assert name_key("The Nile") == name_key("nile")
    got = prf([1, 0, 1], [1, 1, 0])
    assert (got["tp"], got["fp"], got["fn"]) == (1, 1, 1)
    threshold, f1 = best_f1_threshold([0, 1, 1], [0.1, 0.4, 0.9])
    assert abs(threshold - 0.4) < 1e-9 and abs(f1 - 1.0) < 1e-9
    row = feature_row("In Egypt.", 3, 8, 0.5, "Egypt", {"egypt"}, set())
    assert len(row) == len(FEATURE_NAMES)
    assert row[FEATURE_NAMES.index("prev_in")] == 1.0
    assert row[FEATURE_NAMES.index("openbible_gazetteer")] == 1.0


@app.function
def round_metrics(rows):
    frame = pd.DataFrame(rows)
    for col in ("precision", "recall", "f1", "accuracy"):
        frame[col] = frame[col].map(lambda v: round(float(v), 3))
    return frame


@app.function
def plain_feature(feature):
    words = {
        "gliner_score": "GLiNER's confidence",
        "cap_first": "a capital first letter",
        "all_caps": "an all-capital span",
        "title_case": "each word capitalized",
        "n_words": "the number of words in the span",
        "n_chars": "the length of the span",
        "is_first": "the span being the first word of the verse",
        "has_hyphen": "a hyphen inside the span",
        "openbible_gazetteer": "a name listed in OpenBible",
        "theographic_gazetteer": "a name listed in Theographic",
        "next_prep": "a preposition after the span",
        "next_cap": "a capital letter on the next word",
        "next_end": "the span ending the verse",
    }
    if feature in words:
        return words[feature]
    if feature.startswith("prev_"):
        return f"the previous word being '{feature[5:]}'"
    return feature


@app.function
def snippet(text, start, end):
    if not isinstance(text, str) or not text:
        return ""
    a = max(0, int(start) - 45)
    b = min(len(text), int(end) + 45)
    return text[a:b].replace("\n", " ")


@app.function
def mistake_table(frame):
    cols = ["osisRef", "span", "score", "mg_score", "y_ob", "y_th", "snippet"]
    if frame.empty:
        return pd.DataFrame(columns=cols)
    out = frame.copy()
    out["snippet"] = [
        snippet(t, a, b) for t, a, b in zip(out["verseText"], out["start"], out["end"])
    ]
    out = out.sort_values("mg_score", ascending=False)
    out = out[cols].head(5).reset_index(drop=True)
    for col in ("score", "mg_score"):
        out[col] = out[col].map(lambda v: round(float(v), 4))
    return out


@app.function
def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        if not np.isfinite(float(obj)):
            return None
        return round(float(obj), 4)
    return obj


@app.function
def places_in_rows(frame):
    cols = ["place", "n", "lat", "lon"]
    if frame.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for _key, group in frame.groupby("name_key"):
        if not group["name_key"].iloc[0] or pd.isna(group["lat"].iloc[0]):
            continue
        rows.append(
            {
                "place": group["span"].value_counts().index[0],
                "n": int(len(group)),
                "lat": float(group["lat"].iloc[0]),
                "lon": float(group["lon"].iloc[0]),
            }
        )
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


@app.function
def geo_limits(frame):
    if frame.empty:
        return (-12.0, 55.0), (28.0, 43.0)
    lon0, lon1 = float(frame["lon"].min()) - 2.0, float(frame["lon"].max()) + 2.0
    lat0, lat1 = float(frame["lat"].min()) - 1.5, float(frame["lat"].max()) + 1.5
    if lon1 - lon0 < 8:
        mid = (lon0 + lon1) / 2
        lon0, lon1 = mid - 4, mid + 4
    if lat1 - lat0 < 6:
        mid = (lat0 + lat1) / 2
        lat0, lat1 = mid - 3, mid + 3
    return (lon0, lon1), (lat0, lat1)


@app.function
def map_trace(places, title, lon_lim, lat_lim):
    if places.empty:
        return go.Scattergeo(
            lon=[(lon_lim[0] + lon_lim[1]) / 2],
            lat=[(lat_lim[0] + lat_lim[1]) / 2],
            text=[title],
            marker=dict(size=1, color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name=title,
        )
    scale = max(int(places["n"].max()), 1)
    sizes = (8 + 28 * places["n"].to_numpy() / scale).tolist()
    labels = [f"{place} ({n})" for place, n in zip(places["place"], places["n"])]
    return go.Scattergeo(
        lon=places["lon"].tolist(),
        lat=places["lat"].tolist(),
        text=labels,
        hovertemplate="%{text}<extra></extra>",
        marker=dict(size=sizes, color="#1f4b6e"),
        name=title,
    )


@app.function
def render_gif_frame(title, places, lon_lim, lat_lim):
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=90)
    fig.patch.set_facecolor("#f7f4ee")
    ax.set_facecolor("#e7f0f6")
    ax.set_xlim(*lon_lim)
    ax.set_ylim(*lat_lim)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    ax.grid(True, color="#c5d5e0", linewidth=0.4)
    if places.empty:
        ax.text(
            0.5,
            0.5,
            "No accepted places with coordinates",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
    else:
        scale = max(int(places["n"].max()), 1)
        sizes = 28 + 220 * places["n"].to_numpy() / scale
        ax.scatter(
            places["lon"],
            places["lat"],
            s=sizes,
            c="#1f4b6e",
            alpha=0.85,
            linewidths=0,
        )
        for rec in places.nlargest(min(6, len(places)), "n").itertuples(index=False):
            ax.annotate(
                rec.place,
                (rec.lon, rec.lat),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    image.load()
    return image


@app.function
def save_gif(images, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def dump(frames):
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=400,
            loop=0,
            optimize=True,
        )

    dump(images)
    if path.stat().st_size > 14_000_000:
        small = [
            im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.Resampling.LANCZOS)
            for im in images
        ]
        dump(small)
    return path.stat().st_size


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
# Places in the King James Bible

This notebook asks one question. When a name-finder marks a span as a place, is that span really a place in that verse?

The text is the King James Version, one row per verse, in canonical order. OpenBible's ancient place list supplies coordinates and the verse tags used as gold labels. Theographic's place list is a second gazetteer: names, aliases, verse links, and backup coordinates. If those files are missing, the notebook downloads them into `data/` from the official sources.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
## What GLiNER is doing

GLiNER is a ready-made name finder. It reads a verse, you tell it the kind of name you want, and it returns the words it thinks fit, plus a confidence score. Nothing here trains GLiNER. The heavy pass uses `urchade/gliner_medium-v2.1` on all 31,102 verses, keeps spans labeled "place", and uses a low cutoff of 0.3 so later steps still see weak candidates. Results are cached in `data/cache/gliner_places.parquet`. Set `RECOMPUTE_PLACES=1` to run that pass again.
        """
    )
    return


@app.cell
def _():
    check_basics()
    started = time.time()
    verses = load_verses()
    ob_verse, ob_all, ob_coord = load_openbible()
    by_id, th_all, th_coord = load_theographic_places()
    th_verse = theographic_verse_names(verses, by_id)
    jerusalem = ob_coord.get("jerusalem") or th_coord.get("jerusalem")
    if jerusalem is not None:
        _lat, _lon, _priority = jerusalem
        if not (30 < _lat < 33 and 34 < _lon < 37):
            raise RuntimeError(f"Jerusalem coordinates look swapped: {_lat}, {_lon}")
    spans = load_spans()
    return (
        by_id,
        ob_all,
        ob_coord,
        ob_verse,
        spans,
        started,
        th_all,
        th_coord,
        th_verse,
        verses,
    )


@app.cell
def _(mo, ob_all, spans, th_all):
    name_match = gazetteer_counts(spans, ob_all, th_all)
    name_table = pd.DataFrame(
        [
            {
                "unique GLiNER names": name_match["unique_names"],
                "OpenBible and Theographic": name_match["both"],
                "OpenBible only": name_match["openbible_only"],
                "Theographic only": name_match["theographic_only"],
                "neither gazetteer": name_match["neither"],
            }
        ]
    )
    mo.md(
        f"""
## How many names the gazetteers already know

GLiNER returned **{len(spans):,}** spans from **{spans['osisRef'].nunique():,}** verses. A name "matches" a gazetteer when the span and a listed name are the same string after lowercasing and removing spaces, hyphens, and punctuation. **{name_match['match_openbible']:,}** distinct names are in OpenBible and **{name_match['match_theographic']:,}** are in Theographic.
        """
    )
    return (name_match, name_table)


@app.cell
def _(name_table):
    name_table
    return


@app.cell
def _(spans):
    sample_spans = spans[["osisRef", "book", "span", "score"]].head(8).copy()
    sample_spans["score"] = sample_spans["score"].map(lambda v: round(float(v), 4))
    sample_spans
    return


@app.cell
def _(mo):
    mo.md(
        """
## Is this span really a place?

Gold comes from OpenBible's tags for that verse. If the span's name is one of the places OpenBible lists on the verse, the label is yes. Theographic's verse-to-place links are a second opinion, used to measure agreement, not to train the model.

The features are small on purpose: GLiNER's score, capitalization, the previous word when it is one of *in, into, to, unto, from, out, of, at, upon, toward, by, near*, the next word when it is a preposition or a capital, whether each gazetteer contains the name, the span's length, a hyphen, and whether the span opens the verse.

Training rows are Genesis and Exodus. Joshua picks the hidden-layer size, the learning rate, the number of epochs, and the yes/no cutoff. Acts is scored once, after those choices are locked. The loss is mean squared error between the network's score and the 0/1 label. micrograd trains first. PyTorch then trains the same shape from the same starting weights, with full-batch gradient descent and the same learning rate.
        """
    )
    return


@app.cell
def _(ob_all, ob_verse, spans, th_all, th_verse, verses):
    work, features = build_examples(spans, verses, ob_verse, th_verse, ob_all, th_all)
    agree = int((work["y_ob"] == work["y_th"]).sum())
    agreement = {
        "n": int(len(work)),
        "agree": agree,
        "rate": agree / len(work) if len(work) else 0.0,
        "both_positive": int(((work.y_ob == 1) & (work.y_th == 1)).sum()),
        "openbible_only": int(((work.y_ob == 1) & (work.y_th == 0)).sum()),
        "theographic_only": int(((work.y_ob == 0) & (work.y_th == 1)).sum()),
        "both_negative": int(((work.y_ob == 0) & (work.y_th == 0)).sum()),
    }
    split_rows = work["book"].isin(TRAIN_BOOKS)
    split_table = pd.DataFrame(
        [
            {
                "split": "train Genesis + Exodus",
                "spans": int(split_rows.sum()),
                "openbible places": int(work.loc[split_rows, "y_ob"].sum()),
            },
            {
                "split": "tune Joshua",
                "spans": int((work.book == TUNE_BOOK).sum()),
                "openbible places": int(work.loc[work.book == TUNE_BOOK, "y_ob"].sum()),
            },
            {
                "split": "test Acts",
                "spans": int((work.book == TEST_BOOK).sum()),
                "openbible places": int(work.loc[work.book == TEST_BOOK, "y_ob"].sum()),
            },
        ]
    )
    return (agreement, features, split_table, work)


@app.cell
def _(agreement, mo, split_table):
    mo.md(
        f"""
## Do the two gazetteers agree?

On each GLiNER span, the OpenBible label and the Theographic label agree **{agreement['agree']:,}** times out of **{agreement['n']:,}** ({agreement['rate']:.1%}). Both say yes on **{agreement['both_positive']:,}** spans. OpenBible alone says yes on **{agreement['openbible_only']:,}**. Theographic alone says yes on **{agreement['theographic_only']:,}**. The gaps are label noise: the lists tag different verses, and a name like Israel can be a people in one list's judgment and a place in the other's.
        """
    )
    return


@app.cell
def _(split_table):
    split_table
    return


@app.cell
def _(features, ob_coord, th_coord, work):
    train_rows = work[work["book"].isin(TRAIN_BOOKS)]
    if len(train_rows) < 20 or (work["book"] == TUNE_BOOK).sum() < 20 or (work["book"] == TEST_BOOK).sum() < 20:
        raise RuntimeError("a required book split has fewer than 20 spans")
    sample = take_sample(train_rows, TRAIN_CAP, SEED)
    train_x = features[sample["row_id"].to_numpy()]
    train_y = sample["y_ob"].to_numpy(dtype=np.float64)
    tune_id = work.loc[work["book"] == TUNE_BOOK, "row_id"].to_numpy()
    test_id = work.loc[work["book"] == TEST_BOOK, "row_id"].to_numpy()
    tune_x = features[tune_id]
    tune_y = work.loc[tune_id, "y_ob"].to_numpy(dtype=np.float64)
    test_x = features[test_id]
    test_y = work.loc[test_id, "y_ob"].to_numpy(dtype=np.float64)
    tune_gliner = work.loc[tune_id, "score"].to_numpy(dtype=np.float64)
    test_gliner = work.loc[test_id, "score"].to_numpy(dtype=np.float64)
    print(
        f"training on {len(sample)} of {len(train_rows)} Genesis+Exodus spans "
        f"({sample['y_ob'].mean():.1%} positive)",
        flush=True,
    )
    chosen = choose_model(train_x, train_y, tune_x, tune_y)
    net, pt_hist = train_torch(
        chosen["init"],
        train_x,
        train_y,
        tune_x,
        tune_y,
        chosen["nh"],
        chosen["lr"],
        chosen["epoch"],
    )
    mg_hist = chosen["hist"]
    if len(mg_hist) != len(pt_hist):
        raise RuntimeError("micrograd and PyTorch epoch counts differ")
    loss_table = pd.DataFrame(
        {
            "epoch": [row["epoch"] for row in mg_hist],
            "micrograd_train": [row["train_loss"] for row in mg_hist],
            "pytorch_train": [row["train_loss"] for row in pt_hist],
            "micrograd_tune": [row["tune_loss"] for row in mg_hist],
            "pytorch_tune": [row["tune_loss"] for row in pt_hist],
        }
    )
    loss_table["abs_diff"] = (loss_table["micrograd_train"] - loss_table["pytorch_train"]).abs()
    max_diff = float(loss_table["abs_diff"].max())
    print(f"max abs train-loss difference {max_diff:.3e}", flush=True)
    if max_diff > 1e-5:
        raise RuntimeError(f"micrograd and PyTorch losses diverged by {max_diff}")

    mg_test = predict_scores(chosen["snap"], test_x, chosen["nh"])
    with torch.no_grad():
        pt_test = (
            net(torch.tensor(test_x, dtype=torch.float64)).squeeze(-1).detach().numpy()
        )
    threshold = chosen["threshold"]
    gliner_threshold, _gliner_f1 = best_f1_threshold(tune_y, tune_gliner)
    metrics = {
        "baseline_all_spans": prf(test_y, np.ones(len(test_y), dtype=int)),
        "baseline_tuned_score": prf(test_y, (test_gliner >= gliner_threshold).astype(int)),
        "micrograd": prf(test_y, (mg_test >= threshold).astype(int)),
        "pytorch": prf(test_y, (pt_test >= threshold).astype(int)),
    }
    all_scores = predict_scores(chosen["snap"], features, chosen["nh"])
    scored = work.copy()
    scored["mg_score"] = all_scores
    scored["accept"] = (all_scores >= threshold).astype(int)
    lats = []
    lons = []
    sources = []
    for _key in scored["name_key"]:
        if _key in ob_coord:
            _lat, _lon, _priority = ob_coord[_key]
            lats.append(_lat)
            lons.append(_lon)
            sources.append("openbible")
        elif _key in th_coord:
            _lat, _lon, _priority = th_coord[_key]
            lats.append(_lat)
            lons.append(_lon)
            sources.append("theographic")
        else:
            lats.append(np.nan)
            lons.append(np.nan)
            sources.append("")
    scored["lat"] = lats
    scored["lon"] = lons
    scored["coord_source"] = sources
    model_result = {
        "chosen": {k: chosen[k] for k in ("nh", "lr", "epoch", "threshold", "tune_f1")},
        "train_available": int(len(train_rows)),
        "train_used": int(len(sample)),
        "gliner_threshold": float(gliner_threshold),
        "max_diff": max_diff,
        "metrics": metrics,
        "importance": feature_importance(chosen["snap"], features.shape[1], chosen["nh"]),
    }
    return (loss_table, metrics, model_result, scored)


@app.cell
def _(loss_table):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(loss_table["epoch"], loss_table["micrograd_train"], label="micrograd train")
    ax.plot(loss_table["epoch"], loss_table["micrograd_tune"], label="micrograd tune (Joshua)")
    ax.plot(loss_table["epoch"], loss_table["pytorch_train"], linestyle="--", label="PyTorch train")
    ax.plot(loss_table["epoch"], loss_table["pytorch_tune"], linestyle="--", label="PyTorch tune (Joshua)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error")
    ax.set_title("Same network, two libraries")
    ax.legend()
    fig.tight_layout()
    fig
    return (fig,)


@app.cell
def _(loss_table, model_result, mo):
    shown = loss_table.copy()
    for col in ("micrograd_train", "pytorch_train", "micrograd_tune", "pytorch_tune", "abs_diff"):
        shown[col] = shown[col].map(lambda v: f"{v:.6f}")
    mo.md(
        f"""
## Loss comparison

The lines above are the training loss and the Joshua loss. The table is the per-epoch gap between micrograd and PyTorch on the training loss. The largest absolute gap is **{model_result['max_diff']:.3e}**.
        """
    )
    return (shown,)


@app.cell
def _(shown):
    shown
    return


@app.cell
def _(metrics, model_result, mo):
    metric_table = round_metrics(
        [
            {"model": "GLiNER, every span is a place", **metrics["baseline_all_spans"]},
            {
                "model": f"GLiNER, score >= {model_result['gliner_threshold']:.2f}",
                **metrics["baseline_tuned_score"],
            },
            {
                "model": f"micrograd, score >= {model_result['chosen']['threshold']:.2f}",
                **metrics["micrograd"],
            },
            {
                "model": f"PyTorch, score >= {model_result['chosen']['threshold']:.2f}",
                **metrics["pytorch"],
            },
        ]
    )
    cfg = model_result["chosen"]
    mo.md(
        f"""
## Acts, scored once

Joshua chose hidden size **{cfg['nh']}**, learning rate **{cfg['lr']}**, **{cfg['epoch']}** epochs, and a cutoff of **{cfg['threshold']:.2f}** (Joshua F1 {cfg['tune_f1']:.3f}). The GLiNER score cutoff, chosen on Joshua alone, is **{model_result['gliner_threshold']:.2f}**. The table is precision, recall, F1, and accuracy on Acts.
        """
    )
    return (metric_table,)


@app.cell
def _(metric_table):
    metric_table
    return


@app.cell
def _(mo, model_result):
    top = model_result["importance"].head(4)
    _bits = [
        f"{plain_feature(row.feature)} ({row.importance:.2f})"
        for row in top.itertuples(index=False)
    ]
    weight_table = model_result["importance"].head(10).copy()
    weight_table["importance"] = weight_table["importance"].round(3)
    _ranked = model_result["importance"].reset_index(drop=True)

    def _rank_phrase(feature, plain):
        hit = _ranked.index[_ranked["feature"] == feature]
        if len(hit) == 0:
            return f"{plain} is absent from this fit."
        i = int(hit[0])
        score = float(_ranked.loc[i, "importance"])
        return f"{plain} is rank {i + 1} of {len(_ranked)} (weight {score:.2f})."

    _gaz_line = (
        _rank_phrase("openbible_gazetteer", "The OpenBible gazetteer feature")
        + " "
        + _rank_phrase("theographic_gazetteer", "The Theographic gazetteer feature")
    )
    mo.md(
        f"""
## What micrograd learned

The network is one small hidden layer. A feature matters here in proportion to how strongly it pushes the hidden layer and how strongly that hidden unit pushes the final score. The largest influences are {_bits[0]}, {_bits[1]}, {_bits[2]}, and {_bits[3]}.

{_gaz_line} Training used **{model_result['train_used']}** of **{model_result['train_available']}** Genesis and Exodus spans so micrograd could finish on this machine.
        """
    )
    return (weight_table,)


@app.cell
def _(weight_table):
    weight_table
    return


@app.cell
def _(model_result, mo, scored):
    test = scored[scored["book"] == TEST_BOOK]
    false_pos = mistake_table(test[(test["accept"] == 1) & (test["y_ob"] == 0)])
    false_neg = mistake_table(test[(test["accept"] == 0) & (test["y_ob"] == 1)])
    focus = test[test["name_key"].isin(["israel", "judah", "benjamin", "jerusalem", "egypt"])]
    if focus.empty:
        focus_line = "Acts produced none of the watched names Israel, Judah, Benjamin, Jerusalem, and Egypt."
    else:
        _bits = []
        for _key, _group in focus.groupby("name_key"):
            _bits.append(
                f"{_key}: {int(_group['y_ob'].sum())}/{len(_group)} tagged by OpenBible, "
                f"{int(_group['accept'].sum())}/{len(_group)} accepted"
            )
        focus_line = "On Acts, " + "; ".join(_bits) + "."
    mo.md(
        f"""
## Where this falls short

The Acts micrograd row has **{model_result['metrics']['micrograd']['fp']}** false positives and **{model_result['metrics']['micrograd']['fn']}** false negatives against OpenBible. Two kinds of error show up in this corpus.

People and places share names. Israel, Judah, and Benjamin are lands and also ancestors or nations. OpenBible sometimes tags the place on a verse that is talking about the people, and sometimes does not tag a verse that names the land. The model can only copy that label, so those verses stay noisy. {focus_line}

GLiNER also misses names, and this classifier never sees a name GLiNER did not underline. A low GLiNER cutoff lets extra spans in. The cutoff tuned above throws some of them out, and it also throws out real places whose score was timid. Spelling adds another miss: Beer-sheba and Beersheba match, but an extra letter between the King James spelling and the gazetteer does not.

The first table is Acts spans the model accepted that OpenBible does not tag. The second is Acts spans OpenBible tags that the model rejected.
        """
    )
    return (false_neg, false_pos)


@app.cell
def _(false_pos, mo):
    mo.md("**Accepted on Acts, OpenBible says no**")
    return


@app.cell
def _(false_pos):
    false_pos
    return


@app.cell
def _(mo):
    mo.md("**Rejected on Acts, OpenBible says yes**")
    return


@app.cell
def _(false_neg):
    false_neg
    return


@app.cell
def _(mo):
    mo.md(
        """
## The map

Each frame is one book, in canonical order. A dot is a place name the classifier accepted in that book. The size is the number of accepted mentions. Coordinates come from OpenBible first. Theographic's latitude and longitude fill in names OpenBible does not locate. Gold labels do not decide which dots appear. The Plotly figure below is the interactive animation. The same frames are written to `gifs/nb1_places_map.gif`.
        """
    )
    return


@app.cell
def _(model_result, scored):
    books = pd.read_csv(DATA_DIR / "theographic" / "Books.csv", encoding="utf-8-sig")
    books = books.sort_values("bookOrder")
    titles = dict(zip(books["osisName"], books["bookName"]))
    sequence = [book for book in books["osisName"].tolist() if book in set(scored["book"])]
    accepted = scored[(scored["accept"] == 1) & scored["lat"].notna()]
    by_book = {book: places_in_rows(accepted[accepted["book"] == book]) for book in sequence}
    plotted = pd.concat(by_book.values(), ignore_index=True) if sequence else pd.DataFrame()
    lon_lim, lat_lim = geo_limits(plotted)
    traces = []
    frames = []
    for book in sequence:
        title = titles.get(book, book)
        trace = map_trace(by_book[book], title, lon_lim, lat_lim)
        traces.append(trace)
        frames.append(go.Frame(data=[trace], name=title))
    animation = go.Figure(
        data=[traces[0]],
        frames=frames,
        layout=go.Layout(
            template="none",
            title="Accepted places, book by book",
            showlegend=False,
            geo=dict(
                projection_type="natural earth",
                showland=True,
                landcolor="#efe6d6",
                showocean=True,
                oceancolor="#d5e3ef",
                showcountries=True,
                countrycolor="#b9b2a4",
                showcoastlines=True,
                coastlinecolor="#8d8678",
                lataxis_range=[lat_lim[0], lat_lim[1]],
                lonaxis_range=[lon_lim[0], lon_lim[1]],
                bgcolor="#f7f4ee",
            ),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    x=0.05,
                    y=0.05,
                    buttons=[
                        dict(
                            label="Play",
                            method="animate",
                            args=[
                                None,
                                {
                                    "frame": {"duration": 500, "redraw": True},
                                    "fromcurrent": True,
                                    "transition": {"duration": 0},
                                },
                            ],
                        ),
                        dict(
                            label="Pause",
                            method="animate",
                            args=[
                                [None],
                                {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"},
                            ],
                        ),
                    ],
                )
            ],
            sliders=[
                dict(
                    active=0,
                    steps=[
                        dict(
                            method="animate",
                            label=titles.get(book, book),
                            args=[
                                [titles.get(book, book)],
                                {
                                    "mode": "immediate",
                                    "frame": {"duration": 0, "redraw": True},
                                },
                            ],
                        )
                        for book in sequence
                    ],
                )
            ],
            margin=dict(l=0, r=0, t=48, b=0),
            height=520,
        ),
    )
    images = [
        render_gif_frame(titles.get(book, book), by_book[book], lon_lim, lat_lim)
        for book in sequence
    ]
    if len(images) < 2:
        raise RuntimeError("GIF needs more than one frame")
    gif_bytes = save_gif(images, GIF_PATH)
    with Image.open(GIF_PATH) as saved:
        if getattr(saved, "n_frames", 1) < 2:
            raise RuntimeError("gif did not animate")
    if gif_bytes >= 15_000_000:
        raise RuntimeError(f"gif is {gif_bytes} bytes")
    missing_coords = int(((scored["accept"] == 1) & scored["lat"].isna()).sum())
    map_stats = {
        "frames": len(sequence),
        "accepted_spans": int(scored["accept"].sum()),
        "plotted_rows": int(len(accepted)),
        "missing_coordinates": missing_coords,
        "gif_bytes": int(gif_bytes),
        "openbible_coords": int((accepted["coord_source"] == "openbible").sum()),
        "theographic_coords": int((accepted["coord_source"] == "theographic").sum()),
        "threshold": model_result["chosen"]["threshold"],
    }
    return (animation, map_stats)


@app.cell
def _(animation):
    animation
    return


@app.cell
def _(map_stats, mo):
    mo.md(
        f"""
The GIF has **{map_stats['frames']}** frames and is **{map_stats['gif_bytes'] / 1_000_000:.1f} MB**. The classifier accepted **{map_stats['accepted_spans']:,}** spans. **{map_stats['plotted_rows']:,}** of those had coordinates (**{map_stats['openbible_coords']:,}** from OpenBible, **{map_stats['theographic_coords']:,}** from Theographic). **{map_stats['missing_coordinates']:,}** accepted spans have no point on either list, so they are not drawn. The cutoff on the map is the Joshua cutoff, **{map_stats['threshold']:.2f}**.
        """
    )
    return


@app.cell
def _(
    agreement,
    loss_table,
    map_stats,
    metrics,
    model_result,
    name_match,
    spans,
    started,
):
    payload = {
        "gliner": {
            "model": "urchade/gliner_medium-v2.1",
            "threshold": 0.3,
            "n_verses": 31102,
            "n_spans": int(len(spans)),
            "n_verses_with_spans": int(spans["osisRef"].nunique()),
            "n_unique_names": name_match["unique_names"],
        },
        "gazetteer_name_match": name_match,
        "label_agreement": agreement,
        "training": {
            "books": list(TRAIN_BOOKS),
            "tune_book": TUNE_BOOK,
            "test_book": TEST_BOOK,
            "rows_available": model_result["train_available"],
            "rows_used": model_result["train_used"],
            "hidden": model_result["chosen"]["nh"],
            "lr": model_result["chosen"]["lr"],
            "epochs": model_result["chosen"]["epoch"],
            "threshold": model_result["chosen"]["threshold"],
            "joshua_f1": model_result["chosen"]["tune_f1"],
            "seed": SEED,
            "loss": "mean squared error",
            "gliner_score_threshold": model_result["gliner_threshold"],
        },
        "acts": metrics,
        "loss_max_abs_diff": model_result["max_diff"],
        "loss_by_epoch": loss_table.to_dict(orient="records"),
        "top_features": model_result["importance"].head(8).to_dict(orient="records"),
        "map": {
            **map_stats,
            "gif": "gifs/nb1_places_map.gif",
            "rule": "micrograd score at the Joshua-chosen threshold; OpenBible coordinates, Theographic lat/long as fallback",
        },
        "runtime_sec": round(time.time() - started, 1),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(jsonable(payload), indent=2))
    print(json.dumps(jsonable(payload), indent=2), flush=True)
    return (payload,)


if __name__ == "__main__":
    app.run()
