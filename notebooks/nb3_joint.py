import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import csv
    import json
    import os
    import random
    import re
    import shutil
    import subprocess
    import sys
    import time
    from collections import Counter
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import torch
    from PIL import Image
    from io import BytesIO
    from micrograd.engine import Value
    from micrograd.nn import MLP
    from plotly.subplots import make_subplots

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
    MEASURES_PATH = DATA_DIR / "cache" / "nb2_verse_measures.parquet"
    TOKEN_CACHE = DATA_DIR / "cache" / "spacy_tokens.parquet"
    METRICS_PATH = DATA_DIR / "results" / "nb3_metrics.json"
    GIF_PATH = ROOT / "gifs" / "nb3_joint_map.gif"

    SEED = 0
    # ponytail: same budget as notebook 2 — 480 balanced rows, hidden 8, 36 epochs, two learning rates.
    TRAIN_CAP = 480
    HIDDEN = 8
    EPOCHS = 36
    LRS = (0.3, 0.4)
    INIT_SCALE = 0.2
    N_CONTEXT = 8
    CONTEXT_MIN = 5
    CONTEXT_MAX = 80
    DECAY = 0.7
    MIN_DRAW = 0.4
    # ponytail: 40 dots per frame; raise if a frame is hiding a place you need.
    MAX_DRAW = 40
    TRAIN_BOOKS = ("Gen", "Exod")
    TUNE_BOOK = "Josh"
    TEST_BOOK = "Acts"
    MODEL_BOOKS = ("Gen.", "Exod.", "Josh.", "Acts.")
    COLORS = {"god": "#1f4b6e", "prayer": "#b45309", "sin": "#7f1d1d"}
    OFFSET = {"god": (0.0, 0.0), "prayer": (1.15, 0.55), "sin": (-1.15, 0.55)}
    MEASURES = ("god", "prayer", "sin")
    PLACE_FEATURES = [
        "has_place",
        "n_places",
        "egypt",
        "sinai",
        "canaan",
        "jerusalem",
        "mesopotamia",
        "other",
    ]
    NAMED_REGIONS = ("egypt", "sinai", "canaan", "jerusalem", "mesopotamia")
    FEATURE_LABEL = {
        "has_place": "any kept place",
        "egypt": "Egypt",
        "sinai": "the Sinai wilderness",
        "canaan": "Canaan",
        "jerusalem": "Jerusalem",
        "mesopotamia": "Mesopotamia or Babylon",
        "other": "a place outside those boxes",
    }
    FOCUS = (
        ("Egypt", "egypt"),
        ("Wilderness", "sinai"),
        ("Jerusalem", "jerusalem"),
        ("Babylon", "mesopotamia"),
    )
    STRETCHES = (
        ("the first five books", ("Gen", "Exod", "Lev", "Num", "Deut")),
        ("Samuel and Kings", ("1Sam", "2Sam", "1Kgs", "2Kgs")),
        ("the exile books", ("Ezra", "Neh", "Esth", "Jer", "Lam", "Ezek", "Dan")),
        ("the Gospels", ("Matt", "Mark", "Luke", "John")),
        ("Acts", ("Acts",)),
    )
    CONTENT_POS = {"NOUN", "VERB", "ADJ", "PROPN"}
    STOP = {
        "be", "have", "do", "not", "no", "nor", "unto", "into", "upon", "the",
        "and", "of", "to", "a", "in", "that", "for", "with", "from", "thou",
        "thee", "thy", "ye", "you", "your", "my", "me", "we", "our", "us",
        "he", "his", "him", "her", "she", "they", "them", "their", "it",
        "this", "which", "who", "whom", "whose", "what", "shall", "will",
        "may", "let", "as", "all", "but", "or", "if", "when", "then", "there",
        "also", "so", "than", "by", "at", "on", "up", "out", "hath", "doth",
    }
    # Teacher vocabulary. Feature set B keeps the triggers that occur in Genesis and Exodus.
    GOD_PREPS = {"unto", "upon", "to", "on"}
    GOD_TEXT = {"LORD", "Lord", "God", "Father", "Almighty"}
    CRY_VERBS = {"cry", "call"}
    SIN_GOD_VERBS = {"forsake", "provoke", "tempt"}
    NEG_VERBS = {"keep", "hearken"}
    TRIGGER_LEMMAS = (
        "pray", "prayer", "supplication", "supplicate", "intercede",
        "sin", "iniquity", "transgression", "wickedness",
        "rebel", "rebellion", "disobey",
        "forsake", "provoke", "tempt",
    )
    DERIVED_FEATURES = ("cry_call_unto", "negated_obedience", "directed_at_god")
    ARCHAIC = {
        "hath": "have", "hast": "have", "hadst": "have",
        "doth": "do", "dost": "do", "doeth": "do", "doest": "do",
        "saith": "say", "sayest": "say", "saidst": "say",
        "spake": "speak", "spakest": "speak",
        "forsook": "forsake", "forsookest": "forsake",
        "brake": "break", "brakest": "break",
        "bare": "bear", "begat": "beget", "wrought": "work",
        "slew": "slay", "smote": "smite", "smotest": "smite",
        "sware": "swear", "drave": "drive", "clave": "cleave",
        "shew": "show", "shewed": "show", "shewest": "show", "sheweth": "show",
        "builded": "build", "holpen": "help", "holden": "hold",
        "wist": "know", "durst": "dare", "gat": "get",
        "prayeth": "pray", "prayedst": "pray", "prayest": "pray",
        "sinneth": "sin", "sinnedst": "sin", "sinned": "sin",
        "crieth": "cry", "criedst": "cry",
    }
    EST_BLOCK = {
        "priest", "rest", "west", "nest", "lest", "best", "harvest", "forest",
        "tempest", "earnest", "honest", "request", "conquest", "chest", "guest",
        "interest", "manifest", "greatest", "eldest", "teeth",
    }
    STEM_MAP = {
        "cri": "cry", "li": "lie", "di": "die", "ti": "tie",
        "fli": "fly", "dri": "dry", "tri": "try", "com": "come",
        "mak": "make", "tak": "take", "giv": "give", "liv": "live",
        "lov": "love", "hav": "have", "mov": "move", "sav": "save",
    }
    EGYPT_WORDS = {
        "egypt", "nile", "goshen", "rameses", "raamses", "zoan", "pathros",
        "tahpanhes", "pihahiroth", "memphis",
    }
    SINAI_WORDS = {"sinai", "horeb", "paran", "zin", "kadesh", "kadeshbarnea", "rephidim", "elim"}
    CANAAN_WORDS = {
        "canaan", "jericho", "hebron", "bethlehem", "shechem", "bethel", "samaria",
        "galilee", "nazareth", "judea", "judah", "beersheba", "gilgal", "shiloh", "jordan",
    }
    JERUSALEM_WORDS = {"jerusalem", "zion"}
    MESO_WORDS = {
        "babylon", "babel", "mesopotamia", "nineveh", "nineve", "assyria", "assyrian",
        "chaldea", "chaldean", "shinar", "ur", "haran", "euphrates", "calneh", "erech",
        "accad", "shushan", "susa", "elam",
    }


@app.function
def rel(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return path.name


@app.function
def archive(path):
    if not path.exists():
        return
    dest = ROOT / "old"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest / f"{path.name}.{time.strftime('%H%M%S')}")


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
def put_coord(store, key, lat, lon, priority):
    old = store.get(key)
    if old is None or priority < old[2]:
        store[key] = (float(lat), float(lon), priority)


@app.function
def split_field(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    text = str(raw).strip()
    if not text or text.lower() == "nan":
        return []
    return [part.strip() for part in next(csv.reader([text])) if part.strip()]


@app.function
def cap_names(items, limit=6):
    seen = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    if not seen:
        return "none listed"
    if len(seen) <= limit:
        return ", ".join(seen)
    return ", ".join(seen[:limit]) + f", and {len(seen) - limit} more"


@app.function
def in_box(lat, lon, lat0, lat1, lon0, lon1):
    if lat is None or lon is None:
        return False
    return lat0 <= lat <= lat1 and lon0 <= lon <= lon1


@app.function
def word_hit(spaced, words):
    key = spaced.replace(" ", "")
    return key in words or bool(set(spaced.split()) & words)


@app.function
def regions_for(spaced, lat, lon):
    found = set()
    if word_hit(spaced, JERUSALEM_WORDS) or in_box(lat, lon, 31.72, 31.84, 35.14, 35.30):
        found.add("jerusalem")
    if word_hit(spaced, EGYPT_WORDS) or in_box(lat, lon, 24.0, 31.6, 29.5, 33.3):
        found.add("egypt")
    if word_hit(spaced, SINAI_WORDS) or in_box(lat, lon, 27.6, 31.0, 32.7, 35.0):
        found.add("sinai")
    if word_hit(spaced, CANAAN_WORDS) or in_box(lat, lon, 31.15, 33.45, 34.25, 35.95):
        found.add("canaan")
    if word_hit(spaced, MESO_WORDS) or in_box(lat, lon, 29.5, 37.8, 38.8, 48.8):
        found.add("mesopotamia")
    if "jerusalem" in found:
        found.discard("canaan")
    if "egypt" in found and "sinai" in found:
        if word_hit(spaced, EGYPT_WORDS) and not word_hit(spaced, SINAI_WORDS):
            found.discard("sinai")
        elif word_hit(spaced, SINAI_WORDS) and not word_hit(spaced, EGYPT_WORDS):
            found.discard("egypt")
        elif lon is not None and lon >= 32.9:
            found.discard("egypt")
        else:
            found.discard("sinai")
    return found


@app.function
def first_lonlat(place):
    for ident in place.get("identifications") or []:
        for res in ident.get("resolutions") or []:
            raw = res.get("lonlat") or ""
            if "," not in raw:
                continue
            lon_s, lat_s = raw.split(",", 1)
            try:
                return float(lat_s), float(lon_s)
            except ValueError:
                continue
    return None


@app.function
def load_openbible():
    names, coords = set(), {}
    path = DATA_DIR / "openbible" / "ancient.jsonl"
    with path.open() as handle:
        for line in handle:
            place = json.loads(line)
            raw_names = [place.get("friendly_id") or ""]
            raw_names.extend((place.get("translation_name_counts") or {}).keys())
            keys = []
            for name in raw_names:
                key = name_key(name)
                if len(key) >= 2:
                    keys.append(key)
                    names.add(key)
            primary = name_key(place.get("friendly_id") or "")
            latlon = first_lonlat(place)
            if not latlon:
                continue
            for key in keys:
                put_coord(coords, key, latlon[0], latlon[1], 0 if key == primary else 1)
    return names, coords


@app.function
def load_theographic():
    places = pd.read_csv(DATA_DIR / "theographic" / "Places.csv", encoding="utf-8-sig")
    people = pd.read_csv(
        DATA_DIR / "theographic" / "People.csv",
        encoding="utf-8-sig",
        usecols=["personLookup", "displayTitle", "name"],
    )
    events = pd.read_csv(
        DATA_DIR / "theographic" / "Events.csv",
        encoding="utf-8-sig",
        usecols=["title", "locations"],
    )
    person_names = {}
    for rec in people.itertuples(index=False):
        label = rec.displayTitle if isinstance(rec.displayTitle, str) and rec.displayTitle.strip() else rec.name
        person_names[str(rec.personLookup)] = str(label)
    events_at = {}
    for title, locs in zip(events["title"], events["locations"]):
        if not isinstance(title, str) or not title.strip():
            continue
        for loc in split_field(locs):
            events_at.setdefault(loc, []).append(title.strip())
    names, coords, links = set(), {}, {}
    for rec in places.itertuples(index=False):
        raw_names = [getattr(rec, "kjvName", "") or ""]
        aliases = getattr(rec, "aliases", "")
        if isinstance(aliases, str) and aliases.strip():
            raw_names.extend(part.strip() for part in aliases.split(","))
        keys = []
        for name in raw_names:
            key = name_key(name)
            if len(key) >= 2:
                keys.append(key)
                names.add(key)
        primary = name_key(getattr(rec, "kjvName", "") or "")
        lat = pd.to_numeric(getattr(rec, "latitude"), errors="coerce")
        lon = pd.to_numeric(getattr(rec, "longitude"), errors="coerce")
        if pd.notna(lat) and pd.notna(lon):
            for key in keys:
                put_coord(coords, key, lat, lon, 0 if key == primary else 1)
        birthplace = [person_names.get(tok, tok.replace("_", " ")) for tok in split_field(getattr(rec, "peopleBorn", ""))]
        died = [person_names.get(tok, tok.replace("_", " ")) for tok in split_field(getattr(rec, "peopleDied", ""))]
        been = [person_names.get(tok, tok.replace("_", " ")) for tok in split_field(getattr(rec, "hasBeenHere", ""))]
        here = split_field(getattr(rec, "eventsHere", ""))
        here.extend(events_at.get(str(getattr(rec, "placeLookup", "")), []))
        payload = {
            "title": str(getattr(rec, "kjvName", "") or ""),
            "birthplace": cap_names(birthplace),
            "died": cap_names(died),
            "been": cap_names(been),
            "events": cap_names(here),
            "primary": primary,
        }
        for key in keys:
            old = links.get(key)
            if old is None or (key == primary and old.get("primary") != key):
                links[key] = payload
    return names, coords, links


@app.function
def load_measures():
    if not MEASURES_PATH.exists():
        raise RuntimeError(f"missing {rel(MEASURES_PATH)}; notebook 2 writes it")
    frame = pd.read_parquet(MEASURES_PATH)
    need = {"osisRef", "book", "god_refs", "prayer_label", "sin_label"}
    missing = need - set(frame.columns)
    if missing:
        raise RuntimeError(f"measures cache missing {sorted(missing)}")
    frame = frame.copy()
    frame["y"] = ((frame["prayer_label"] == 1) | (frame["sin_label"] == 1)).astype(np.int8)
    print(
        f"measures {len(frame)} prayer {int(frame.prayer_label.sum())} "
        f"sin {int(frame.sin_label.sum())} either {int(frame.y.sum())}",
        flush=True,
    )
    return frame


@app.function
def load_books():
    books = pd.read_csv(DATA_DIR / "theographic" / "Books.csv", encoding="utf-8-sig")
    books = books.sort_values("bookOrder").reset_index(drop=True)
    if books["bookName"].duplicated().any() or books["osisName"].duplicated().any():
        raise RuntimeError("book names are not unique")
    return books


@app.function
def load_spans():
    if not SPAN_CACHE.exists():
        raise RuntimeError(f"missing {rel(SPAN_CACHE)}; notebook 1 writes it. This notebook does not rerun GLiNER.")
    spans = pd.read_parquet(SPAN_CACHE)
    missing = {"osisRef", "book", "span", "score"} - set(spans.columns)
    if missing:
        raise RuntimeError(f"span cache missing {sorted(missing)}")
    print(f"spans {len(spans)} from {rel(SPAN_CACHE)}", flush=True)
    return spans


@app.function
def merge_coords(ob_coords, th_coords):
    merged = {}
    for key, (lat, lon, _pri) in th_coords.items():
        merged[key] = (float(lat), float(lon), "theographic")
    for key, (lat, lon, _pri) in ob_coords.items():
        merged[key] = (float(lat), float(lon), "openbible")
    return merged


@app.function
def build_places(spans, names, coords, links):
    rows = []
    surfaces = {}
    for rec in spans.itertuples(index=False):
        key = name_key(rec.span)
        if len(key) < 2 or key not in names:
            continue
        lat = lon = None
        source = ""
        if key in coords:
            lat, lon, source = coords[key]
        rows.append(
            {
                "osisRef": rec.osisRef,
                "book": rec.book,
                "key": key,
                "span": rec.span,
                "lat": lat,
                "lon": lon,
                "source": source,
            }
        )
        surfaces.setdefault(key, []).append(str(rec.span))
    hits = pd.DataFrame(rows)
    if hits.empty:
        raise RuntimeError("no GLiNER spans matched a gazetteer")
    hits = hits.drop_duplicates(["osisRef", "key"]).reset_index(drop=True)
    info = {}
    for key, group in hits.groupby("key"):
        link = links.get(key, {})
        title = link.get("title") or ""
        if not title:
            title = group["span"].value_counts().index[0]
        lat = group["lat"].dropna()
        lon = group["lon"].dropna()
        lat_v = float(lat.iloc[0]) if len(lat) else None
        lon_v = float(lon.iloc[0]) if len(lon) else None
        spaced = norm_name(title)
        info[key] = {
            "name": title,
            "lat": lat_v,
            "lon": lon_v,
            "source": group["source"].iloc[0],
            "birthplace": link.get("birthplace", "none listed"),
            "died": link.get("died", "none listed"),
            "been": link.get("been", "none listed"),
            "events": link.get("events", "none listed"),
            "regions": regions_for(spaced, lat_v, lon_v),
        }
    hits["regions"] = hits["key"].map(lambda key: info[key]["regions"])
    print(
        f"gazetteer spans {len(hits)} places {hits['key'].nunique()} "
        f"with coordinates {int(hits['lat'].notna().sum())}",
        flush=True,
    )
    return hits, info


@app.function
def verse_features(hits):
    named = set(NAMED_REGIONS)
    buckets = {}
    for osis, key, regions in zip(hits["osisRef"], hits["key"], hits["regions"]):
        slot = buckets.get(osis)
        if slot is None:
            slot = {"n": set(), "regs": set(), "bare": False}
            buckets[osis] = slot
        slot["n"].add(key)
        if regions & named:
            slot["regs"].update(regions & named)
        if not (regions & named):
            slot["bare"] = True
    out = {}
    for osis, slot in buckets.items():
        regs = slot["regs"]
        out[osis] = np.array(
            [
                1.0,
                min(len(slot["n"]), 4) / 4.0,
                1.0 if "egypt" in regs else 0.0,
                1.0 if "sinai" in regs else 0.0,
                1.0 if "canaan" in regs else 0.0,
                1.0 if "jerusalem" in regs else 0.0,
                1.0 if "mesopotamia" in regs else 0.0,
                1.0 if slot["bare"] else 0.0,
            ],
            dtype=np.float64,
        )
    return out


@app.function
def book_counts(hits, measures):
    cols = ["osisRef", "book", "god_refs", "prayer_label", "sin_label"]
    merged = hits[["osisRef", "key"]].merge(measures[cols], on="osisRef", how="inner")
    counts = {}
    grouped = merged.groupby(["book", "key"], sort=False)[["god_refs", "prayer_label", "sin_label"]].sum()
    for (book_name, key), rec in grouped.iterrows():
        counts.setdefault(book_name, {})[key] = (
            float(rec.god_refs),
            float(rec.prayer_label),
            float(rec.sin_label),
        )
    return counts


@app.function
def smooth_story(sequence, counts):
    state = {}
    frames = []
    for book in sequence:
        added = counts.get(book, {})
        for key in set(state) | set(added):
            prev = state.get(key, (0.0, 0.0, 0.0))
            inc = added.get(key, (0.0, 0.0, 0.0))
            state[key] = tuple(DECAY * old + new for old, new in zip(prev, inc))
        frames.append(dict(state))
    return frames


@app.function
def measure_maxes(frames, info):
    peaks = [0.0, 0.0, 0.0]
    for snap in frames:
        for key, vals in snap.items():
            if info.get(key, {}).get("lat") is None:
                continue
            for i, val in enumerate(vals):
                if val > peaks[i]:
                    peaks[i] = val
    return [peak if peak > 0 else 1.0 for peak in peaks]


@app.function
def geo_limits(info):
    lats, lons = [], []
    for meta in info.values():
        if meta["lat"] is None:
            continue
        lats.append(meta["lat"])
        lons.append(meta["lon"])
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    keep = (lats > 12) & (lats < 48) & (lons > -15) & (lons < 65)
    lats, lons = lats[keep], lons[keep]
    if len(lats) == 0:
        return (-10.0, 52.0), (18.0, 44.0)
    lon0, lon1 = float(lons.min()) - 2.0, float(lons.max()) + 2.0
    lat0, lat1 = float(lats.min()) - 1.5, float(lats.max()) + 1.5
    if lon1 - lon0 < 12:
        mid = (lon0 + lon1) / 2
        lon0, lon1 = mid - 6, mid + 6
    if lat1 - lat0 < 8:
        mid = (lat0 + lat1) / 2
        lat0, lat1 = mid - 4, mid + 4
    return (lon0, lon1), (lat0, lat1)


@app.function
def frame_rows(snap, added, info):
    rows = []
    for key, (god, prayer, sin) in snap.items():
        if max(god, prayer, sin) < MIN_DRAW:
            continue
        meta = info.get(key)
        if meta is None or meta["lat"] is None:
            continue
        raw = added.get(key, (0.0, 0.0, 0.0))
        hover = (
            f"<b>{meta['name']}</b><br>"
            f"God {god:.1f} smoothed, {raw[0]:.0f} this book<br>"
            f"Prayer {prayer:.1f} smoothed, {raw[1]:.0f} this book<br>"
            f"Sin {sin:.1f} smoothed, {raw[2]:.0f} this book<br>"
            f"Birthplace: {meta['birthplace']}<br>"
            f"Died here: {meta['died']}<br>"
            f"People here: {meta['been']}<br>"
            f"Events: {meta['events']}"
        )
        rows.append(
            {
                "key": key,
                "name": meta["name"],
                "lon": meta["lon"],
                "lat": meta["lat"],
                "god": god,
                "prayer": prayer,
                "sin": sin,
                "hover": hover,
                "strength": max(god, prayer, sin),
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) > MAX_DRAW:
        frame = frame.nlargest(MAX_DRAW, "strength")
    return frame


@app.function
def scatter_trace(frame, measure, maxes, lon_lim, lat_lim):
    label = {"god": "God", "prayer": "Prayer", "sin": "Sin"}[measure]
    color = COLORS[measure]
    dx, dy = OFFSET[measure]
    if frame.empty:
        keep = frame
    else:
        keep = frame[frame[measure] >= MIN_DRAW]
    if keep.empty:
        return go.Scattergeo(
            lon=[(lon_lim[0] + lon_lim[1]) / 2],
            lat=[(lat_lim[0] + lat_lim[1]) / 2],
            text=[""],
            hoverinfo="skip",
            marker=dict(size=1, color="rgba(0,0,0,0)"),
            name=label,
        )
    sizes = (8 + 32 * keep[measure].to_numpy() / maxes[MEASURES.index(measure)]).tolist()
    return go.Scattergeo(
        lon=(keep["lon"] + dx).tolist(),
        lat=(keep["lat"] + dy).tolist(),
        text=keep["hover"].tolist(),
        hoverinfo="text",
        mode="markers",
        marker=dict(size=sizes, color=color, opacity=0.82),
        name=label,
    )


@app.function
def map_figure(sequence, titles, frames, counts, info, maxes, lon_lim, lat_lim):
    drawn = []
    plotly_frames = []
    for book, snap in zip(sequence, frames):
        table = frame_rows(snap, counts.get(book, {}), info)
        drawn.append(table)
        title = titles[book]
        traces = [scatter_trace(table, measure, maxes, lon_lim, lat_lim) for measure in MEASURES]
        plotly_frames.append(go.Frame(data=traces, name=title))
    first = plotly_frames[0].data
    fig = go.Figure(
        data=first,
        frames=plotly_frames,
        layout=go.Layout(
            title="God, prayer, and sin by place",
            height=560,
            margin=dict(l=0, r=0, t=48, b=0),
            legend=dict(orientation="h", y=1.02, x=0),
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
                    x=0.02,
                    y=0.05,
                    buttons=[
                        dict(
                            label="Play",
                            method="animate",
                            args=[None, {"frame": {"duration": 450, "redraw": True}, "fromcurrent": True}],
                        ),
                        dict(
                            label="Pause",
                            method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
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
                            label=titles[book],
                            args=[[titles[book]], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}],
                        )
                        for book in sequence
                    ],
                )
            ],
        ),
    )
    return fig, drawn


@app.function
def render_gif_frame(title, frame, maxes, lon_lim, lat_lim, step, total):
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=80)
    fig.patch.set_facecolor("#f7f4ee")
    ax.set_facecolor("#e7f0f6")
    ax.set_xlim(*lon_lim)
    ax.set_ylim(*lat_lim)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{title}  ({step}/{total})")
    ax.grid(True, color="#c5d5e0", linewidth=0.4)
    labels = {"god": "God", "prayer": "Prayer", "sin": "Sin"}
    if frame.empty:
        ax.text(0.5, 0.5, "No places above the fade line", transform=ax.transAxes, ha="center")
    else:
        for i, measure in enumerate(MEASURES):
            keep = frame[frame[measure] >= MIN_DRAW]
            if keep.empty:
                continue
            dx, dy = OFFSET[measure]
            sizes = 16 + 200 * keep[measure].to_numpy() / maxes[i]
            ax.scatter(
                keep["lon"] + dx,
                keep["lat"] + dy,
                s=sizes,
                c=COLORS[measure],
                alpha=0.8,
                linewidths=0,
                label=labels[measure],
            )
        ax.legend(frameon=False, loc="upper right")
        for rec in frame.nlargest(min(5, len(frame)), "strength").itertuples(index=False):
            ax.annotate(rec.name, (rec.lon, rec.lat), textcoords="offset points", xytext=(3, 3), fontsize=7)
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
    archive(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def dump(frames):
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=420,
            loop=0,
            optimize=True,
        )

    dump(images)
    with Image.open(path) as saved:
        n_frames = getattr(saved, "n_frames", 1)
    if n_frames < 2:
        raise RuntimeError(f"{path.name} has {n_frames} frames")
    if path.stat().st_size > 14_000_000:
        small = [im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.Resampling.LANCZOS) for im in images]
        dump(small)
    return path.stat().st_size


@app.function
def region_mass(frames, sequence, info):
    rows = []
    for book, snap in zip(sequence, frames):
        mass = {name: {"god": 0.0, "prayer": 0.0, "sin": 0.0} for _label, name in FOCUS}
        for key, (god, prayer, sin) in snap.items():
            regs = info.get(key, {}).get("regions", ())
            for _label, name in FOCUS:
                if name in regs:
                    mass[name]["god"] += god
                    mass[name]["prayer"] += prayer
                    mass[name]["sin"] += sin
        row = {"book": book}
        for _label, name in FOCUS:
            row[name] = mass[name]["god"] + mass[name]["prayer"] + mass[name]["sin"]
            row[f"{name}_god"] = mass[name]["god"]
            row[f"{name}_prayer"] = mass[name]["prayer"]
            row[f"{name}_sin"] = mass[name]["sin"]
        rows.append(row)
    return pd.DataFrame(rows)


@app.function
def stretch_share(mass, region, books):
    total = float(mass[region].sum())
    if total <= 0:
        return 0.0
    part = mass[mass["book"].isin(books)][region].sum()
    return float(part / total)


@app.function
def pattern_report(mass, titles):
    rows = []
    sentences = []
    for label, region in FOCUS:
        peak_i = int(mass[region].idxmax()) if float(mass[region].max()) > 0 else 0
        peak_book = mass.loc[peak_i, "book"]
        shares = [(stretch_share(mass, region, books), stretch) for stretch, books in STRETCHES]
        best_share, best_stretch = max(shares, key=lambda item: item[0])
        god_book = mass.loc[int(mass[f"{region}_god"].idxmax()), "book"]
        prayer_book = mass.loc[int(mass[f"{region}_prayer"].idxmax()), "book"]
        sin_book = mass.loc[int(mass[f"{region}_sin"].idxmax()), "book"]
        home = best_stretch if best_share >= 0.25 else "no single stretch"
        rows.append(
            {
                "region": label,
                "peak_book": titles.get(peak_book, peak_book),
                "share_in_main_stretch": round(best_share, 3),
                "main_stretch": home,
                "god_peak": titles.get(god_book, god_book),
                "prayer_peak": titles.get(prayer_book, prayer_book),
                "sin_peak": titles.get(sin_book, sin_book),
            }
        )
        if float(mass[region].max()) <= 0:
            sentences.append(f"{label} does not gather smoothed weight on a mapped place.")
            continue
        where = (
            f"{best_share:.0%} of its smoothed weight sits in {best_stretch}."
            if best_share >= 0.25
            else "Its weight is spread across the story rather than one stretch."
        )
        sentences.append(
            f"{label} is largest in {titles.get(peak_book, peak_book)}. {where} "
            f"Its God bubble peaks in {titles.get(god_book, god_book)}, "
            f"prayer in {titles.get(prayer_book, prayer_book)}, "
            f"and sin in {titles.get(sin_book, sin_book)}."
        )
    return pd.DataFrame(rows), " ".join(sentences)


@app.function
def stem_lemma(stem):
    if stem in STEM_MAP:
        return STEM_MAP[stem]
    if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
        stem = stem[:-1]
        if stem in STEM_MAP:
            return STEM_MAP[stem]
    if stem.endswith(("ak", "iv", "ov", "av", "om")):
        return stem + "e"
    return stem


@app.function
def archaic_lemma(text, lemma):
    raw = str(text).lower()
    word = "".join(ch for ch in raw if ch.isalpha())
    lem = str(lemma).lower()
    if word in ARCHAIC:
        return ARCHAIC[word]
    if lem in ARCHAIC:
        return ARCHAIC[lem]
    if word != raw or len(word) < 3:
        return lem
    if lem != word or word in EST_BLOCK:
        return lem
    stem = None
    if word.endswith("edst") and len(word) > 5:
        stem = word[:-4]
    elif word.endswith("eth") and len(word) > 4:
        stem = word[:-3]
    elif word.endswith("est") and len(word) > 4:
        stem = word[:-3]
    if stem is None or len(stem) < 3:
        return lem
    return stem_lemma(stem)


@app.function
def load_model_tokens():
    if not TOKEN_CACHE.exists():
        if os.environ.get("RECOMPUTE_SPACY", "") != "1":
            raise RuntimeError(f"missing {rel(TOKEN_CACHE)}. Set RECOMPUTE_SPACY=1 to rebuild it.")
        subprocess.check_call([sys.executable, "-u", str(ROOT / "scripts" / "parse_spacy.py")], cwd=str(ROOT))
    try:
        dataset = ds.dataset(str(TOKEN_CACHE))
        expr = None
        for prefix in MODEL_BOOKS:
            piece = pc.starts_with(ds.field("osisRef"), prefix)
            expr = piece if expr is None else (expr | piece)
        cols = ["osisRef", "token_index", "text", "lemma", "pos", "tag", "dep", "head_index"]
        frame = dataset.to_table(columns=cols, filter=expr).to_pandas()
    except Exception as exc:
        print("arrow filter failed; scanning token cache", flush=True)
        frame = pd.read_parquet(
            TOKEN_CACHE,
            columns=["osisRef", "token_index", "text", "lemma", "pos", "tag", "dep", "head_index"],
        )
        mask = np.zeros(len(frame), dtype=bool)
        osis = frame["osisRef"].astype(str)
        for prefix in MODEL_BOOKS:
            mask |= osis.str.startswith(prefix).to_numpy()
        frame = frame.loc[mask].reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("token cache had no Genesis, Exodus, Joshua, or Acts rows")
    uniq = frame[["text", "lemma"]].drop_duplicates()
    uniq = uniq.copy()
    uniq["lemma_fix"] = [archaic_lemma(text, lemma) for text, lemma in zip(uniq["text"], uniq["lemma"])]
    frame = frame.merge(uniq, on=["text", "lemma"], how="left")
    print(f"model tokens {len(frame)}", flush=True)
    return frame


@app.function
def is_verb(token):
    return token["pos"] in {"VERB", "AUX"} or str(token["tag"]).startswith("VB")


@app.function
def negated_verb_ids(tokens):
    by_i = {t["token_index"]: t for t in tokens}
    negated = set()
    for token in tokens:
        if not is_verb(token):
            continue
        index = token["token_index"]
        nxt = by_i.get(index + 1)
        if nxt is not None and nxt["text"].lower() == "not":
            negated.add(index)
        for child in tokens:
            if child["head_index"] != index:
                continue
            if child["dep"] == "neg" or child["text"].lower() == "not":
                negated.add(index)
        for child in tokens:
            if child["text"].lower() != "not" and child["dep"] != "neg":
                continue
            host = by_i.get(child["head_index"])
            if host is not None and host["head_index"] == index and host["token_index"] > index:
                negated.add(index)
    return negated


@app.function
def names_god_tok(token, tokens):
    if token["text"] in GOD_TEXT or token["text"].lower() == "almighty":
        return True
    if token["text"].lower() != "high":
        return False
    prev = next((t for t in tokens if t["token_index"] == token["token_index"] - 1), None)
    return prev is not None and prev["text"].lower() == "most"


@app.function
def token_children(tokens, head, deps):
    return [t for t in tokens if t["head_index"] == head and t["dep"] in deps]


@app.function
def name_of_god(tokens, name_tok):
    if name_tok["lemma_fix"] != "name":
        return False
    for prep in token_children(tokens, name_tok["token_index"], {"prep"}):
        if prep["lemma_fix"] != "of" and prep["text"].lower() != "of":
            continue
        for obj in token_children(tokens, prep["token_index"], {"pobj", "pcomp"}):
            if names_god_tok(obj, tokens):
                return True
    ahead = [
        t for t in tokens
        if name_tok["token_index"] < t["token_index"] <= name_tok["token_index"] + 4
    ]
    saw_of = False
    for token in ahead:
        if token["text"].lower() == "of":
            saw_of = True
        elif saw_of and names_god_tok(token, tokens):
            return True
    return False


@app.function
def cry_directed(tokens, index):
    for prep in token_children(tokens, index, {"prep"}):
        if prep["lemma_fix"] not in GOD_PREPS and prep["text"].lower() not in GOD_PREPS:
            continue
        for obj in token_children(tokens, prep["token_index"], {"pobj", "pcomp"}):
            if names_god_tok(obj, tokens) or name_of_god(tokens, obj):
                return True
    # ponytail: parser often hangs "unto" on the wrong word; stop at the next verb.
    ahead = [t for t in tokens if index < t["token_index"] <= index + 6]
    for token in ahead:
        if is_verb(token):
            break
        if token["text"].lower() not in GOD_PREPS and token["lemma_fix"] not in GOD_PREPS:
            continue
        rest = [u for u in ahead if u["token_index"] > token["token_index"]]
        for other in rest[:4]:
            if is_verb(other):
                break
            if names_god_tok(other, tokens) or (other["lemma_fix"] == "name" and name_of_god(tokens, other)):
                return True
    return False


@app.function
def verb_toward_god(tokens, index):
    for obj in token_children(tokens, index, {"dobj", "obj", "attr", "oprd"}):
        if names_god_tok(obj, tokens):
            return True
    for prep in token_children(tokens, index, {"prep"}):
        for obj in token_children(tokens, prep["token_index"], {"pobj", "pcomp"}):
            if names_god_tok(obj, tokens):
                return True
    for token in tokens:
        if token["token_index"] <= index:
            continue
        if token["token_index"] > index + 5 or is_verb(token):
            break
        if names_god_tok(token, tokens):
            return True
    return False


@app.function
def verse_flags(tokens):
    flags = set()
    negated = negated_verb_ids(tokens)
    for token in tokens:
        lemma = token["lemma_fix"]
        if isinstance(lemma, str) and lemma:
            flags.add(lemma)
        index = token["token_index"]
        if lemma in CRY_VERBS and cry_directed(tokens, index):
            flags.add("cry_call_unto")
        if lemma in NEG_VERBS and index in negated:
            flags.add("negated_obedience")
        if lemma in SIN_GOD_VERBS and is_verb(token) and verb_toward_god(tokens, index):
            flags.add("directed_at_god")
    return flags


@app.function
def build_flags(tokens):
    flags = {}
    ordered = tokens.sort_values(["osisRef", "token_index"])
    for osis, group in ordered.groupby("osisRef", sort=False):
        batch = []
        for rec in group.itertuples(index=False):
            batch.append(
                {
                    "token_index": int(rec.token_index),
                    "text": rec.text,
                    "lemma": rec.lemma,
                    "lemma_fix": rec.lemma_fix,
                    "pos": rec.pos,
                    "tag": rec.tag,
                    "dep": rec.dep,
                    "head_index": int(rec.head_index),
                }
            )
        flags[osis] = verse_flags(batch)
    print(f"flags {len(flags)}", flush=True)
    return flags


@app.function
def select_features(tokens, measures, flags):
    # Same list as notebook 2: triggers that occur, the three fix-up flags, then context lemmas.
    train = measures[measures["book"].isin(TRAIN_BOOKS)]
    if set(train["book"]) - set(TRAIN_BOOKS):
        raise RuntimeError("lemma selection left the training books")
    present = Counter()
    for osis in train["osisRef"]:
        present.update(flags.get(osis, ()))
    chosen = [word for word in TRIGGER_LEMMAS if present[word] >= 1]
    chosen += [word for word in DERIVED_FEATURES if present[word] >= 1]
    absent = [word for word in (*TRIGGER_LEMMAS, *DERIVED_FEATURES) if present[word] < 1]
    train_ids = set(train["osisRef"])
    rows = tokens[tokens["osisRef"].isin(train_ids) & tokens["pos"].isin(CONTENT_POS)]
    rows = rows[rows["lemma_fix"].str.fullmatch(r"[a-z]{3,}", na=False)]
    rows = rows[~rows["lemma_fix"].isin(STOP | set(chosen))]
    counts = rows.groupby("lemma_fix")["osisRef"].nunique()
    keep = {word for word, n in counts.items() if CONTEXT_MIN <= int(n) <= CONTEXT_MAX}
    verse_map = {}
    kept = rows[rows["lemma_fix"].isin(keep)]
    for lemma, osis in zip(kept["lemma_fix"], kept["osisRef"]):
        verse_map.setdefault(lemma, set()).add(osis)
    prayer_yes = set(train.loc[train["prayer_label"] == 1, "osisRef"])
    prayer_no = set(train.loc[train["prayer_label"] == 0, "osisRef"])
    sin_yes = set(train.loc[train["sin_label"] == 1, "osisRef"])
    sin_no = set(train.loc[train["sin_label"] == 0, "osisRef"])
    n_py, n_pn = max(len(prayer_yes), 1), max(len(prayer_no), 1)
    n_sy, n_sn = max(len(sin_yes), 1), max(len(sin_no), 1)
    scored = []
    for lemma, verses in verse_map.items():
        gap_p = abs(len(verses & prayer_yes) / n_py - len(verses & prayer_no) / n_pn)
        gap_s = abs(len(verses & sin_yes) / n_sy - len(verses & sin_no) / n_sn)
        scored.append((max(gap_p, gap_s), lemma))
    scored.sort(key=lambda item: (-item[0], item[1]))
    # ponytail: drop context words if places + lemmas would pass 30 inputs.
    room = min(N_CONTEXT, max(0, 30 - len(PLACE_FEATURES) - len(chosen)))
    chosen.extend(lemma for _gap, lemma in scored[:room])
    if "pray" not in chosen or "sin" not in chosen:
        raise RuntimeError(f"teacher triggers missing from the lemma list: {chosen}")
    missing_flags = [name for name in DERIVED_FEATURES if name not in chosen]
    if missing_flags:
        raise RuntimeError(f"fix-up flags missing in Genesis and Exodus: {missing_flags}")
    if len(chosen) + len(PLACE_FEATURES) > 30:
        raise RuntimeError(f"{len(chosen) + len(PLACE_FEATURES)} inputs exceed 30")
    return chosen, absent


@app.function
def design_matrix(osis_list, index, lemmas):
    matrix = np.zeros((len(osis_list), len(lemmas)), dtype=np.float64)
    lookup = {lemma: i for i, lemma in enumerate(lemmas)}
    for row, osis in enumerate(osis_list):
        for lemma in index.get(osis, ()):
            col = lookup.get(lemma)
            if col is not None:
                matrix[row, col] = 1.0
    return matrix


@app.function
def stack_place(osis_list, feat):
    out = np.zeros((len(osis_list), len(PLACE_FEATURES)), dtype=np.float64)
    for i, osis in enumerate(osis_list):
        row = feat.get(osis)
        if row is not None:
            out[i] = row
    return out


@app.function
def prf(y_true, y_pred):
    y = np.asarray(y_true).astype(int)
    pred = np.asarray(y_pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y) if len(y) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": score,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@app.function
def above_cut(scores, cut):
    # ponytail: cutoff is often an exact micrograd score; 1e-6 keeps the twin on the same side of it.
    return np.asarray(scores, dtype=np.float64) >= (float(cut) - 1e-6)


@app.function
def best_threshold(y_true, scores):
    y = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(scores) == 0 or int(y.sum()) == 0:
        return 0.5, 0.0
    cuts = np.unique(np.concatenate([np.quantile(scores, np.linspace(0, 1, 41)), scores[y == 1]]))
    best_cut, best_f1 = 0.5, -1.0
    for cut in cuts:
        score = prf(y, above_cut(scores, cut))["f1"]
        if score > best_f1:
            best_cut, best_f1 = float(cut), score
    return best_cut, best_f1


@app.function
def constant_reference(y_true, positive_rate):
    # Expected counts if each verse is flagged independently with probability positive_rate.
    y = np.asarray(y_true).astype(int)
    n = len(y)
    p = float(y.mean()) if n else 0.0
    b = float(positive_rate)
    tp = n * p * b
    fp = n * (1.0 - p) * b
    fn = n * p * (1.0 - b)
    tn = n * (1.0 - p) * (1.0 - b)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / n if n else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": score,
        "accuracy": accuracy,
        "expected_tp": tp,
        "expected_fp": fp,
        "expected_fn": fn,
        "expected_tn": tn,
    }


@app.function
def split_rates(measures, verse_x):
    groups = {
        "train": measures["book"].isin(TRAIN_BOOKS),
        "josh": measures["book"] == TUNE_BOOK,
        "acts": measures["book"] == TEST_BOOK,
    }
    out = {}
    for name, mask in groups.items():
        frame = measures.loc[mask]
        matrix = stack_place(frame["osisRef"], verse_x)
        for i, feat in enumerate(PLACE_FEATURES):
            out.setdefault(feat, {})[name] = float(matrix[:, i].mean()) if len(matrix) else 0.0
    return out


@app.function
def unpack(params, nin, nh):
    idx = 0
    w1 = np.zeros((nh, nin))
    b1 = np.zeros(nh)
    for row in range(nh):
        w1[row] = params[idx : idx + nin]
        idx += nin
        b1[row] = params[idx]
        idx += 1
    w2 = np.zeros((1, nh))
    w2[0] = params[idx : idx + nh]
    idx += nh
    b2 = float(params[idx])
    idx += 1
    if idx != len(params):
        raise RuntimeError(f"init length {len(params)} unpacked as {idx}")
    return w1, b1, w2, b2


@app.function
def predict_scores(params, matrix, nh):
    if len(matrix) == 0:
        return np.zeros(0, dtype=np.float64)
    w1, b1, w2, b2 = unpack(params, matrix.shape[1], nh)
    hidden = np.maximum(0.0, matrix @ w1.T + b1)
    return (hidden @ w2.T + b2).ravel()


@app.function
def feature_push(params, names, nh):
    w1, _b1, w2, _b2 = unpack(params, len(names), nh)
    scores = np.abs(w2.ravel()) @ np.abs(w1)
    order = np.argsort(-scores)
    return [(names[i], float(scores[i])) for i in order[:5]]


@app.function
def take_sample(frame, n, seed):
    # Positives are repeated until they match the unmarked half, same construction as notebook 2.
    rng = np.random.default_rng(seed)
    pos = frame[frame["y"] == 1]
    neg = frame[frame["y"] == 0]
    if pos.empty or neg.empty:
        raise RuntimeError("training sample needs marked and unmarked verses")
    n_each = max(len(pos), n // 2)
    parts = [pos]
    extra = n_each - len(pos)
    if extra > 0:
        parts.append(pos.iloc[rng.choice(len(pos), size=extra, replace=True)])
    neg_at = rng.choice(len(neg), size=n_each, replace=len(neg) < n_each)
    parts.append(neg.iloc[neg_at])
    return pd.concat(parts, ignore_index=True)


@app.function
def train_micrograd(matrix, labels, tune_x, tune_y, nh, lr, epochs, seed):
    random.seed(seed)
    model = MLP(matrix.shape[1], [nh, 1])
    for param in model.parameters():
        param.data *= INIT_SCALE
    init = [p.data for p in model.parameters()]
    hist, snaps = [], []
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
        threshold, tune_f1 = best_threshold(tune_y, tune_scores)
        hist.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.data),
                "tune_loss": float(np.mean((tune_scores - tune_y) ** 2)),
                "tune_f1": float(tune_f1),
                "threshold": float(threshold),
            }
        )
        snaps.append(snap)
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            flagged = float(above_cut(tune_scores, threshold).mean()) if len(tune_scores) else 0.0
            print(
                f"lr={lr} epoch {epoch} train {loss.data:.4f} "
                f"tune {hist[-1]['tune_loss']:.4f} joshua_f1 {tune_f1:.3f} flagged {flagged:.2f}",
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
        for row in range(nh):
            net[0].weight[row] = torch.tensor(init[idx : idx + nin], dtype=torch.float64)
            idx += nin
            net[0].bias[row] = float(init[idx])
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
    y = torch.tensor(np.ascontiguousarray(labels), dtype=torch.float64)
    xt = torch.tensor(np.ascontiguousarray(tune_x), dtype=torch.float64)
    yt = torch.tensor(np.ascontiguousarray(tune_y), dtype=torch.float64)
    hist, states = [], []
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        pred = net(x).squeeze(-1)
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            tune_loss = ((net(xt).squeeze(-1) - yt) ** 2).mean()
        hist.append({"epoch": epoch, "train_loss": float(loss.detach()), "tune_loss": float(tune_loss)})
        states.append({k: v.detach().clone() for k, v in net.state_dict().items()})
    return net, hist, states


@app.function
def fit_set(name, title, train_x, train_y, tune_x, tune_y, test_x, test_y, feature_names):
    # Acts is not read here. Joshua picks the learning rate and the epoch.
    best = None
    for lr in LRS:
        init, hist, snaps = train_micrograd(
            train_x, train_y, tune_x, tune_y, HIDDEN, lr, EPOCHS, SEED
        )
        for row, snap in zip(hist, snaps):
            if not np.isfinite(row["train_loss"]) or not np.isfinite(row["tune_loss"]) or row["train_loss"] > 2:
                continue
            rank = (row["tune_f1"], -row["tune_loss"])
            if best is None or rank > best["rank"]:
                best = {
                    "rank": rank,
                    "lr": lr,
                    "epoch": row["epoch"],
                    "threshold": row["threshold"],
                    "tune_f1": row["tune_f1"],
                    "init": init,
                    "hist": hist,
                    "snap": list(snap),
                }
    if best is None:
        raise RuntimeError(f"{name} diverged for every learning rate")
    _net, torch_hist, states = train_torch(
        best["init"], train_x, train_y, tune_x, tune_y, HIDDEN, best["lr"], EPOCHS
    )
    rows = []
    max_diff = 0.0
    for mg, pt in zip(best["hist"], torch_hist):
        gap = abs(mg["train_loss"] - pt["train_loss"])
        gap_t = abs(mg["tune_loss"] - pt["tune_loss"])
        max_diff = max(max_diff, gap, gap_t)
        rows.append(
            {
                "features": name,
                "epoch": mg["epoch"],
                "micrograd_train": mg["train_loss"],
                "pytorch_train": pt["train_loss"],
                "micrograd_tune": mg["tune_loss"],
                "pytorch_tune": pt["tune_loss"],
                "abs_diff": max(gap, gap_t),
            }
        )
    if max_diff > 1e-4:
        raise RuntimeError(f"{name} micrograd and torch losses diverged by {max_diff}")
    mg_test = predict_scores(best["snap"], test_x, HIDDEN)
    _net.load_state_dict(states[best["epoch"] - 1])
    with torch.no_grad():
        pt_test = _net(torch.tensor(np.ascontiguousarray(test_x), dtype=torch.float64)).squeeze(-1).numpy()
    cut = best["threshold"]
    mg_hat = above_cut(mg_test, cut)
    pt_hat = above_cut(pt_test, cut)
    if len(mg_test):
        print(f"{name} test score max abs diff {float(np.max(np.abs(mg_test - pt_test))):.3e}", flush=True)
    if not np.array_equal(mg_hat, pt_hat):
        n_diff = int(np.sum(mg_hat != pt_hat))
        raise RuntimeError(f"{name}: micrograd and PyTorch Acts decisions differ on {n_diff} verses")
    p_hat = float(np.mean(train_y))
    floor = p_hat * (1.0 - p_hat)
    used = best["hist"][best["epoch"] - 1]
    end = best["hist"][-1]["train_loss"]
    start = best["hist"][-6]["train_loss"] if len(best["hist"]) >= 6 else best["hist"][0]["train_loss"]
    return {
        "name": name,
        "title": title,
        "lr": best["lr"],
        "epoch": best["epoch"],
        "threshold": cut,
        "tune_f1": best["tune_f1"],
        "max_diff": max_diff,
        "loss_table": pd.DataFrame(rows),
        "micrograd": prf(test_y, mg_hat),
        "pytorch": prf(test_y, pt_hat),
        "importance": feature_push(best["snap"], feature_names, HIDDEN),
        "features": list(feature_names),
        "train_loss": used["train_loss"],
        "class_floor": floor,
        "creep": (end - start) / max(abs(start), 1e-6),
    }


@app.function
def trigger_baseline(osis_list, flags, y_true):
    keys = set(TRIGGER_LEMMAS)
    pred = [1 if keys.intersection(flags.get(osis, ())) else 0 for osis in osis_list]
    return prf(y_true, pred)


@app.function
def fit_all(measures, verse_x, lemmas, flags):
    train = measures[measures["book"].isin(TRAIN_BOOKS)].reset_index(drop=True)
    tune = measures[measures["book"] == TUNE_BOOK].reset_index(drop=True)
    test = measures[measures["book"] == TEST_BOOK].reset_index(drop=True)
    if train.empty or tune.empty or test.empty:
        raise RuntimeError("train, Joshua, or Acts verses are missing")
    sample = take_sample(train, TRAIN_CAP, SEED)
    if not set(sample["book"]) <= set(TRAIN_BOOKS):
        raise RuntimeError("training sample left Genesis and Exodus")
    y_s = sample["y"].to_numpy(dtype=np.float64)
    y_v = tune["y"].to_numpy(dtype=np.float64)
    y_t = test["y"].to_numpy(dtype=np.float64)
    blocks = {
        "places": (
            stack_place(sample["osisRef"], verse_x),
            stack_place(tune["osisRef"], verse_x),
            stack_place(test["osisRef"], verse_x),
            PLACE_FEATURES,
        ),
        "lemmas": (
            design_matrix(sample["osisRef"], flags, lemmas),
            design_matrix(tune["osisRef"], flags, lemmas),
            design_matrix(test["osisRef"], flags, lemmas),
            lemmas,
        ),
    }
    both_x = tuple(np.hstack([blocks["places"][i], blocks["lemmas"][i]]) for i in range(3))
    blocks["both"] = (*both_x, list(PLACE_FEATURES) + list(lemmas))
    if blocks["both"][0].shape[1] > 30:
        raise RuntimeError(f"combined features {blocks['both'][0].shape[1]} exceed 30")
    titles = {"places": "Places only", "lemmas": "Lemmas only", "both": "Places and lemmas"}
    train_rate = float(train["y"].mean())
    results = []
    for name in ("places", "lemmas", "both"):
        train_x, tune_x, test_x, names = blocks[name]
        print(f"training {name} cols={train_x.shape[1]} rows={len(train_x)}", flush=True)
        results.append(fit_set(name, titles[name], train_x, y_s, tune_x, y_v, test_x, y_t, names))
    return {
        "results": results,
        "baseline": trigger_baseline(test["osisRef"], flags, y_t),
        "majority": prf(y_t, np.zeros(len(y_t), dtype=int)),
        "base_rate": constant_reference(y_t, train_rate),
        "shift": split_rates(measures, verse_x),
        "train_rate": train_rate,
        "sample_rate": float(y_s.mean()),
        "train_available": int(len(train)),
        "train_used": int(len(sample)),
        "train_positive": int(sample["y"].sum()),
        "train_positive_unique": int(train["y"].sum()),
        "tune_n": int(len(tune)),
        "tune_positive": int(tune["y"].sum()),
        "test_n": int(len(test)),
        "test_positive": int(test["y"].sum()),
    }


@app.function
def metrics_table(fitted):
    rows = [
        {"features": "majority class", "model": "reference", **fitted["majority"]},
        {"features": "train base rate", "model": "expected counts", **fitted["base_rate"]},
        {"features": "trigger lemmas", "model": "baseline", **fitted["baseline"]},
    ]
    for result in fitted["results"]:
        for model in ("micrograd", "pytorch"):
            rows.append({"features": result["name"], "model": model, **result[model]})
    frame = pd.DataFrame(rows)
    for col in ("precision", "recall", "f1", "accuracy"):
        frame[col] = frame[col].map(lambda v: round(float(v), 4))
    return frame[["features", "model", "precision", "recall", "f1", "accuracy"]]


@app.function
def loss_figure(results):
    fig = make_subplots(rows=1, cols=3, subplot_titles=[row["title"] for row in results])
    styles = (
        ("micrograd_train", "micrograd train", "#1f4b6e", "solid"),
        ("pytorch_train", "pytorch train", "#7f1d1d", "dot"),
        ("micrograd_tune", "micrograd Joshua", "#b45309", "solid"),
        ("pytorch_tune", "pytorch Joshua", "#0f766e", "dot"),
    )
    for col, result in enumerate(results, start=1):
        table = result["loss_table"]
        for key, label, color, dash in styles:
            fig.add_trace(
                go.Scatter(
                    x=table["epoch"],
                    y=table[key],
                    name=label,
                    mode="lines+markers",
                    line=dict(color=color, dash=dash),
                    legendgroup=label,
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )
    fig.update_layout(
        title="Train loss and Joshua loss",
        height=420,
        margin=dict(t=60),
    )
    fig.update_xaxes(title_text="epoch")
    fig.update_yaxes(title_text="mean squared error")
    return fig


@app.function
def shift_sentence(shift):
    moved, josh_moved = [], []
    for name, label in FEATURE_LABEL.items():
        train_rate = shift[name]["train"]
        acts_rate = shift[name]["acts"]
        josh_rate = shift[name]["josh"]
        if abs(train_rate - acts_rate) >= 0.03:
            moved.append(f"{label} is on {train_rate:.0%} of training verses and {acts_rate:.0%} of Acts")
        if abs(josh_rate - train_rate) >= 0.10:
            josh_moved.append(f"{label} is on {josh_rate:.0%} of Joshua and {train_rate:.0%} of the training books")
    parts = []
    if moved:
        parts.append("Region rates change between the training books and Acts: " + "; ".join(moved) + ".")
    if josh_moved:
        parts.append("Joshua, which sets the cutoff, is different again: " + "; ".join(josh_moved) + ".")
    return " ".join(parts)


@app.function
def rule_vs_models(fitted):
    # Numbers come from this run. The labels are the same trigger rules, so the rule is the ceiling.
    base_f1 = fitted["baseline"]["f1"]
    by_name = {row["name"]: row for row in fitted["results"]}
    bits = []
    beaten = True
    for name in ("both", "lemmas", "places"):
        row = by_name[name]
        score = row["micrograd"]["f1"]
        if score >= base_f1 or row["pytorch"]["f1"] >= base_f1:
            beaten = False
        bits.append(f"{score:.3f} for {row['title'].lower()}")
    versus = ", ".join(bits[:-1]) + ", and " + bits[-1]
    if beaten:
        head = f"The trigger-lemma rule beats every trained model on Acts: F1 {base_f1:.3f} versus {versus}"
    else:
        head = f"The trigger-lemma rule has F1 {base_f1:.3f} on Acts, versus {versus}"
    return (
        f"{head}, because the labels were produced by those same rules, "
        "so the rule is close to an upper bound and the network did not discover the label."
    )


@app.function
def comparison_text(fitted):
    by_name = {row["name"]: row for row in fitted["results"]}
    order = [by_name[name] for name in ("places", "lemmas", "both")]
    scores = "; ".join(
        f"{row['title']} micrograd F1 {row['micrograd']['f1']:.3f} "
        f"(precision {row['micrograd']['precision']:.3f}, recall {row['micrograd']['recall']:.3f}, "
        f"accuracy {row['micrograd']['accuracy']:.3f}), PyTorch F1 {row['pytorch']['f1']:.3f}"
        for row in order
    )
    mg = {row["name"]: row["micrograd"]["f1"] for row in order}
    added = mg["both"] - mg["lemmas"]
    if added > 0.02:
        lesson = (
            f"Places on top of the lemma recipe raise Acts F1 by {added:.3f} "
            f"(lemmas {mg['lemmas']:.3f}, both {mg['both']:.3f})."
        )
    elif added < -0.02:
        lesson = (
            f"Places on top of the lemma recipe lower Acts F1 by {-added:.3f} "
            f"(lemmas {mg['lemmas']:.3f}, both {mg['both']:.3f}). "
            "The place columns did not earn their keep on Acts."
        )
    else:
        lesson = (
            f"Places on top of the lemma recipe change Acts F1 by {added:+.3f} "
            f"(lemmas {mg['lemmas']:.3f}, both {mg['both']:.3f}). "
            "That is not a real gain on this test."
        )
    places = by_name["places"]
    if places["train_loss"] > places["class_floor"] - 0.005:
        place_note = (
            f"The place network's loss at the epoch Joshua chose is {places['train_loss']:.3f}, "
            f"next to {places['class_floor']:.3f} for a model that ignores the columns and predicts the sample's positive rate. "
            "The flags did not separate the label in the training sample."
        )
    else:
        place_note = (
            f"The place network's loss at the epoch Joshua chose is {places['train_loss']:.3f}, "
            f"below {places['class_floor']:.3f} for a constant prediction, so the flags fit something in the training sample."
        )
    creep = ", ".join(f"{row['title']} {row['creep']:+.1%}" for row in order)
    base, maj, rate = fitted["baseline"], fitted["majority"], fitted["base_rate"]
    prev = fitted["test_positive"] / fitted["test_n"] if fitted["test_n"] else 0.0
    return (
        f"On Acts ({fitted['test_positive']} positives out of {fitted['test_n']}, {prev:.1%}): {scores}. "
        f"The trigger-lemma baseline marks a verse that contains a teacher trigger lemma. "
        f"It has precision {base['precision']:.3f}, recall {base['recall']:.3f}, F1 {base['f1']:.3f}. "
        f"{rule_vs_models(fitted)} "
        f"Feature set B imitates the teacher the same way notebook 2 does, so that baseline is the fair comparison. "
        f"Always predicting the majority class has F1 {maj['f1']:.3f} and accuracy {maj['accuracy']:.3f}. "
        f"Flagging each Acts verse independently with probability {fitted['train_rate']:.3f}, "
        f"the Genesis and Exodus positive rate, has expected precision {rate['precision']:.3f} and expected F1 {rate['f1']:.3f}. "
        f"{place_note} "
        f"The lemma network's loss at the epoch Joshua chose is {by_name['lemmas']['train_loss']:.3f} "
        f"against the same class-mean loss of {by_name['lemmas']['class_floor']:.3f}. "
        f"The joint network's is {by_name['both']['train_loss']:.3f}. {lesson} "
        f"Over the last five epochs the training loss changed by {creep}. "
        f"{shift_sentence(fitted['shift'])}"
    )


@app.function
def learned_text(fitted):
    bits = []
    for result in fitted["results"]:
        top = ", ".join(f"{name} ({score:.2f})" for name, score in result["importance"][:3])
        bits.append(
            f"{result['title']} (lr {result['lr']}, epoch {result['epoch']}, "
            f"Joshua F1 {result['tune_f1']:.2f}, cutoff {result['threshold']:.2f}) leans on {top}."
        )
    return " ".join(bits)


@app.function
def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


@app.function
def dumps_metrics(obj):
    # Most floats stay at 4 decimals. Loss gaps are ~1e-15, so those two fields stay in scientific notation.
    text = json.dumps(jsonable(obj), indent=2)
    atom = re.compile(r'"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')
    sci_key = re.compile(r'^(\s*"(?:loss_max_abs_diff|abs_diff)": )(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(.*)$')

    def repl(match):
        token = match.group(0)
        if token.startswith('"'):
            return token
        if re.fullmatch(r"-?\d+", token):
            return token
        return f"{float(token):.4f}"

    lines = []
    for line in text.split("\n"):
        hit = sci_key.match(line)
        if hit:
            lines.append(f"{hit.group(1)}{float(hit.group(2)):.3e}{hit.group(3)}")
        else:
            lines.append(atom.sub(repl, line))
    return "\n".join(lines)


@app.function
def check_basics():
    assert name_key("Beer-sheba") == name_key("Beersheba")
    assert name_key("The Nile") == "nile"
    assert regions_for("egypt", 30.0, 31.2) == {"egypt"}
    assert regions_for("sinai", 28.5, 33.9) == {"sinai"}
    assert regions_for("jerusalem", 31.78, 35.22) == {"jerusalem"}
    assert regions_for("babylon", 32.5, 44.4) == {"mesopotamia"}
    assert regions_for("rome", 41.9, 12.5) == set()
    quoted = '"Mission to Corinth, 1&2 Thess Written",Third Missionary Journey Begins'
    assert split_field(quoted)[0].startswith("Mission to Corinth")
    assert archaic_lemma("prayeth", "prayeth") == "pray"
    assert archaic_lemma("sinneth", "sinneth") == "sin"
    assert "pray" in TRIGGER_LEMMAS and "lord" not in TRIGGER_LEMMAS
    got = prf([1, 0, 1], [1, 1, 0])
    assert (got["tp"], got["fp"], got["fn"]) == (1, 1, 1)
    assert abs(0.7 * 4 + 0 - 2.8) < 1e-9
    assert HIDDEN == 8 and EPOCHS >= 36 and len(PLACE_FEATURES) == 8
    kept = verse_flags(
        [
            {"token_index": 0, "text": "kept", "lemma": "keep", "lemma_fix": "keep", "pos": "VERB", "tag": "VBD", "dep": "ROOT", "head_index": 0},
            {"token_index": 1, "text": "not", "lemma": "not", "lemma_fix": "not", "pos": "PART", "tag": "RB", "dep": "neg", "head_index": 0},
        ]
    )
    assert "negated_obedience" in kept and "keep" in kept
    cried = verse_flags(
        [
            {"token_index": 0, "text": "cried", "lemma": "cry", "lemma_fix": "cry", "pos": "VERB", "tag": "VBD", "dep": "ROOT", "head_index": 0},
            {"token_index": 1, "text": "unto", "lemma": "unto", "lemma_fix": "unto", "pos": "ADP", "tag": "IN", "dep": "prep", "head_index": 0},
            {"token_index": 2, "text": "the", "lemma": "the", "lemma_fix": "the", "pos": "DET", "tag": "DT", "dep": "det", "head_index": 3},
            {"token_index": 3, "text": "LORD", "lemma": "LORD", "lemma_fix": "lord", "pos": "PROPN", "tag": "NNP", "dep": "pobj", "head_index": 1},
        ]
    )
    assert "cry_call_unto" in cried
    sample = take_sample(
        pd.DataFrame({"y": [1, 0, 0, 0], "book": ["Gen"] * 4, "osisRef": list("abcd")}),
        4,
        0,
    )
    assert len(sample) == 4 and int(sample["y"].sum()) == 2
    rare = np.array([1, 1] + [0] * 98)
    separated = np.array([0.9, 0.8] + [0.1] * 98)
    _cut, separated_f1 = best_threshold(rare, separated)
    assert separated_f1 > 0.5
    same = above_cut(np.array([0.5, 0.5 - 5e-7]), 0.5)
    assert bool(same[0]) and bool(same[1])
    sample_metrics = dumps_metrics(
        {
            "loss_max_abs_diff": 2.998e-15,
            "f1": 0.84512,
            "n": 3,
            "loss_by_epoch": [{"abs_diff": 1.23e-16, "train": 0.25}],
        }
    )
    assert '"loss_max_abs_diff": 2.998e-15' in sample_metrics
    assert '"abs_diff": 1.230e-16' in sample_metrics
    assert '"f1": 0.8451' in sample_metrics
    assert '"n": 3' in sample_metrics
    assert "0.0000" not in sample_metrics


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
# Places and the three measures, together

This notebook lays two earlier results on the same verse id. One is a place name in the verse. The other is that verse's counts for references to God, prayer, and sin. Story order is the usual order of the books.

The map asks where those three counts sit as the story moves. The small network asks a narrower question: can place flags, or a short list of dictionary words, or both together, tell a verse where someone prays or where sin is named?
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
## Where the rows come from

Place candidates are the cached GLiNER spans in `data/cache/gliner_places.parquet`. Notebook 1 did not save the classifier's accept/reject decision, and this notebook does not rerun GLiNER or that classifier. A span is kept when its name is in the OpenBible ancient list or the Theographic place list. Coordinates come from OpenBible first. Theographic latitude and longitude fill names OpenBible does not locate. Birthplace, death place, people who have been there, and events come from Theographic's place row, plus events whose location field points at that place.

The three counts are read from `data/cache/nb2_verse_measures.parquet`. They are the notebook 2 rules, not a new reading of the verse. God is a count of name-mentions. Prayer and sin are yes/no verse labels.
        """
    )
    return


@app.cell
def _():
    check_basics()
    started = time.time()
    measures = load_measures()
    books = load_books()
    if set(measures["book"]) != set(books["osisName"]):
        raise RuntimeError("measure books and Books.csv do not match")
    ob_names, ob_coords = load_openbible()
    th_names, th_coords, links = load_theographic()
    coords = merge_coords(ob_coords, th_coords)
    spans = load_spans()
    hits, info = build_places(spans, ob_names | th_names, coords, links)
    verse_x = verse_features(hits)
    jerusalem = coords.get("jerusalem")
    if jerusalem is None or not (30 < jerusalem[0] < 33 and 34 < jerusalem[1] < 37):
        raise RuntimeError(f"Jerusalem coordinates look wrong: {jerusalem}")
    return (books, hits, info, measures, started, verse_x)


@app.cell
def _(hits, info, measures, mo, verse_x):
    _with_place = len(verse_x)
    _with_coord = sum(1 for meta in info.values() if meta["lat"] is not None)
    mo.md(
        f"""
## The join

Every kept place mention is attached to the verse id it came from. A verse that names two places gives both places that verse's God, prayer, and sin numbers. That double count is a limit of joining on the verse rather than on a clause. {_with_place:,} verses have at least one gazetteer place. {_with_coord:,} distinct names have a coordinate and can appear on the map. The place model later uses {len(hits):,} verse-place rows. Verses with no kept place are still in the model; their place flags are all zero. The label on those rows is prayer or sin: {int(measures['y'].sum()):,} of {len(measures):,} verses.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
## How the bubbles move

Each frame is one book, in canonical order. A book is a stretch a reader already knows by name, and sixty-six frames are enough to see a place grow and then fade.

Inside a frame, each place can draw three bubbles: God in blue, prayer in orange, sin in red. They sit a little apart so one does not hide the other. The size is not the raw count for that book alone. It is a decayed running total. When a book adds mentions, the bubble grows. Each later book multiplies what was already there by 0.7 and then adds the new mentions. After four quiet books a bubble is about a quarter of the size it had (0.7 to the fourth is about 0.24). That is why a place shrinks when the story moves on, instead of vanishing at the book boundary or staying at full size forever.

God is mentioned much more often than prayer or sin. Each color is scaled by its own largest bubble in the whole story, so prayer and sin stay visible. The hover text shows the smoothed counts and the current book's raw counts, plus Theographic people and events. A bubble under 0.4 is left off the frame, and a frame draws at most 40 places, the ones with the strongest smoothed count.
        """
    )
    return


@app.cell
def _(books, hits, info, measures):
    sequence = books["osisName"].tolist()
    titles = dict(zip(books["osisName"], books["bookName"]))
    counts = book_counts(hits, measures)
    frames = smooth_story(sequence, counts)
    maxes = measure_maxes(frames, info)
    lon_lim, lat_lim = geo_limits(info)
    animation, drawn = map_figure(sequence, titles, frames, counts, info, maxes, lon_lim, lat_lim)
    images = [
        render_gif_frame(titles[book], table, maxes, lon_lim, lat_lim, i + 1, len(sequence))
        for i, (book, table) in enumerate(zip(sequence, drawn))
    ]
    gif_bytes = save_gif(images, GIF_PATH)
    mass = region_mass(frames, sequence, info)
    peak_table, pattern_sentence = pattern_report(mass, titles)
    map_stats = {
        "frames": len(sequence),
        "gif_bytes": int(gif_bytes),
        "gif": "gifs/nb3_joint_map.gif",
        "decay": DECAY,
        "min_draw": MIN_DRAW,
        "max_draw": MAX_DRAW,
        "places_with_coordinates": int(sum(meta["lat"] is not None for meta in info.values())),
        "verse_place_rows": int(len(hits)),
        "rule": (
            "GLiNER span kept when the name is in OpenBible or Theographic; "
            "OpenBible coordinates first; book frames; decay 0.7"
        ),
    }
    print(f"gif {gif_bytes} bytes {len(images)} frames", flush=True)
    print(pattern_sentence, flush=True)
    return (animation, map_stats, pattern_sentence, peak_table)


@app.cell
def _(animation):
    animation
    return


@app.cell
def _(map_stats, mo, pattern_sentence, peak_table):
    mo.md(
        f"""
## How to read the map

{pattern_sentence}

The GIF has **{map_stats['frames']}** frames and is **{map_stats['gif_bytes'] / 1_000_000:.1f} MB**, written to `{map_stats['gif']}`.

Read this as a picture of vocabulary sitting next to place names, not as a travel log. A verse can name Egypt while the action is somewhere else. A verse with two places credits both. The gazetteer keeps famous names and drops GLiNER spans that are not on either list, which is a stricter filter than notebook 1's classifier and a different one: the classifier weights were not saved. Places with no coordinate are in the counts above only when a name matched, and they are not drawn. The table is the peak book for each region.
        """
    )
    return


@app.cell
def _(peak_table):
    peak_table
    return


@app.cell
def _(mo):
    mo.md(
        """
## What the network is asked to predict

The label is verse-level, and it is positive when notebook 2 marked prayer or sin. Either one counts as a person interacting with God: speaking to God, or a verse that names sin, rebellion, or a command broken. Requiring both would leave almost no positive verses. A verse that only mentions God, with no prayer and no sin, stays negative. God-mentions are common, and they are not the question.

The split is the same as the other notebooks. Train on Genesis and Exodus. Joshua picks the learning rate and the epoch. Acts is scored once, after those choices are fixed.

Three feature sets are trained separately. Each gets its own micrograd network first, then a PyTorch twin with the same width, the same starting weights, the same rows in the same order, the same mean squared error, and full-batch gradient descent at the same learning rate for the same number of epochs. The notebook stops if their Acts decisions differ.

- **Places only.** Eight numbers, each on a 0 to 1 scale: the verse has a kept place, how many (capped at four, then divided by four), and six region flags from coordinates and a few names. The regions are Egypt, the Sinai wilderness, Canaan, Jerusalem, Mesopotamia or Babylon, and "other" for a place that falls in none of those.
- **Lemmas only.** This set imitates the teacher the same way notebook 2 does. Every input is 0 or 1, and every lemma uses the King James fix (`lemma_fix`). First come the teacher's trigger lemmas that actually occur in Genesis and Exodus. Three further inputs are computed from that same fix-up layer. `cry_call_unto` is cry or call aimed at God with unto, upon, to, or on. `negated_obedience` is keep or hearken with not. `directed_at_god` is forsake, provoke, or tempt aimed at God. After those, up to eight context lemmas fill out the list: content words that occur in 5 to 80 training verses and whose presence rate differs most between marked and unmarked training verses. A trigger with no Genesis or Exodus verse is left out. Joshua is not used to choose the list.
- **Both.** The place flags stacked on that lemma list, under the 30-input cap.

The hidden layer has eight units. Training repeats the marked Genesis and Exodus verses until they match the unmarked half, because positives are rare and mean squared error would otherwise fit the negatives only. The two learning rates are 0.3 and 0.4. Joshua picks which rate and which epoch to keep.
        """
    )
    return


@app.cell
def _(measures):
    tokens = load_model_tokens()
    flags = build_flags(tokens)
    lemmas, absent = select_features(tokens, measures, flags)
    print("lemmas " + ", ".join(lemmas), flush=True)
    print("absent " + ", ".join(absent), flush=True)
    return (absent, flags, lemmas)


@app.cell
def _(flags, lemmas, measures, verse_x):
    fitted = fit_all(measures, verse_x, lemmas, flags)
    table = metrics_table(fitted)
    curves = loss_figure(fitted["results"])
    loss_table = pd.concat([row["loss_table"] for row in fitted["results"]], ignore_index=True)
    shown_loss = loss_table.copy()
    for _col in ("micrograd_train", "pytorch_train", "micrograd_tune", "pytorch_tune"):
        shown_loss[_col] = shown_loss[_col].map(lambda v: round(float(v), 6))
    shown_loss["abs_diff"] = shown_loss["abs_diff"].map(lambda v: f"{float(v):.3e}")
    print(table.to_string(index=False), flush=True)
    print(f"max abs loss diff {max(row['max_diff'] for row in fitted['results']):.3e}", flush=True)
    return (curves, fitted, loss_table, shown_loss, table)


@app.cell
def _(fitted, mo):
    mo.md(
        f"""
## Acts, scored once

{rule_vs_models(fitted)}

Joshua chose the learning rate and the epoch, separately for each feature set. The table is precision, recall, F1, and accuracy on Acts. Three references sit above the models. The majority class predicts the common label on every verse. The train-base-rate row is labelled expected counts: each verse flagged independently with probability equal to the Genesis and Exodus positive rate. The trigger-lemma baseline marks a verse positive when it contains a teacher trigger lemma. Feature set B uses those same lemmas, plus the three fix-up flags, the same way notebook 2 does. Micrograd and PyTorch decisions are asserted identical. The loss table under the curves is how far apart they were at each epoch.
        """
    )
    return


@app.cell
def _(table):
    table
    return


@app.cell
def _(curves):
    curves
    return


@app.cell
def _(shown_loss):
    shown_loss
    return


@app.cell
def _(absent, fitted, lemmas, mo):
    _learned = learned_text(fitted)
    _compare = comparison_text(fitted)
    _words = ", ".join(lemmas)
    _missing = ", ".join(absent) if absent else "none"
    mo.md(
        f"""
## What the three models learned

Feature set B imitates the teacher the same way notebook 2 does. The list, chosen on Genesis and Exodus, is: {_words}. Trigger lemmas and fix-up flags with no Genesis or Exodus verse, left out: {_missing}.

{_learned}

{_compare}

A weight here is how hard a feature pushes the hidden layer, times how hard that hidden unit pushes the score. A large weight is not proof the feature means prayer or sin. It means that, in Genesis and Exodus, the feature sat near the label more often than the other columns did.
        """
    )
    return


@app.cell
def _(absent, fitted, mo):
    _gap = max(row["max_diff"] for row in fitted["results"])
    _missing = ", ".join(absent) if absent else "none"
    _read = ", ".join(
        f"{row['title']} accuracy {row['micrograd']['accuracy']:.3f} and F1 {row['micrograd']['f1']:.3f}"
        for row in fitted["results"]
    )
    mo.md(
        f"""
## Where this falls short

The largest gap between a micrograd loss and its PyTorch twin is **{_gap:.3e}**. The notebook raises an error if their Acts yes/no decisions differ. A small loss gap says the twin is the same calculation. It does not say the calculation is right about Acts.

The labels are notebook 2's rules. Feature set B imitates that teacher: the trigger lemmas that occur in Genesis and Exodus, the three fix-up flags, and a few context lemmas. A high lemma score means the network copied those rules, not a scholar's judgment of prayer or sin. Left out because they never occur in the training books: {_missing}.

Place flags are a few boxes on a map. A verse set in Jerusalem can be a genealogy. Joining on a shared verse does not mean the prayer happened at that place. The paragraph above says what those boxes add on top of the lemma recipe, and how the region rates differ in Joshua and in Acts. Joshua picks the learning rate and the epoch. That book has few positive verses, so the chosen epoch can be noisy. Acts is looked at once. Training used {fitted['train_used']} rows from {fitted['train_available']} Genesis and Exodus verses. The {fitted['train_positive_unique']} marked verses were repeated until the marked half had {fitted['train_positive']} rows. The sample positive rate is {fitted['sample_rate']:.1%}, against {fitted['train_rate']:.1%} in those books as a whole. Joshua has {fitted['tune_positive']} positives out of {fitted['tune_n']}. Acts has {fitted['test_positive']} positives out of {fitted['test_n']}.

This run: {_read}. The majority class has accuracy {fitted['majority']['accuracy']:.3f} and F1 {fitted['majority']['f1']:.3f}.
        """
    )
    return


@app.cell
def _(absent, fitted, lemmas, loss_table, map_stats, measures, started):
    payload = {
        "target": "prayer_label OR sin_label",
        "target_reason": (
            "A verse counts when a person prays or the verse names sin. "
            "Either is an interaction with God. God-mentions alone stay negative."
        ),
        "place_rule": map_stats["rule"],
        "n_verses": int(len(measures)),
        "positives": int(measures["y"].sum()),
        "place_features": PLACE_FEATURES,
        "lemmas": list(lemmas),
        "fixup_flags": [name for name in DERIVED_FEATURES if name in lemmas],
        "absent_triggers": list(absent),
        "feature_rule": (
            "Feature set B imitates the teacher the same way notebook 2 does. "
            "On Genesis and Exodus only, using lemma_fix: teacher trigger lemmas that occur at least once, "
            "plus cry_call_unto, negated_obedience, and directed_at_god when they occur, "
            "plus up to 8 context lemmas with 5 to 80 training verses and the largest label-rate gap. "
            "Feature set A is the place flags. Feature set C stacks A on B. "
            "Place count is capped at four and divided by four."
        ),
        "training": {
            "books": list(TRAIN_BOOKS),
            "tune_book": TUNE_BOOK,
            "test_book": TEST_BOOK,
            "rows_available": fitted["train_available"],
            "rows_used": fitted["train_used"],
            "rows_positive": fitted["train_positive"],
            "rows_positive_unique": fitted["train_positive_unique"],
            "sample_positive_rate": fitted["sample_rate"],
            "train_positive_rate": fitted["train_rate"],
            "tune_rows": fitted["tune_n"],
            "tune_positive": fitted["tune_positive"],
            "test_rows": fitted["test_n"],
            "test_positive": fitted["test_positive"],
            "hidden": HIDDEN,
            "epochs_ran": EPOCHS,
            "seed": SEED,
            "loss": "mean squared error on the prayer-or-sin label",
            "by_features": {
                row["name"]: {
                    "lr": row["lr"],
                    "epoch": row["epoch"],
                    "threshold": row["threshold"],
                    "joshua_f1": row["tune_f1"],
                    "n_features": len(row["features"]),
                    "train_loss": row["train_loss"],
                    "class_mean_loss": row["class_floor"],
                    "last5_loss_change": row["creep"],
                }
                for row in fitted["results"]
            },
        },
        "acts": {
            "baseline_majority": fitted["majority"],
            "baseline_train_rate": fitted["base_rate"],
            "baseline_trigger_lemmas": fitted["baseline"],
            **{row["name"]: {"micrograd": row["micrograd"], "pytorch": row["pytorch"]} for row in fitted["results"]},
        },
        "region_rates": fitted["shift"],
        "loss_max_abs_diff": max(row["max_diff"] for row in fitted["results"]),
        "loss_by_epoch": loss_table.to_dict(orient="records"),
        "top_features": {row["name"]: row["importance"] for row in fitted["results"]},
        "map": map_stats,
        "runtime_sec": round(time.time() - started, 1),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    archive(METRICS_PATH)
    text = dumps_metrics(payload)
    if ("/" + "home") in text or ("/" + "usr") in text:
        raise RuntimeError("metrics json contains an absolute path")
    METRICS_PATH.write_text(text)
    print(text, flush=True)
    return (payload,)


if __name__ == "__main__":
    app.run()


