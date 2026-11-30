import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import json
    import os
    import random
    import re
    import shutil
    import subprocess
    import sys
    import time
    from collections import Counter
    from io import BytesIO
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import spacy
    import torch
    from PIL import Image, ImageDraw
    from micrograd.engine import Value
    from micrograd.nn import MLP
    from spacy.matcher import Matcher
    from spacy.tokens import Doc
    from wordcloud import WordCloud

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
    TOKEN_CACHE = DATA_DIR / "cache" / "spacy_tokens.parquet"
    MEASURES_PATH = DATA_DIR / "cache" / "nb2_verse_measures.parquet"
    METRICS_PATH = DATA_DIR / "results" / "nb2_metrics.json"
    GIF_CLOUD = ROOT / "gifs" / "nb2_wordcloud.gif"
    GIF_MEASURES = ROOT / "gifs" / "nb2_measures.gif"
    # Set RECOMPUTE_SPACY=1 to ignore a finished cache and rerun scripts/parse_spacy.py.
    RECOMPUTE = os.environ.get("RECOMPUTE_SPACY", "") == "1"

    SEED = 0
    # ponytail: 480-row balanced sample, hidden 8, 36 epochs, two learning rates (~5 min).
    TRAIN_CAP = 480
    HIDDEN = 8
    EPOCHS = 36
    LRS = (0.4, 0.6)
    INIT_SCALE = 0.2
    N_FEATURES = 24
    N_CONTEXT = 8
    CONTEXT_MIN = 5
    CONTEXT_MAX = 80
    TRAIN_BOOKS = ("Gen", "Exod")
    TUNE_BOOK = "Josh"
    TEST_BOOK = "Acts"
    WINDOW = 10
    EXPECTED_VERSES = 31102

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
    PRAYER_VERBS = {"pray", "supplicate", "intercede"}
    CRY_VERBS = {"cry", "call"}
    PRAYER_NOUNS = {"prayer", "supplication"}
    GOD_PREPS = {"unto", "upon", "to", "on"}
    SIN_LEMMAS = {
        "sin", "iniquity", "transgression", "wickedness",
        "rebel", "rebellion", "disobey",
    }
    SIN_GOD_VERBS = {"forsake", "provoke", "tempt"}
    NEG_VERBS = {"keep", "hearken"}
    PRAYER_KEYS = PRAYER_VERBS | PRAYER_NOUNS | {"cry_call_unto"}
    SIN_KEYS = SIN_LEMMAS | {"directed_at_god", "negated_obedience"}
    TRIGGER_LEMMAS = (
        "pray", "prayer", "supplication", "supplicate", "intercede",
        "sin", "iniquity", "transgression", "wickedness",
        "rebel", "rebellion", "disobey",
        "forsake", "provoke", "tempt",
    )
    DERIVED_FEATURES = ("cry_call_unto", "negated_obedience", "directed_at_god")
    GOD_TEXT = {"LORD", "Lord", "God", "Father", "Almighty"}
    PRAYER_SUBJECTS = {"PRAYER", "LORD'S PRAYER", "PRAYERFULNESS", "INTERCESSION"}
    SIN_SUBJECTS = {"SIN", "UNPARDONABLE SIN", "POPULAR SINS", "SINNER"}
    DEMO_VERSES = ("Ps.78.56", "Deut.32.15", "Num.11.2", "Exod.8.12")
    GROUP_ORDER = (
        "Law", "History", "Poetry", "Prophets", "Gospels", "Acts", "Epistles", "Revelation",
    )
    DIV_GROUP = {
        "Pentateuch": "Law",
        "Historical": "History",
        "Poetry-Wisdom": "Poetry",
        "Major Prophets": "Prophets",
        "Minor Prophets": "Prophets",
        "Gospels": "Gospels",
        "Acts": "Acts",
        "Pauline Epistles": "Epistles",
        "General Epistles": "Epistles",
        "Revelation": "Revelation",
    }
    NAVE_BOOKS = {
        "GEN": "Gen", "EXO": "Exod", "LEV": "Lev", "NUM": "Num", "DEU": "Deut",
        "JOS": "Josh", "JDG": "Judg", "RUT": "Ruth",
        "1SA": "1Sam", "2SA": "2Sam", "1KI": "1Kgs", "2KI": "2Kgs",
        "1CH": "1Chr", "2CH": "2Chr", "EZR": "Ezra", "NEH": "Neh", "EST": "Esth",
        "JOB": "Job", "PSA": "Ps", "PRO": "Prov", "ECC": "Eccl", "SO": "Song",
        "ISA": "Isa", "JER": "Jer", "LAM": "Lam", "EZK": "Ezek", "DAN": "Dan",
        "HOS": "Hos", "JOL": "Joel", "AMO": "Amos", "OBA": "Obad", "JON": "Jonah",
        "MIC": "Mic", "NAM": "Nah", "HAB": "Hab", "ZEP": "Zeph", "HAG": "Hag",
        "ZEC": "Zech", "MAL": "Mal",
        "MAT": "Matt", "MRK": "Mark", "LUK": "Luke", "JHN": "John", "ACT": "Acts",
        "ROM": "Rom", "1CO": "1Cor", "2CO": "2Cor", "GAL": "Gal", "EPH": "Eph",
        "PHP": "Phil", "COL": "Col", "1TH": "1Thess", "2TH": "2Thess",
        "1TI": "1Tim", "2TI": "2Tim", "TIT": "Titus", "PHM": "Phlm", "HEB": "Heb",
        "JAS": "Jas", "1PE": "1Pet", "2PE": "2Pet",
        "1JN": "1John", "2JN": "2John", "3JN": "3John", "JUD": "Jude", "JUDE": "Jude",
        "REV": "Rev",
    }
    _VERS = r"\d{1,3}(?:\s*-\s*\d{1,3})?(?:\s*,\s*\d{1,3}(?:\s*-\s*\d{1,3})?)*"
    _BOOK_ALT = "|".join(sorted(NAVE_BOOKS, key=len, reverse=True))
    BOOK_REF = re.compile(
        rf"\b(?P<book>{_BOOK_ALT})\s+(?P<chap>\d{{1,3}})(?::(?P<vers>{_VERS}))?",
        re.IGNORECASE,
    )
    CONT_REF = re.compile(
        rf"(?:;|,)\s*(?:with\s+)?(\d{{1,3}})(?::({_VERS}))?",
        re.IGNORECASE,
    )
    NLP_BLANK = spacy.blank("en")
    GOD_MATCHER = Matcher(NLP_BLANK.vocab)
    GOD_MATCHER.add("HOSTS", [[{"ORTH": "LORD"}, {"LOWER": "of"}, {"LOWER": "hosts"}]])
    GOD_MATCHER.add("ALMIGHTY", [[{"LOWER": "the"}, {"LOWER": "almighty"}], [{"ORTH": "Almighty"}]])
    GOD_MATCHER.add("MOSTHIGH", [[{"LOWER": "most"}, {"LOWER": "high"}]])
    GOD_MATCHER.add("HOLYONE", [[{"LOWER": "the"}, {"ORTH": "Holy"}, {"ORTH": "One"}]])
    GOD_MATCHER.add("LORD", [[{"ORTH": "LORD"}]])
    GOD_MATCHER.add("GOD", [[{"ORTH": "God"}]])
    GOD_MATCHER.add("LORD2", [[{"ORTH": "Lord"}]])
    GOD_MATCHER.add("FATHER", [[{"ORTH": "Father"}]])

    MEASURE_COLORS = ["#1f4b6e", "#b45309", "#7f1d1d"]
    MEASURE_NAMES = ["God", "Prayer", "Sin"]


@app.function
def archive(path):
    if not path.exists():
        return
    dest_dir = ROOT / "old"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest_dir / f"{path.name}.{time.strftime('%H%M%S')}")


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
def is_verb(token):
    return token["pos"] in {"VERB", "AUX"} or str(token["tag"]).startswith("VB")


@app.function
def inherited_subjects(tokens):
    by_i = {t["token_index"]: t for t in tokens}
    subjects = {}
    for token in tokens:
        if token["dep"] not in {"nsubj", "nsubjpass"}:
            continue
        head = by_i.get(token["head_index"])
        if head is not None and is_verb(head):
            subjects.setdefault(token["head_index"], token["token_index"])
    guard = 0
    changed = True
    while changed and guard <= len(tokens):
        changed = False
        guard += 1
        for token in tokens:
            if token["dep"] != "conj" or not is_verb(token):
                continue
            if token["token_index"] in subjects:
                continue
            if token["head_index"] in subjects:
                subjects[token["token_index"]] = subjects[token["head_index"]]
                changed = True
    return subjects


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
def count_god_refs(tokens):
    if not tokens:
        return 0
    words = [t["text"] if t["text"] else " " for t in tokens]
    doc = Doc(NLP_BLANK.vocab, words=words)
    spans = sorted(((a, b) for _mid, a, b in GOD_MATCHER(doc)), key=lambda s: (-(s[1] - s[0]), s[0]))
    used = [False] * len(tokens)
    count = 0
    for start, end in spans:
        if any(used[i] for i in range(start, end)):
            continue
        for i in range(start, end):
            used[i] = True
        count += 1
    return count


@app.function
def verse_is_prayer(tokens):
    for token in tokens:
        if token["lemma_fix"] in PRAYER_VERBS or token["lemma_fix"] in PRAYER_NOUNS:
            return True
    for token in tokens:
        if token["lemma_fix"] in CRY_VERBS and cry_directed(tokens, token["token_index"]):
            return True
    return False


@app.function
def verse_is_sin(tokens):
    negated = negated_verb_ids(tokens)
    for token in tokens:
        lemma = token["lemma_fix"]
        if lemma in SIN_LEMMAS:
            return True
        if lemma in SIN_GOD_VERBS and is_verb(token) and verb_toward_god(tokens, token["token_index"]):
            return True
        if lemma in NEG_VERBS and token["token_index"] in negated:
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
def label_counts(tokens):
    return (
        count_god_refs(tokens),
        int(verse_is_prayer(tokens)),
        int(verse_is_sin(tokens)),
    )


@app.function
def rule_notes(tokens):
    notes = []
    subjects = inherited_subjects(tokens)
    negated = negated_verb_ids(tokens)
    by_i = {t["token_index"]: t for t in tokens}
    for token in tokens:
        index = token["token_index"]
        if token["dep"] == "conj" and is_verb(token) and index in subjects:
            notes.append(f"{token['text']} inherits subject {by_i[subjects[index]]['text']}")
        fixed = token["lemma"].lower() != token["lemma_fix"] or token["text"].lower() in ARCHAIC
        if fixed and token["text"].lower() != token["lemma_fix"]:
            notes.append(f"{token['text']} lemma {token['lemma']} -> {token['lemma_fix']}")
        if index in negated and token["lemma_fix"] in NEG_VERBS:
            notes.append(f"negated {token['lemma_fix']}")
        if token["lemma_fix"] in PRAYER_VERBS:
            notes.append(f"prayer verb {token['lemma_fix']}")
        if token["lemma_fix"] in PRAYER_NOUNS:
            notes.append(f"prayer noun {token['lemma_fix']}")
        if token["lemma_fix"] in CRY_VERBS and cry_directed(tokens, index):
            notes.append(f"{token['lemma_fix']} directed to God")
        if token["lemma_fix"] in SIN_GOD_VERBS and is_verb(token) and verb_toward_god(tokens, index):
            notes.append(f"{token['lemma_fix']} toward God")
    seen = []
    for note in notes:
        if note not in seen:
            seen.append(note)
    return "; ".join(seen)


@app.function
def canon_book(raw):
    if raw.isupper() or (raw[:1].isdigit() and raw[1:].isupper()):
        return NAVE_BOOKS.get(raw.upper())
    if raw in {"So", "Jude"}:
        return NAVE_BOOKS[raw.upper()]
    return None


@app.function
def expand_verses(spec):
    if spec is None or str(spec).strip() == "":
        return None
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start, stop = int(left), int(right)
            if stop < start:
                start, stop = stop, start
            if stop - start > 180:
                stop = start + 180
            out.extend(range(start, stop + 1))
        else:
            out.append(int(part))
    return out


@app.function
def add_ref(found, book, chapter, spec, by_verse, by_chap):
    verses = expand_verses(spec)
    if verses is None:
        found.update(by_chap.get((book, chapter), ()))
        return
    for verse in verses:
        osis = by_verse.get((book, chapter, verse))
        if osis:
            found.add(osis)


@app.function
def refs_to_osis(text, by_verse, by_chap):
    found = set()
    if not isinstance(text, str) or not text:
        return found
    matches = list(BOOK_REF.finditer(text))
    for i, match in enumerate(matches):
        book = canon_book(match.group("book"))
        if not book:
            continue
        add_ref(found, book, int(match.group("chap")), match.group("vers"), by_verse, by_chap)
        nxt = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        gap = text[match.end() : nxt].lstrip()
        while gap:
            cont = CONT_REF.match(gap)
            if not cont:
                break
            add_ref(found, book, int(cont.group(1)), cont.group(2), by_verse, by_chap)
            gap = gap[cont.end() :].lstrip()
    return found


@app.function
def verse_indexes(verses):
    by_verse = {}
    by_chap = {}
    for osis in verses["osisRef"]:
        book, chapter, verse = str(osis).split(".")
        key = (book, int(chapter), int(verse))
        by_verse[key] = osis
        by_chap.setdefault((book, int(chapter)), []).append(osis)
    return by_verse, by_chap


@app.function
def nave_gold(naves, subjects, by_verse, by_chap):
    found = set()
    rows = naves[naves["subject"].isin(subjects)]
    for entry in rows["entry"].fillna(""):
        found |= refs_to_osis(entry, by_verse, by_chap)
    return found


@app.function
def prf(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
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
def set_scores(pred, gold, n_verses):
    pred = set(pred)
    gold = set(gold)
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    tn = n_verses - tp - fp - fn
    if tn < 0:
        raise RuntimeError("label sets are not inside the verse list")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": score,
        "agreement": (tp + tn) / n_verses if n_verses else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_pred": len(pred),
        "n_gold": len(gold),
    }


@app.function
def best_threshold(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y_true) == 0 or int(y_true.sum()) == 0:
        return 0.5, 0.0
    cuts = np.unique(
        np.concatenate([np.quantile(scores, np.linspace(0, 1, 41)), scores[y_true == 1]])
    )
    best_cut, best_f1 = 0.5, -1.0
    for cut in cuts:
        score = prf(y_true, scores >= cut)["f1"]
        if score > best_f1:
            best_cut, best_f1 = float(cut), score
    return best_cut, best_f1


@app.function
def unpack(params, nin, nh, nout=2):
    idx = 0
    w1 = np.zeros((nh, nin))
    b1 = np.zeros(nh)
    for row in range(nh):
        w1[row] = params[idx : idx + nin]
        idx += nin
        b1[row] = params[idx]
        idx += 1
    w2 = np.zeros((nout, nh))
    b2 = np.zeros(nout)
    for row in range(nout):
        w2[row] = params[idx : idx + nh]
        idx += nh
        b2[row] = params[idx]
        idx += 1
    if idx != len(params):
        raise RuntimeError(f"init length {len(params)} unpacked as {idx}")
    return w1, b1, w2, b2


@app.function
def predict_scores(params, matrix, nh, nout=2):
    if len(matrix) == 0:
        return np.zeros((0, nout))
    w1, b1, w2, b2 = unpack(params, matrix.shape[1], nh, nout)
    hidden = np.maximum(0.0, matrix @ w1.T + b1)
    return hidden @ w2.T + b2


@app.function
def build_torch(init, nin, nh, nout=2):
    net = torch.nn.Sequential(
        torch.nn.Linear(nin, nh),
        torch.nn.ReLU(),
        torch.nn.Linear(nh, nout),
    ).double()
    idx = 0
    with torch.no_grad():
        for row in range(nh):
            net[0].weight[row] = torch.tensor(init[idx : idx + nin], dtype=torch.float64)
            idx += nin
            net[0].bias[row] = float(init[idx])
            idx += 1
        for row in range(nout):
            net[2].weight[row] = torch.tensor(init[idx : idx + nh], dtype=torch.float64)
            idx += nh
            net[2].bias[row] = float(init[idx])
            idx += 1
    if idx != len(init):
        raise RuntimeError(f"init length {len(init)} unpacked as {idx}")
    return net


@app.function
def loss_pair(scores, labels):
    return float(np.mean(np.sum((scores - labels) ** 2, axis=1)))


@app.function
def train_micrograd(matrix, labels, tune_x, tune_y, nh, lr, epochs, seed):
    random.seed(seed)
    model = MLP(matrix.shape[1], [nh, 2])
    for param in model.parameters():
        param.data *= INIT_SCALE
    init = [p.data for p in model.parameters()]
    hist = []
    snaps = []
    n = len(labels)
    for epoch in range(1, epochs + 1):
        model.zero_grad()
        total = Value(0.0)
        for i in range(n):
            pred = model([Value(float(v)) for v in matrix[i]])
            err = (pred[0] - float(labels[i, 0])) ** 2 + (pred[1] - float(labels[i, 1])) ** 2
            total = total + err
        loss = total * (1.0 / n)
        loss.backward()
        for param in model.parameters():
            param.data -= lr * param.grad
        snap = [p.data for p in model.parameters()]
        tune_scores = predict_scores(snap, tune_x, nh)
        t0, f0 = best_threshold(tune_y[:, 0], tune_scores[:, 0])
        t1, f1 = best_threshold(tune_y[:, 1], tune_scores[:, 1])
        hist.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.data),
                "tune_loss": loss_pair(tune_scores, tune_y),
                "tune_f1": 0.5 * (f0 + f1),
                "t_prayer": t0,
                "t_sin": t1,
            }
        )
        snaps.append(snap)
        print(
            f"lr={lr} epoch {epoch} train {loss.data:.4f} "
            f"tune {hist[-1]['tune_loss']:.4f} joshua_f1 {hist[-1]['tune_f1']:.3f}",
            flush=True,
        )
    return init, hist, snaps


@app.function
def train_torch(init, matrix, labels, tune_x, tune_y, nh, lr, epochs):
    net = build_torch(init, matrix.shape[1], nh)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    x = torch.tensor(np.ascontiguousarray(matrix), dtype=torch.float64)
    y = torch.tensor(np.ascontiguousarray(labels), dtype=torch.float64)
    xt = torch.tensor(np.ascontiguousarray(tune_x), dtype=torch.float64)
    yt = torch.tensor(np.ascontiguousarray(tune_y), dtype=torch.float64)
    hist = []
    states = []
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        pred = net(x)
        loss = ((pred - y) ** 2).sum(dim=1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            tune_loss = ((net(xt) - yt) ** 2).sum(dim=1).mean()
        hist.append({"epoch": epoch, "train_loss": float(loss.detach()), "tune_loss": float(tune_loss)})
        states.append({k: v.detach().clone() for k, v in net.state_dict().items()})
    return net, hist, states


@app.function
def load_verses():
    verses = pd.read_csv(
        DATA_DIR / "theographic" / "Verses.csv",
        encoding="utf-8-sig",
        usecols=["osisRef", "book", "chapter", "verseText"],
    )
    if len(verses) != EXPECTED_VERSES:
        raise RuntimeError(f"expected {EXPECTED_VERSES} verses, found {len(verses)}")
    verses["verseText"] = verses["verseText"].fillna("").astype(str)
    verses["verse_i"] = np.arange(len(verses))
    return verses


@app.function
def load_tokens():
    if TOKEN_CACHE.exists() and not RECOMPUTE:
        got = int(pd.read_parquet(TOKEN_CACHE, columns=["osisRef"])["osisRef"].nunique())
        if got == EXPECTED_VERSES:
            return pd.read_parquet(TOKEN_CACHE)
        raise RuntimeError(
            f"{TOKEN_CACHE.name} has {got} verses, expected {EXPECTED_VERSES}. "
            "Set RECOMPUTE_SPACY=1 to rebuild."
        )
    script = ROOT / "scripts" / "parse_spacy.py"
    subprocess.check_call([sys.executable, "-u", str(script)], cwd=str(ROOT))
    return pd.read_parquet(TOKEN_CACHE)


@app.function
def tokens_of(frame, osis):
    sub = frame[frame["osisRef"] == osis].sort_values("token_index")
    rows = []
    for rec in sub.itertuples(index=False):
        rows.append(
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
    return rows


@app.function
def build_measures(verses, tokens):
    god, prayer, sin, flags = {}, {}, {}, {}
    cols = ["verse_i", "token_index", "text", "lemma", "lemma_fix", "pos", "tag", "dep", "head_index"]
    work = tokens.sort_values(["verse_i", "token_index"])[cols]
    buf = []
    current = None
    seen = [0]

    def flush(batch):
        if not batch:
            return
        vid = int(batch[0]["verse_i"])
        fl = verse_flags(batch)
        god[vid] = count_god_refs(batch)
        prayer[vid] = int(bool(fl & PRAYER_KEYS))
        sin[vid] = int(bool(fl & SIN_KEYS))
        flags[vid] = fl
        seen[0] += 1
        if seen[0] % 5000 == 0:
            print(f"labeled {seen[0]} verses", flush=True)

    for rec in work.itertuples(index=False):
        item = {
            "verse_i": int(rec.verse_i),
            "token_index": int(rec.token_index),
            "text": rec.text,
            "lemma": rec.lemma,
            "lemma_fix": rec.lemma_fix,
            "pos": rec.pos,
            "tag": rec.tag,
            "dep": rec.dep,
            "head_index": int(rec.head_index),
        }
        if current is None:
            current = item["verse_i"]
        if item["verse_i"] != current:
            flush(buf)
            buf = []
            current = item["verse_i"]
        buf.append(item)
    flush(buf)
    out = verses[["osisRef", "book", "chapter", "verse_i"]].copy()
    out["god_refs"] = out["verse_i"].map(god).fillna(0).astype(int)
    out["prayer_label"] = out["verse_i"].map(prayer).fillna(0).astype(int)
    out["sin_label"] = out["verse_i"].map(sin).fillna(0).astype(int)
    return out, flags


@app.function
def build_concordance(tokens):
    sub = tokens[tokens["lemma_fix"].str.fullmatch(r"[a-z]{2,}", na=False)]
    counts = sub.groupby(["lemma_fix", "osisRef"], sort=False).size().reset_index(name="n")
    order = tokens.groupby("osisRef")["verse_i"].min()
    counts["verse_i"] = counts["osisRef"].map(order)
    counts = counts.sort_values(["lemma_fix", "verse_i"])
    index = {}
    for lemma, osis, n in zip(counts["lemma_fix"], counts["osisRef"], counts["n"]):
        index.setdefault(lemma, []).append((osis, int(n)))
    return index


@app.function
def concordance(lemma, index):
    rows = index.get(str(lemma).lower(), [])
    return pd.DataFrame(rows, columns=["osisRef", "n"])


@app.function
def chapter_table(meas):
    rows = []
    for (book, chapter), group in meas.groupby(["book", "chapter"], sort=False):
        n = len(group)
        rows.append(
            {
                "book": book,
                "chapter": chapter,
                "verse_i": int(group["verse_i"].min()),
                "n_verses": n,
                "god_refs": int(group["god_refs"].sum()),
                "prayer_n": int(group["prayer_label"].sum()),
                "sin_n": int(group["sin_label"].sum()),
            }
        )
    out = pd.DataFrame(rows).sort_values("verse_i").reset_index(drop=True)
    out["god_per_100"] = 100.0 * out["god_refs"] / out["n_verses"]
    out["prayer_per_100"] = 100.0 * out["prayer_n"] / out["n_verses"]
    out["sin_per_100"] = 100.0 * out["sin_n"] / out["n_verses"]
    return out


@app.function
def book_summary(chapters):
    rows = []
    for book, group in chapters.groupby("book", sort=False):
        n = int(group["n_verses"].sum())
        rows.append(
            {
                "book": book,
                "verses": n,
                "god_per_100": round(100.0 * group["god_refs"].sum() / n, 2),
                "prayer_per_100": round(100.0 * group["prayer_n"].sum() / n, 2),
                "sin_per_100": round(100.0 * group["sin_n"].sum() / n, 2),
            }
        )
    return pd.DataFrame(rows)


@app.function
def story_windows(chapters, size=WINDOW):
    rows = []
    for start in range(0, len(chapters), size):
        chunk = chapters.iloc[start : start + size]
        n = int(chunk["n_verses"].sum())
        rows.append(
            {
                "w": len(rows),
                "label": str(chunk["chapter"].iloc[0]),
                "book": chunk["book"].iloc[0],
                "n_verses": n,
                "god": 100.0 * chunk["god_refs"].sum() / n,
                "prayer": 100.0 * chunk["prayer_n"].sum() / n,
                "sin": 100.0 * chunk["sin_n"].sum() / n,
            }
        )
    out = pd.DataFrame(rows)
    for col in ("god", "prayer", "sin"):
        out[col + "_s"] = out[col].rolling(3, min_periods=1).mean()
    return out


@app.function
def select_features(tokens, meas, flags, k=N_FEATURES):
    train = meas[meas["book"].isin(TRAIN_BOOKS)]
    present = Counter()
    for verse_i in train["verse_i"].to_numpy():
        present.update(flags.get(int(verse_i), ()))
    chosen = [word for word in TRIGGER_LEMMAS if present[word] >= 1]
    chosen += [word for word in DERIVED_FEATURES if present[word] >= 1]
    absent = [word for word in (*TRIGGER_LEMMAS, *DERIVED_FEATURES) if present[word] < 1]
    train_i = set(int(v) for v in train["verse_i"].to_numpy())
    rows = tokens[tokens["verse_i"].isin(train_i) & tokens["pos"].isin(CONTENT_POS)]
    rows = rows[rows["lemma_fix"].str.fullmatch(r"[a-z]{3,}", na=False)]
    rows = rows[~rows["lemma_fix"].isin(STOP | set(chosen))]
    counts = rows.groupby("lemma_fix")["verse_i"].nunique()
    keep = {word for word, n in counts.items() if CONTEXT_MIN <= int(n) <= CONTEXT_MAX}
    verse_map = {}
    kept = rows[rows["lemma_fix"].isin(keep)]
    for lemma, verse_i in zip(kept["lemma_fix"], kept["verse_i"].to_numpy()):
        verse_map.setdefault(lemma, set()).add(int(verse_i))
    prayer_yes = set(int(v) for v in train.loc[train["prayer_label"] == 1, "verse_i"].to_numpy())
    prayer_no = set(int(v) for v in train.loc[train["prayer_label"] == 0, "verse_i"].to_numpy())
    sin_yes = set(int(v) for v in train.loc[train["sin_label"] == 1, "verse_i"].to_numpy())
    sin_no = set(int(v) for v in train.loc[train["sin_label"] == 0, "verse_i"].to_numpy())
    n_py, n_pn = max(len(prayer_yes), 1), max(len(prayer_no), 1)
    n_sy, n_sn = max(len(sin_yes), 1), max(len(sin_no), 1)
    scored = []
    for lemma, verses in verse_map.items():
        gap_p = abs(len(verses & prayer_yes) / n_py - len(verses & prayer_no) / n_pn)
        gap_s = abs(len(verses & sin_yes) / n_sy - len(verses & sin_no) / n_sn)
        scored.append((max(gap_p, gap_s), lemma))
    scored.sort(key=lambda item: (-item[0], item[1]))
    room = min(N_CONTEXT, max(0, k - len(chosen)))
    chosen.extend(lemma for _gap, lemma in scored[:room])
    if len(chosen) < 8:
        raise RuntimeError(f"only {len(chosen)} train features passed the filter")
    if len(chosen) > k:
        raise RuntimeError(f"{len(chosen)} features exceeds the cap of {k}")
    return chosen, absent


@app.function
def design_matrix(frame, flags, lemmas):
    matrix = np.zeros((len(frame), len(lemmas)), dtype=np.float64)
    lookup = {lemma: i for i, lemma in enumerate(lemmas)}
    for row, verse_i in enumerate(frame["verse_i"].to_numpy()):
        for lemma in flags.get(int(verse_i), ()):
            col = lookup.get(lemma)
            if col is not None:
                matrix[row, col] = 1.0
    return matrix


@app.function
def take_sample(frame, n, seed):
    rng = np.random.default_rng(seed)
    pos = frame[(frame["prayer_label"] == 1) | (frame["sin_label"] == 1)]
    neg = frame[(frame["prayer_label"] == 0) & (frame["sin_label"] == 0)]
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
def uncovered_positives(frame, label, keys, flags):
    missing = []
    n_pos = 0
    for verse_i, osis, y in zip(frame["verse_i"].to_numpy(), frame["osisRef"], frame[label].to_numpy()):
        if int(y) != 1:
            continue
        n_pos += 1
        if not (flags.get(int(verse_i), ()) & keys):
            missing.append(str(osis))
    return {"n_positive": n_pos, "n_uncovered": len(missing), "examples": missing[:6]}


@app.function
def above_cut(scores, cut):
    # ponytail: cutoff is often an exact micrograd score; 1e-6 keeps the twin on the same side of it.
    return np.asarray(scores) >= (float(cut) - 1e-6)


@app.function
def miss_line(label, fn, gap):
    uncovered = gap["n_uncovered"]
    examples = ", ".join(gap["examples"]) if gap["examples"] else "none"
    if uncovered == 0:
        if fn == 0:
            return f"micrograd marks every Acts {label} verse the teacher marked."
        return (
            f"micrograd misses {fn} Acts {label} verses. Each of those verses has a selected trigger "
            "that still scored under Joshua's cutoff."
        )
    if fn == uncovered:
        return (
            f"micrograd misses {fn} Acts {label} verses, and each of them has no selected trigger feature. "
            f"Examples: {examples}."
        )
    if fn > uncovered:
        rest = fn - uncovered
        return (
            f"micrograd misses {fn} Acts {label} verses. {uncovered} of the {gap['n_positive']} "
            f"positive verses have no selected trigger (examples: {examples}). "
            f"The other {rest} contain a trigger that still scored under Joshua's cutoff."
        )
    recovered = uncovered - fn
    return (
        f"micrograd misses {fn} Acts {label} verses. {uncovered} positive verses have no selected trigger "
        f"(examples: {examples}). Other inputs marked {recovered} of those."
    )


@app.function
def label_matrix(frame):
    return np.column_stack(
        [frame["prayer_label"].to_numpy(dtype=np.float64), frame["sin_label"].to_numpy(dtype=np.float64)]
    )


@app.function
def fit_models(meas, flags, lemmas, nave_gold, absent):
    train = meas[meas["book"].isin(TRAIN_BOOKS)].reset_index(drop=True)
    tune = meas[meas["book"] == TUNE_BOOK].reset_index(drop=True)
    test = meas[meas["book"] == TEST_BOOK].reset_index(drop=True)
    sample = take_sample(train, TRAIN_CAP, SEED)
    train_x = design_matrix(sample, flags, lemmas)
    tune_x = design_matrix(tune, flags, lemmas)
    test_x = design_matrix(test, flags, lemmas)
    train_y = label_matrix(sample)
    tune_y = label_matrix(tune)
    test_y = label_matrix(test)
    best = None
    for lr in LRS:
        init, hist, snaps = train_micrograd(train_x, train_y, tune_x, tune_y, HIDDEN, lr, EPOCHS, SEED)
        for row, snap in zip(hist, snaps):
            if not np.isfinite(row["train_loss"]) or row["train_loss"] > 2:
                continue
            rank = (row["tune_f1"], -row["tune_loss"])
            if best is None or rank > best["rank"]:
                best = {
                    "rank": rank,
                    "lr": lr,
                    "epoch": row["epoch"],
                    "tune_f1": row["tune_f1"],
                    "thresholds": (row["t_prayer"], row["t_sin"]),
                    "init": init,
                    "hist": hist,
                    "snap": snap,
                }
    if best is None:
        raise RuntimeError("every micrograd run diverged")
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
                "epoch": mg["epoch"],
                "micrograd_train": mg["train_loss"],
                "micrograd_tune": mg["tune_loss"],
                "pytorch_train": pt["train_loss"],
                "pytorch_tune": pt["tune_loss"],
                "abs_diff": gap,
            }
        )
    if max_diff > 1e-4:
        raise RuntimeError(f"micrograd and torch losses diverged by {max_diff}")
    mg_test = predict_scores(best["snap"], test_x, HIDDEN)
    _net.load_state_dict(states[best["epoch"] - 1])
    with torch.no_grad():
        pt_test = _net(torch.tensor(test_x, dtype=torch.float64)).numpy()
    t_prayer, t_sin = best["thresholds"]

    def flag_on(name):
        return np.array(
            [1 if name in flags.get(int(v), ()) else 0 for v in test["verse_i"].to_numpy()],
            dtype=int,
        )

    base_p = flag_on("pray")
    base_s = flag_on("sin")
    mg_p = above_cut(mg_test[:, 0], t_prayer).astype(int)
    mg_s = above_cut(mg_test[:, 1], t_sin).astype(int)
    pt_p = above_cut(pt_test[:, 0], t_prayer).astype(int)
    pt_s = above_cut(pt_test[:, 1], t_sin).astype(int)
    acts = {
        "baseline": {"prayer": prf(test_y[:, 0], base_p), "sin": prf(test_y[:, 1], base_s)},
        "micrograd": {"prayer": prf(test_y[:, 0], mg_p), "sin": prf(test_y[:, 1], mg_s)},
        "pytorch": {"prayer": prf(test_y[:, 0], pt_p), "sin": prf(test_y[:, 1], pt_s)},
    }
    for label in ("prayer", "sin"):
        if acts["micrograd"][label]["tp"] != acts["pytorch"][label]["tp"] or acts["micrograd"][label]["fp"] != acts["pytorch"][label]["fp"]:
            raise RuntimeError(f"micrograd and PyTorch decisions differ on {label}")

    def against_nave(pred, gold_set):
        gold = test["osisRef"].isin(gold_set).to_numpy().astype(int)
        return prf(gold, np.asarray(pred).astype(int))

    acts_nave = {
        "teacher": {
            "prayer": against_nave(test["prayer_label"], nave_gold["prayer"]),
            "sin": against_nave(test["sin_label"], nave_gold["sin"]),
        },
        "baseline": {
            "prayer": against_nave(base_p, nave_gold["prayer"]),
            "sin": against_nave(base_s, nave_gold["sin"]),
        },
        "micrograd": {
            "prayer": against_nave(mg_p, nave_gold["prayer"]),
            "sin": against_nave(mg_s, nave_gold["sin"]),
        },
        "pytorch": {
            "prayer": against_nave(pt_p, nave_gold["prayer"]),
            "sin": against_nave(pt_s, nave_gold["sin"]),
        },
    }
    selected = set(lemmas)
    uncovered = {
        "prayer": uncovered_positives(test, "prayer_label", selected & PRAYER_KEYS, flags),
        "sin": uncovered_positives(
            test, "sin_label", selected & (SIN_KEYS | SIN_GOD_VERBS | SIN_LEMMAS), flags
        ),
    }
    w1, _b1, w2, _b2 = unpack(best["snap"], len(lemmas), HIDDEN, 2)
    push = {
        "prayer": np.abs(w2[0]) @ np.abs(w1),
        "sin": np.abs(w2[1]) @ np.abs(w1),
    }
    importance = {}
    for label, scores in push.items():
        order = np.argsort(-scores)
        importance[label] = [(lemmas[i], float(scores[i])) for i in order[:5]]
    return {
        "lemmas": lemmas,
        "train_available": int(len(train)),
        "train_used": int(len(sample)),
        "train_pos": int(((sample.prayer_label == 1) | (sample.sin_label == 1)).sum()),
        "train_pos_unique": int(((train.prayer_label == 1) | (train.sin_label == 1)).sum()),
        "lr": best["lr"],
        "epoch": best["epoch"],
        "tune_f1": best["tune_f1"],
        "thresholds": {"prayer": t_prayer, "sin": t_sin},
        "max_diff": max_diff,
        "loss_table": pd.DataFrame(rows),
        "acts": acts,
        "acts_nave": acts_nave,
        "uncovered": uncovered,
        "absent_triggers": absent,
        "importance": importance,
    }


@app.function
def book_groups():
    table = pd.read_csv(DATA_DIR / "theographic" / "Books.csv", encoding="utf-8-sig")
    grouped = {name: [] for name in GROUP_ORDER}
    for row in table.itertuples(index=False):
        grouped[DIV_GROUP[row.bookDiv]].append(row.osisName)
    return [(name, grouped[name]) for name in GROUP_ORDER]


@app.function
def top_lemmas(tokens, books, k=40):
    sub = tokens[tokens["book"].isin(books) & tokens["pos"].isin(CONTENT_POS)]
    sub = sub[sub["lemma_fix"].str.fullmatch(r"[a-z]{3,}", na=False)]
    sub = sub[~sub["lemma_fix"].isin(STOP)]
    counts = sub["lemma_fix"].value_counts().head(k)
    return {lemma: int(n) for lemma, n in counts.items()}


@app.function
def cloud_frame(title, freqs):
    cloud = WordCloud(
        width=720,
        height=400,
        background_color="#f7f4ee",
        colormap="Dark2",
        prefer_horizontal=0.9,
        collocations=False,
        max_words=40,
        random_state=SEED,
    )
    image = cloud.generate_from_frequencies(freqs or {title: 1}).to_image().convert("RGB")
    ImageDraw.Draw(image).text((12, 8), title, fill="#1f4b6e")
    return image


@app.function
def measures_frame(title, values, ymax):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=80)
    fig.patch.set_facecolor("#f7f4ee")
    ax.set_facecolor("#f7f4ee")
    ax.bar(MEASURE_NAMES, values, color=MEASURE_COLORS)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("per 100 verses")
    ax.set_title(title)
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
        imageio.mimsave(path, [np.asarray(im.convert("RGB")) for im in frames], duration=450, loop=0)

    dump(images)
    with Image.open(path) as saved:
        n_frames = getattr(saved, "n_frames", 1)
    if n_frames < 2:
        raise RuntimeError(f"{path.name} has {n_frames} frames")
    if path.stat().st_size > 14_000_000:
        small = [
            im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.Resampling.LANCZOS)
            for im in images
        ]
        dump(small)
    return path.stat().st_size


@app.function
def measures_figure(windows):
    cols = ["god_s", "prayer_s", "sin_s"]
    ymax = max(float(windows[cols].to_numpy().max()) * 1.25, 1.0)

    def bars(i):
        vals = [float(windows.loc[i, col]) for col in cols]
        return go.Bar(
            x=MEASURE_NAMES,
            y=vals,
            marker_color=MEASURE_COLORS,
            text=[f"{v:.1f}" for v in vals],
            textposition="outside",
        )

    frames = [
        go.Frame(data=[bars(i)], name=str(i))
        for i in range(len(windows))
    ]
    steps = [
        {
            "method": "animate",
            "label": windows.loc[i, "label"],
            "args": [[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}],
        }
        for i in range(len(windows))
    ]
    fig = go.Figure(
        data=[bars(0)],
        frames=frames,
        layout=go.Layout(
            template="none",
            title="God, prayer, and sin across the story",
            yaxis={"title": "per 100 verses, rolling", "range": [0, ymax]},
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [None, {"frame": {"duration": 200, "redraw": True}, "fromcurrent": True}],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                        },
                    ],
                }
            ],
            sliders=[{"steps": steps}],
        ),
    )
    return fig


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
def round_metrics(rows):
    frame = pd.DataFrame(rows)
    for col in ("precision", "recall", "f1", "accuracy"):
        frame[col] = frame[col].map(lambda v: round(float(v), 3))
    return frame


@app.function
def toy_token(i, text, lemma, pos, tag, dep, head):
    return {
        "token_index": i,
        "text": text,
        "lemma": lemma,
        "lemma_fix": archaic_lemma(text, lemma),
        "pos": pos,
        "tag": tag,
        "dep": dep,
        "head_index": head,
    }


@app.function
def check_archaic():
    pairs = {
        ("forsook", "forsook"): "forsake",
        ("spake", "spake"): "speak",
        ("saith", "saith"): "say",
        ("hath", "hath"): "have",
        ("doth", "doth"): "do",
        ("prayeth", "prayeth"): "pray",
        ("prayedst", "prayedst"): "pray",
        ("sinneth", "sinneth"): "sin",
        ("sinned", "sin"): "sin",
        ("sinned", "sinned"): "sin",
        ("priest", "priest"): "priest",
        ("teeth", "tooth"): "tooth",
        ("cometh", "cometh"): "come",
        ("maketh", "maketh"): "make",
    }
    for (text, lemma), want in pairs.items():
        got = archaic_lemma(text, lemma)
        if got != want:
            raise AssertionError(f"archaic_lemma({text}, {lemma}) = {got}, want {want}")


@app.function
def check_rules():
    frag = [
        toy_token(0, "they", "they", "PRON", "PRP", "nsubj", 1),
        toy_token(1, "tempted", "tempt", "VERB", "VBD", "ROOT", 1),
        toy_token(2, "and", "and", "CCONJ", "CC", "cc", 1),
        toy_token(3, "provoked", "provoke", "VERB", "VBD", "conj", 1),
        toy_token(4, "the", "the", "DET", "DT", "det", 7),
        toy_token(5, "most", "most", "ADV", "RBS", "advmod", 6),
        toy_token(6, "high", "high", "ADJ", "JJ", "amod", 7),
        toy_token(7, "God", "God", "PROPN", "NNP", "dobj", 3),
        toy_token(8, "and", "and", "CCONJ", "CC", "cc", 1),
        toy_token(9, "kept", "keep", "VERB", "VBD", "conj", 1),
        toy_token(10, "not", "not", "PART", "RB", "neg", 12),
        toy_token(11, "his", "his", "PRON", "PRP$", "poss", 12),
        toy_token(12, "testimonies", "testimony", "NOUN", "NNS", "dobj", 9),
    ]
    subjects = inherited_subjects(frag)
    if subjects.get(3) != 0:
        raise AssertionError("provoked did not inherit they")
    if 9 not in negated_verb_ids(frag):
        raise AssertionError("kept not was not negated")
    god, prayer, sin = label_counts(frag)
    if god < 2 or prayer != 0 or sin != 1:
        raise AssertionError(f"Ps fragment labels {god, prayer, sin}")
    cried_god = [
        toy_token(0, "cried", "cry", "VERB", "VBD", "ROOT", 0),
        toy_token(1, "unto", "unto", "ADP", "IN", "prep", 0),
        toy_token(2, "the", "the", "DET", "DT", "det", 3),
        toy_token(3, "LORD", "LORD", "PROPN", "NNP", "pobj", 1),
    ]
    cried_moses = [
        toy_token(0, "cried", "cry", "VERB", "VBD", "ROOT", 0),
        toy_token(1, "unto", "unto", "ADP", "IN", "prep", 0),
        toy_token(2, "Moses", "Moses", "PROPN", "NNP", "pobj", 1),
    ]
    if not verse_is_prayer(cried_god) or verse_is_prayer(cried_moses):
        raise AssertionError("cry/call direction rule failed")
    hosts = [
        toy_token(0, "the", "the", "DET", "DT", "det", 1),
        toy_token(1, "LORD", "LORD", "PROPN", "NNP", "ROOT", 1),
        toy_token(2, "of", "of", "ADP", "IN", "prep", 1),
        toy_token(3, "hosts", "host", "NOUN", "NNS", "pobj", 2),
    ]
    if count_god_refs(hosts) != 1:
        raise AssertionError("LORD of hosts should be one reference")
    gods = [toy_token(0, "other", "other", "ADJ", "JJ", "amod", 1), toy_token(1, "gods", "god", "NOUN", "NNS", "ROOT", 1)]
    lord = [toy_token(0, "my", "my", "PRON", "PRP$", "poss", 1), toy_token(1, "lord", "lord", "NOUN", "NN", "ROOT", 1)]
    father = [toy_token(0, "our", "our", "PRON", "PRP$", "poss", 1), toy_token(1, "Father", "Father", "PROPN", "NNP", "ROOT", 1)]
    if count_god_refs(gods) != 0 or count_god_refs(lord) != 0 or count_god_refs(father) != 1:
        raise AssertionError("God-name orthography rule failed")


@app.function
def check_nave():
    by_verse = {("Exod", 6, v): f"Exod.6.{v}" for v in range(16, 21)}
    by_verse[("Josh", 21, 4)] = "Josh.21.4"
    by_verse[("Josh", 21, 10)] = "Josh.21.10"
    by_verse[("Ps", 5, 3)] = "Ps.5.3"
    by_verse[("Ps", 88, 13)] = "Ps.88.13"
    by_verse[("Song", 2, 15)] = "Song.2.15"
    by_chap = {}
    for (book, chapter, _verse), osis in by_verse.items():
        by_chap.setdefault((book, chapter), []).append(osis)
    by_chap[("Rom", 2)] = ["Rom.2.1", "Rom.2.2"]
    got = refs_to_osis("EXO 6:16-20; JOS 21:4,10", by_verse, by_chap)
    want = {f"Exod.6.{v}" for v in range(16, 21)} | {"Josh.21.4", "Josh.21.10"}
    if got != want:
        raise AssertionError(f"nave ranges {got}")
    got = refs_to_osis("PSA 5:3; 88:13", by_verse, by_chap)
    if got != {"Ps.5.3", "Ps.88.13"}:
        raise AssertionError(f"nave continuation {got}")
    if refs_to_osis("so 2:15", by_verse, by_chap):
        raise AssertionError("lowercase so should not be Song")
    if refs_to_osis("So 2:15", by_verse, by_chap) != {"Song.2.15"}:
        raise AssertionError("So should be Song")
    if set(refs_to_osis("ROM 2", by_verse, by_chap)) != {"Rom.2.1", "Rom.2.2"}:
        raise AssertionError("whole chapter ref failed")


@app.function
def check_twin():
    random.seed(1)
    model = MLP(2, [2, 2])
    for param in model.parameters():
        param.data *= INIT_SCALE
    init = [p.data for p in model.parameters()]
    matrix = np.array([[0.5, -0.25], [1.0, 0.0]])
    mg = predict_scores(init, matrix, 2)
    net = build_torch(init, 2, 2)
    with torch.no_grad():
        pt = net(torch.tensor(matrix, dtype=torch.float64)).numpy()
    if not np.allclose(mg, pt, atol=1e-8):
        raise AssertionError(f"init forward mismatch {mg} {pt}")
    labels = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    small = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    _init, hist, _snaps = train_micrograd(small, labels, small, labels, 2, 0.1, 2, 0)
    _net, thist, _states = train_torch(_init, small, labels, small, labels, 2, 0.1, 2)
    gap = abs(hist[0]["train_loss"] - thist[0]["train_loss"])
    if gap > 1e-6:
        raise AssertionError(f"twin loss gap {gap}")


@app.function
def check_basics():
    check_archaic()
    check_rules()
    check_nave()
    check_twin()


@app.function
def assert_demos(tokens, meas):
    ps = tokens_of(tokens, "Ps.78.56")
    subjects = inherited_subjects(ps)
    by_i = {t["token_index"]: t for t in ps}
    provoked = [t for t in ps if t["text"].lower() == "provoked"]
    kept = [t for t in ps if t["text"].lower() == "kept"]
    if not provoked or subjects.get(provoked[0]["token_index"]) is None:
        raise AssertionError("Ps.78.56: provoked has no inherited subject")
    if by_i[subjects[provoked[0]["token_index"]]]["text"].lower() != "they":
        raise AssertionError("Ps.78.56: provoked should inherit they")
    if not kept or kept[0]["token_index"] not in negated_verb_ids(ps):
        raise AssertionError("Ps.78.56: kept not was not negated")
    row = meas.loc[meas["osisRef"] == "Ps.78.56"].iloc[0]
    if int(row.sin_label) != 1 or int(row.god_refs) < 1:
        raise AssertionError(f"Ps.78.56 labels god={row.god_refs} sin={row.sin_label}")
    left = tokens_of(tokens, "Deut.32.15")
    if not any(t["text"].lower() == "forsook" and t["lemma_fix"] == "forsake" for t in left):
        raise AssertionError("Deut.32.15: forsook did not become forsake")
    if int(meas.loc[meas["osisRef"] == "Deut.32.15", "sin_label"].iloc[0]) != 1:
        raise AssertionError("Deut.32.15 should be a sin verse")
    for osis in ("Num.11.2", "Exod.8.12"):
        if int(meas.loc[meas["osisRef"] == osis, "prayer_label"].iloc[0]) != 1:
            raise AssertionError(f"{osis} should be a prayer verse")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
# Concordance, and three measures that rise and fall

This notebook reads the King James Version one verse at a time, in the order the books are usually printed. A verse id looks like `Gen.1.1`. There are 31,102 verses.

spaCy (the `en_core_web_lg` model) splits each verse into words and records a dictionary form, a part of speech, and a grammar link to another word. Those grammar links are the teacher. They mark three things: references to God, prayer, and sin. A tiny network then tries to copy the teacher's prayer and sin marks. Its inputs are the teacher's own trigger words after the King James spelling fix, plus three flags built from the same grammar repairs. Nave's Topical Bible is a separate, older index used as a check. The network is trained on the spaCy marks. If the verse text or Nave's file is missing, the notebook downloads the datasets into `data/` from the official sources.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
## The cached grammar pass

The slow step is in `scripts/parse_spacy.py`. It runs spaCy over every verse once and writes `data/cache/spacy_tokens.parquet`. The notebook loads that file. Set `RECOMPUTE_SPACY=1` to build it again. The script will not start while the place-name job is still running.

What is stored for each word: the verse id, the word's position, the word itself, spaCy's dictionary form, the part of speech, the fine tag, the grammar link (`dep`), and the position of the word it hangs from (`head_index`). Fixes for King James spelling are applied later, so this file still shows what spaCy said on its own.
        """
    )
    return


@app.cell
def _():
    check_basics()
    started = time.time()
    verses = load_verses()
    tokens = load_tokens()
    tokens["lemma_fix"] = [
        archaic_lemma(_text, _lemma) for _text, _lemma in zip(tokens["text"], tokens["lemma"])
    ]
    tokens = tokens.merge(verses[["osisRef", "book", "verse_i"]], on="osisRef", how="left")
    if tokens["verse_i"].isna().any():
        raise RuntimeError("spaCy cache has a verse id that is not in Verses.csv")
    tokens["verse_i"] = tokens["verse_i"].astype(int)
    print(f"tokens {len(tokens):,} verses {tokens['osisRef'].nunique():,}", flush=True)
    return (started, tokens, verses)


@app.cell
def _(mo, tokens):
    sample = tokens.loc[tokens["osisRef"] == "Gen.1.1", ["token_index", "text", "lemma", "pos", "dep", "head_index"]]
    mo.md(
        f"""
## What one verse looks like

Genesis 1:1 is {int((tokens.osisRef == 'Gen.1.1').sum())} words in the cache. `lemma` is spaCy's dictionary form before the King James fixes. `dep` is the grammar link, and `head_index` is the word it attaches to.
        """
    )
    return (sample,)


@app.cell
def _(sample):
    sample
    return


@app.cell
def _(mo):
    mo.md(
        """
## King James fixes

spaCy learned modern English. Three small repairs run on top of it. Each one is a named function, and the checks at the start of this notebook already ran them on made-up copies of the hard verses. The table below is the same functions on the real verses.

**Archaic dictionary forms.** A lookup list maps the words spaCy leaves alone: forsook to forsake, spake to speak, saith to say, hath to have, doth to do. Endings spaCy does not strip are handled too: prayeth and prayedst become pray, sinneth and sinned become sin. Ordinary words that merely end in those letters, such as priest and teeth, are left alone. If spaCy already produced a real dictionary form, that form is kept.

**Joined verbs.** When two verbs are joined by "and", spaCy marks the second as `conj` and often gives the subject only to the first. `inherited_subjects` copies that subject along the chain. In Psalm 78:56, "provoked" and "kept" both inherit "they" from "tempted".

**Negation.** A verb is negated when "not" is its own child, when the next word is "not", or when "not" was attached to the verb's object instead. King James often says "kept not" rather than "did not keep", and spaCy hangs "not" on the noun. Negated "keep" and negated "hearken" count as disobedience.
        """
    )
    return


@app.cell
def _(tokens, verses):
    measures, flag_index = build_measures(verses, tokens)
    assert_demos(tokens, measures)
    _demo_rows = []
    _verb_rows = []
    for _osis in DEMO_VERSES:
        _toks = tokens_of(tokens, _osis)
        _text = verses.loc[verses["osisRef"] == _osis, "verseText"].iloc[0]
        _flagged = measures.loc[measures["osisRef"] == _osis].iloc[0]
        _demo_rows.append(
            {
                "osisRef": _osis,
                "god_refs": int(_flagged.god_refs),
                "prayer": int(_flagged.prayer_label),
                "sin": int(_flagged.sin_label),
                "what changed": rule_notes(_toks),
                "verse": _text,
            }
        )
        _detail = []
        _subjects = inherited_subjects(_toks)
        _negated = negated_verb_ids(_toks)
        _by_i = {t["token_index"]: t for t in _toks}
        for _token in _toks:
            if not is_verb(_token) and _token["text"].lower() != "not":
                continue
            _sid = _subjects.get(_token["token_index"])
            _detail.append(
                {
                    "osisRef": _osis,
                    "token": _token["text"],
                    "lemma": _token["lemma"],
                    "lemma_fix": _token["lemma_fix"],
                    "dep": _token["dep"],
                    "subject": _by_i[_sid]["text"] if _sid is not None else "",
                    "negated": _token["token_index"] in _negated,
                }
            )
        _verb_rows.extend(_detail)
    demo = pd.DataFrame(_demo_rows)
    verbs = pd.DataFrame(_verb_rows)
    print(demo[["osisRef", "god_refs", "prayer", "sin"]].to_string(index=False), flush=True)
    return (demo, flag_index, measures, verbs)


@app.cell
def _(demo):
    demo
    return


@app.cell
def _(verbs):
    verbs
    return


@app.cell
def _(mo):
    mo.md(
        """
## A concordance

After the spelling fix, a concordance is the list of verses where a dictionary form appears, with how many times it appears in that verse. `concordance("pray")` is that list. pray, sin, and forsake are the three examples. forsake includes forsook, because the fix already ran.
        """
    )
    return


@app.cell
def _(tokens):
    index = build_concordance(tokens)
    show = {}
    totals = {}
    for _lemma in ("pray", "sin", "forsake"):
        _table = concordance(_lemma, index)
        show[_lemma] = _table.head(12)
        totals[_lemma] = (int(_table["n"].sum()) if len(_table) else 0, len(_table))
        if totals[_lemma][1] < 1:
            raise RuntimeError(f"concordance for {_lemma} is empty")
    return (index, show, totals)


@app.cell
def _(mo, totals):
    _pray_n, _pray_v = totals["pray"]
    _sin_n, _sin_v = totals["sin"]
    _for_n, _for_v = totals["forsake"]
    mo.md(
        f"""
## pray, sin, forsake

**pray** occurs {_pray_n} times in {_pray_v} verses. **sin** occurs {_sin_n} times in {_sin_v} verses. **forsake** occurs {_for_n} times in {_for_v} verses. The tables show the first verses in story order, not every hit.
        """
    )
    return


@app.cell
def _(show):
    show["pray"]
    return


@app.cell
def _(show):
    show["sin"]
    return


@app.cell
def _(show):
    show["forsake"]
    return


@app.cell
def _(mo):
    mo.md(
        """
## References to God, prayer, and sin

Each verse gets three teacher labels. `god_refs` is a count. `prayer_label` and `sin_label` are yes or no.

**God.** A spaCy Matcher looks for the longest non-overlapping name. `LORD` is the King James way of writing the divine name, so every all-caps LORD counts, and `LORD of hosts` counts once rather than twice. `God` counts; `gods` does not, because that is other gods. `Lord` with a capital L counts; lowercase `lord` does not, because "my lord" is usually a person. `the Almighty`, `the most High` (either capitalisation), and `the Holy One` count. `Father` counts only when the word itself is capitalised. That is the King James habit for God as Father. Lowercase father is a human parent. Limits: stacked titles can still add up (`LORD God` is two), and the rule trusts spelling, not a theological reading of the sentence.

**Prayer.** The verbs pray, supplicate, and intercede count, and so do the nouns prayer and supplication. cry and call count only when they are aimed at God with unto, upon, to, or on, including "call upon the name of the LORD". "cried unto Moses" does not count. If the grammar link misses the preposition, the next few words are checked and the scan stops at the next verb.

**Sin.** The words sin, iniquity, transgression, wickedness, rebel, rebellion, and disobey count wherever they appear. forsake, provoke, and tempt count only when God is the object (forsook God, provoked the LORD). "kept not" and "hearkened not" count because those verbs are negated. A verse about forgiving sin is still marked, because the topic is present. The list is a reading rule, not a doctrine of what sin is.
        """
    )
    return


@app.cell
def _(measures, mo):
    _n_prayer = int(measures["prayer_label"].sum())
    _n_sin = int(measures["sin_label"].sum())
    _n_god = int((measures["god_refs"] > 0).sum())
    mo.md(
        f"""
## How often the labels fire

{_n_god:,} verses name God at least once ({int(measures['god_refs'].sum()):,} names in all). {_n_prayer:,} verses are marked as prayer. {_n_sin:,} verses are marked as sin. Counts below are also turned into a rate per 100 verses, so a short chapter can be compared with a long one. Ten hits in a twenty-verse chapter is 50 per 100 verses.
        """
    )
    return


@app.cell
def _(measures):
    chapters = chapter_table(measures)
    books = book_summary(chapters)
    chapter_head = chapters[
        ["book", "chapter", "n_verses", "god_refs", "god_per_100", "prayer_n", "prayer_per_100", "sin_n", "sin_per_100"]
    ].head(12)
    chapter_head = chapter_head.copy()
    for _col in ("god_per_100", "prayer_per_100", "sin_per_100"):
        chapter_head[_col] = chapter_head[_col].round(2)
    return (books, chapter_head, chapters)


@app.cell
def _(chapter_head):
    chapter_head
    return


@app.cell
def _(books):
    books
    return


@app.cell
def _(mo):
    mo.md(
        """
## Checking the labels against Nave's Topical Bible

Nave's is a topical index from 1897. An editor filed verses under headings. It is not a complete list of every verse about prayer or sin, and it was not built to match these rules. Precision, recall, and a plain agreement rate are still worth computing, with that limit stated up front.

Prayer headings used here: PRAYER, LORD'S PRAYER, PRAYERFULNESS, and INTERCESSION. PRAYERLESSNESS is left out because it is the absence of prayer. Sin headings: SIN, UNPARDONABLE SIN, POPULAR SINS, and SINNER. SINAI, SIN MONEY, and SINLESSNESS are different topics and are left out.

A reference like `EXO 6:16-20; JOS 21:4,10; PSA 5:3; 88:13` becomes verse ids. A chapter with no verse numbers means the whole chapter. The agreement rate counts verses where both sides say yes or both say no. It looks high because most verses are on neither list.
        """
    )
    return


@app.cell
def _(measures, verses):
    _naves = pd.read_csv(DATA_DIR / "naves" / "NavesTopicalDictionary.csv")
    _by_verse, _by_chap = verse_indexes(verses)
    _prayer_gold = nave_gold(_naves, PRAYER_SUBJECTS, _by_verse, _by_chap)
    _sin_gold = nave_gold(_naves, SIN_SUBJECTS, _by_verse, _by_chap)
    _prayer_pred = set(measures.loc[measures["prayer_label"] == 1, "osisRef"])
    _sin_pred = set(measures.loc[measures["sin_label"] == 1, "osisRef"])
    nave_rows = [
        {"label": "prayer", **set_scores(_prayer_pred, _prayer_gold, len(measures))},
        {"label": "sin", **set_scores(_sin_pred, _sin_gold, len(measures))},
    ]
    nave_table = pd.DataFrame(nave_rows)
    for _col in ("precision", "recall", "f1", "agreement"):
        nave_table[_col] = nave_table[_col].round(3)
    print(nave_table.to_string(index=False), flush=True)
    prayer_gold = _prayer_gold
    sin_gold = _sin_gold
    return (nave_rows, nave_table, prayer_gold, sin_gold)


@app.cell
def _(nave_table):
    nave_table
    return


@app.cell
def _(mo, nave_rows):
    _prayer, _sin = nave_rows
    mo.md(
        f"""
## What the Nave comparison can and cannot say

Against Nave's prayer list the rules have precision {_prayer['precision']:.2f} and recall {_prayer['recall']:.2f} ({_prayer['tp']} verses in both, {_prayer['fp']} only in the rules, {_prayer['fn']} only in Nave). Against the sin list, precision is {_sin['precision']:.2f} and recall is {_sin['recall']:.2f} ({_sin['tp']} in both, {_sin['fp']} only in the rules, {_sin['fn']} only in Nave).

Low precision does not mean those extra verses are innocent of the topic. Nave's editor did not file every verse that uses the words. Low recall means Nave lists verses these rules miss: a prayer told in other words, or a sin named some other way. Agreement looks higher than the F1 score because the thousands of verses neither side marks count as agreement. Treat Nave as a partial index, not ground truth.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
## A small network copies the labels

The training target is the spaCy teacher's own columns, `prayer_label` and `sin_label`. The network is learning to reproduce those marks.

Each input is 1 or 0. The list is built only on Genesis and Exodus, and every lemma uses the King James fix (`lemma_fix`), the same repair the teacher uses. First come the teacher's trigger lemmas that actually occur in those two books. Three further inputs are computed from that same fix-up layer. `cry_call_unto` is cry or call aimed at God with unto, upon, to, or on. `negated_obedience` is keep or hearken with not. `directed_at_god` is forsake, provoke, or tempt aimed at God. After those, up to eight context lemmas fill out the list: content words that occur in 5 to 80 training verses and whose presence rate differs most between marked and unmarked training verses. A trigger word with no Genesis or Exodus verse is left out. Joshua is not used to choose the list. Acts is not used until the final score.

One network has two outputs, prayer and sin. The loss is the average, over verses, of the two squared errors. micrograd trains first. PyTorch then starts from micrograd's initial weights and takes the same full-batch steps at the same learning rate for the same number of epochs. Joshua picks the learning rate, the epoch, and the yes/no cutoff for each output. Acts is scored once, against the spaCy labels and, separately, against Nave's verse lists.

The baseline is a single word: the verse is prayer if it contains pray, and sin if it contains sin. The network is allowed the rest of the teacher's triggers. It is still imitating spaCy. The Nave numbers are the outside check.
        """
    )
    return


@app.cell
def _(measures, tokens, flag_index, prayer_gold, sin_gold):
    lemmas, absent_triggers = select_features(tokens, measures, flag_index)
    fitted = fit_models(
        measures,
        flag_index,
        lemmas,
        {"prayer": prayer_gold, "sin": sin_gold},
        absent_triggers,
    )
    loss_table = fitted["loss_table"]
    print(
        f"lemmas {lemmas} absent {absent_triggers} lr {fitted['lr']} epoch {fitted['epoch']} "
        f"max_diff {fitted['max_diff']:.3e} train {fitted['train_used']}/{fitted['train_available']}",
        flush=True,
    )
    return (fitted, lemmas, loss_table)


@app.cell
def _(loss_table):
    loss_fig, _ax = plt.subplots(figsize=(6.8, 3.8))
    _ax.plot(loss_table["epoch"], loss_table["micrograd_train"], label="micrograd train")
    _ax.plot(loss_table["epoch"], loss_table["micrograd_tune"], label="micrograd tune (Joshua)")
    _ax.plot(loss_table["epoch"], loss_table["pytorch_train"], linestyle="--", label="PyTorch train")
    _ax.plot(loss_table["epoch"], loss_table["pytorch_tune"], linestyle="--", label="PyTorch tune (Joshua)")
    _ax.set_xlabel("Epoch")
    _ax.set_ylabel("Mean squared error")
    _ax.set_title("Same network, two libraries")
    _ax.legend()
    loss_fig.tight_layout()
    loss_fig
    return (loss_fig,)


@app.cell
def _(fitted, loss_table, mo):
    shown = loss_table.copy()
    for _col in ("micrograd_train", "pytorch_train", "micrograd_tune", "pytorch_tune", "abs_diff"):
        shown[_col] = shown[_col].map(lambda _v: f"{_v:.6f}")
    mo.md(
        f"""
## Loss comparison

The lines are training loss and Joshua loss for both libraries. The largest absolute gap between micrograd and PyTorch, on either curve, is **{fitted['max_diff']:.3e}**. Joshua chose learning rate **{fitted['lr']}** and epoch **{fitted['epoch']}** (mean F1 on Joshua {fitted['tune_f1']:.3f}). Training used **{fitted['train_used']}** rows from **{fitted['train_available']}** Genesis and Exodus verses. **{fitted['train_pos_unique']}** of those verses are marked prayer or sin. The marked half of the sample repeats those verses until it matches the unmarked half (**{fitted['train_pos']}** marked rows). The target of every row is the spaCy teacher's `prayer_label` and `sin_label`.
        """
    )
    return (shown,)


@app.cell
def _(shown):
    shown
    return


@app.cell
def _(fitted):
    _metric_rows = []
    for _model in ("baseline", "micrograd", "pytorch"):
        for _label in ("prayer", "sin"):
            _metric_rows.append({"model": _model, "label": _label, **fitted["acts"][_model][_label]})
    metric_table = round_metrics(_metric_rows)
    return (metric_table,)


@app.cell
def _(fitted, lemmas, mo):
    _pray_words = ", ".join(f"{_word} ({_score:.2f})" for _word, _score in fitted["importance"]["prayer"][:3])
    _sin_words = ", ".join(f"{_word} ({_score:.2f})" for _word, _score in fitted["importance"]["sin"][:3])
    _cuts = fitted["thresholds"]
    _mg = fitted["acts"]["micrograd"]
    _base = fitted["acts"]["baseline"]
    _absent = ", ".join(fitted["absent_triggers"]) if fitted["absent_triggers"] else "none"
    mo.md(
        f"""
## Acts, scored once

The target on this table is the spaCy teacher: `prayer_label` and `sin_label`.

The inputs, chosen on Genesis and Exodus only, are: {", ".join(lemmas)}.

Trigger lemmas with no verse in those books were left out: {_absent}.

Joshua's cutoffs are {_cuts['prayer']:.2f} for prayer and {_cuts['sin']:.2f} for sin. The table below is precision, recall, F1, and accuracy on Acts for the keyword baseline, micrograd, and PyTorch, each compared with the spaCy labels.

Keyword prayer is P {_base['prayer']['precision']:.3f}, R {_base['prayer']['recall']:.3f}, F1 {_base['prayer']['f1']:.3f}. Keyword sin is P {_base['sin']['precision']:.3f}, R {_base['sin']['recall']:.3f}, F1 {_base['sin']['f1']:.3f}. micrograd prayer is P {_mg['prayer']['precision']:.3f}, R {_mg['prayer']['recall']:.3f}, F1 {_mg['prayer']['f1']:.3f}. micrograd sin is P {_mg['sin']['precision']:.3f}, R {_mg['sin']['recall']:.3f}, F1 {_mg['sin']['f1']:.3f}. PyTorch uses the same weights, so its counts match micrograd.

The largest prayer weights land on {_pray_words}. The largest sin weights land on {_sin_words}.
        """
    )
    return


@app.cell
def _(metric_table):
    metric_table
    return


@app.cell
def _(fitted):
    _nave_rows = []
    for _model in ("teacher", "baseline", "micrograd", "pytorch"):
        for _label in ("prayer", "sin"):
            _nave_rows.append({"model": _model, "label": _label, **fitted["acts_nave"][_model][_label]})
    nave_acts_table = round_metrics(_nave_rows)
    return (nave_acts_table,)


@app.cell
def _(fitted, mo):
    _teacher = fitted["acts_nave"]["teacher"]
    _base = fitted["acts_nave"]["baseline"]
    _mg = fitted["acts_nave"]["micrograd"]
    mo.md(
        f"""
## Acts against Nave's lists

Same Acts verses, scored against Nave's verse lists. The teacher row is the spaCy labels themselves. On this comparison the teacher has prayer P {_teacher['prayer']['precision']:.3f}, R {_teacher['prayer']['recall']:.3f}, F1 {_teacher['prayer']['f1']:.3f} and sin P {_teacher['sin']['precision']:.3f}, R {_teacher['sin']['recall']:.3f}, F1 {_teacher['sin']['f1']:.3f}. The keyword baseline has prayer F1 {_base['prayer']['f1']:.3f} and sin F1 {_base['sin']['f1']:.3f}. micrograd has prayer P {_mg['prayer']['precision']:.3f}, R {_mg['prayer']['recall']:.3f}, F1 {_mg['prayer']['f1']:.3f} and sin P {_mg['sin']['precision']:.3f}, R {_mg['sin']['recall']:.3f}, F1 {_mg['sin']['f1']:.3f}. PyTorch matches micrograd.
        """
    )
    return


@app.cell
def _(nave_acts_table):
    nave_acts_table
    return


@app.cell
def _(fitted, mo):
    _mg = fitted["acts"]["micrograd"]
    _gap_p = fitted["uncovered"]["prayer"]
    _gap_s = fitted["uncovered"]["sin"]
    _prayer_miss = miss_line("prayer", _mg["prayer"]["fn"], _gap_p)
    _sin_miss = miss_line("sin", _mg["sin"]["fn"], _gap_s)
    mo.md(
        f"""
## Where this falls short

micrograd is copying the spaCy teacher. The training rows are `prayer_label` and `sin_label` from those rules. A high score against the teacher means the network reproduced the rule's own words. It is a copy of the labeling procedure, read from a bag of those words.

{_prayer_miss} {_sin_miss}

Nave's agreement is a different question. Nave's is an 1897 topical index: an editor filed some verses under prayer or sin and left others out. The whole-Bible section above already treats that index as partial. On Acts, the teacher row in the Nave table is the ceiling those rules have against the index. micrograd can land near that row when it has copied the teacher, and it falls short of the teacher where a trigger was rare in Genesis and Exodus or missing there entirely. The God-name rules still trust capitals. cry and call still need a preposition the parser can see. A sin word in a verse about forgiveness is still marked. The bag has no word order beyond the three fix-up flags.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
## Words across the story

The word cloud changes by a block of books, in story order: Law, History, Poetry, Prophets, Gospels, Acts, Epistles, Revelation. Lamentations sits with Poetry because that is its section in the book table. Each frame is the most common content words in that block after the spelling fix. Function words are left out.
        """
    )
    return


@app.cell
def _(tokens):
    frames = []
    for _name, _group_books in book_groups():
        frames.append(cloud_frame(_name, top_lemmas(tokens, _group_books)))
    cloud_bytes = save_gif(frames, GIF_CLOUD)
    print(f"wordcloud gif {cloud_bytes} bytes {len(frames)} frames", flush=True)
    return (cloud_bytes, frames)


@app.cell
def _(mo):
    mo.md(
        """
## The three measures, growing and shrinking

Chapters are grouped in windows of ten, still in story order. Inside a window the three counts are turned into a rate per 100 verses. A short rolling average (three windows) keeps one loud chapter from spiking the picture. The Plotly chart animates those three bars. The GIF is the same bars, drawn with matplotlib, because a saved animation should not depend on a browser.
        """
    )
    return


@app.cell
def _(chapters):
    windows = story_windows(chapters)
    _ymax = max(float(windows[["god_s", "prayer_s", "sin_s"]].to_numpy().max()) * 1.25, 1.0)
    _bar_frames = [
        measures_frame(
            str(_row.label),
            [_row.god_s, _row.prayer_s, _row.sin_s],
            _ymax,
        )
        for _row in windows.itertuples(index=False)
    ]
    measures_bytes = save_gif(_bar_frames, GIF_MEASURES)
    measures_fig = measures_figure(windows)
    peak = {
        "God": windows.loc[windows["god_s"].idxmax(), "label"],
        "prayer": windows.loc[windows["prayer_s"].idxmax(), "label"],
        "sin": windows.loc[windows["sin_s"].idxmax(), "label"],
    }
    print(f"measures gif {measures_bytes} bytes {len(_bar_frames)} frames peaks {peak}", flush=True)
    return (measures_bytes, measures_fig, peak, windows)


@app.cell
def _(measures_fig):
    measures_fig
    return


@app.cell
def _(mo, peak):
    mo.md(
        f"""
## How to read the chart

Bar height is the smoothed rate per 100 verses, not the raw count, so a short chapter does not look quiet only because it is short. In this run the God rate is highest around **{peak['God']}**, prayer around **{peak['prayer']}**, and sin around **{peak['sin']}**. Those peaks follow the windowed rates. They are not a claim that one chapter is the most important in the story. A window that contains a psalm of praise, or a chapter of laws about offerings, will rise even if the surrounding story is about something else. The labels are the spaCy rules from above, so the chart moves when the vocabulary moves.
        """
    )
    return


@app.cell
def _(
    cloud_bytes,
    fitted,
    lemmas,
    measures,
    measures_bytes,
    nave_rows,
    started,
    tokens,
    windows,
):
    archive(MEASURES_PATH)
    measures.to_parquet(MEASURES_PATH, index=False)
    payload = {
        "spacy_model": "en_core_web_lg",
        "n_verses": int(len(measures)),
        "n_tokens": int(len(tokens)),
        "labels": {
            "verses_with_god": int((measures["god_refs"] > 0).sum()),
            "god_refs": int(measures["god_refs"].sum()),
            "prayer": int(measures["prayer_label"].sum()),
            "sin": int(measures["sin_label"].sum()),
        },
        "nave": {
            "prayer_subjects": sorted(PRAYER_SUBJECTS),
            "sin_subjects": sorted(SIN_SUBJECTS),
            "prayer": nave_rows[0],
            "sin": nave_rows[1],
            "note": "Nave's is a curated topical index, not ground truth.",
        },
        "target": "spaCy teacher labels prayer_label and sin_label",
        "features": lemmas,
        "absent_triggers": fitted["absent_triggers"],
        "feature_rule": (
            "On Genesis and Exodus only, using lemma_fix: teacher trigger lemmas that occur at least once, "
            "plus cry_call_unto, negated_obedience, and directed_at_god when they occur, "
            "plus up to 8 context lemmas with 5 to 80 training verses and the largest label-rate gap."
        ),
        "training": {
            "books": list(TRAIN_BOOKS),
            "tune_book": TUNE_BOOK,
            "test_book": TEST_BOOK,
            "target": "spaCy teacher prayer_label and sin_label",
            "rows_available": fitted["train_available"],
            "rows_used": fitted["train_used"],
            "rows_positive": fitted["train_pos"],
            "rows_positive_unique": fitted["train_pos_unique"],
            "hidden": HIDDEN,
            "lr": fitted["lr"],
            "epochs_selected": fitted["epoch"],
            "epochs_ran": EPOCHS,
            "thresholds": fitted["thresholds"],
            "joshua_mean_f1": fitted["tune_f1"],
            "seed": SEED,
            "loss": "mean over verses of the sum of squared errors on prayer and sin",
        },
        "acts": fitted["acts"],
        "acts_vs_nave": fitted["acts_nave"],
        "uncovered_acts": fitted["uncovered"],
        "loss_max_abs_diff": fitted["max_diff"],
        "loss_by_epoch": fitted["loss_table"].to_dict(orient="records"),
        "top_features": fitted["importance"],
        "gifs": {
            "wordcloud": "gifs/nb2_wordcloud.gif",
            "wordcloud_bytes": cloud_bytes,
            "measures": "gifs/nb2_measures.gif",
            "measures_bytes": measures_bytes,
            "windows": int(len(windows)),
        },
        "runtime_sec": round(time.time() - started, 1),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    archive(METRICS_PATH)
    METRICS_PATH.write_text(json.dumps(jsonable(payload), indent=2))
    print(json.dumps(jsonable(payload), indent=2), flush=True)
    return (payload,)


if __name__ == "__main__":
    app.run()
