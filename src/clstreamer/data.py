"""Dataset preparation. Labels and log metadata never enter input text."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

INTENTS = ["balance", "transactions", "transfer", "card_declined", "credit_limit",
           "lost_luggage", "book_flight", "flight_status", "book_hotel",
           "restaurant_reviews", "restaurant_reservation", "weather"]


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def grouped_split(frame, seed):
    """Partition whole groups before subsampling labels; reserve a separate test fold."""
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    rest, test = next(cv.split(frame, frame.label, frame.group))
    rest_frame = frame.iloc[rest]
    cv2 = StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1)
    train, val = next(cv2.split(rest_frame, rest_frame.label, rest_frame.group))
    result = {"train": rest_frame.iloc[train], "val": rest_frame.iloc[val], "test": frame.iloc[test]}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert set(result[a].group).isdisjoint(result[b].group)
    return result


def cap_rows(frame, count, seed):
    if len(frame) <= count:
        return frame.copy()
    idx, _ = train_test_split(np.arange(len(frame)), train_size=count,
                              stratify=frame.label, random_state=seed)
    return frame.iloc[np.sort(idx)].copy()


def http_records(path, label):
    """Retain method, URL and POST body; omit constant headers/session identifiers."""
    raw = Path(path).read_text(encoding="latin1").replace("\r\n", "\n")
    records = []
    for block in re.split(r"(?m)(?=^(?:GET|POST|PUT|DELETE|HEAD|OPTIONS) https?://)", raw):
        lines = block.strip().splitlines()
        if not lines:
            continue
        match = re.match(r"^(\w+)\s+(\S+)\s+HTTP/\S+$", lines[0])
        if not match:
            raise ValueError(f"Malformed HTTP request: {lines[0][:100]}")
        body = block.partition("\n\n")[2].strip()
        text = f"{match[1]} {match[2]}" + (f" {body}" if body else "")
        # Group decoded, casefolded exact requests across labels and source files.
        group = fingerprint(re.sub(r"\s+", " ", unquote(text).casefold()))
        records.append({"text": text, "label": label, "group": group})
    return records


def remove_conflicts(frame):
    counts = frame.groupby("group").label.nunique()
    bad = set(counts[counts > 1].index)
    return frame[~frame.group.isin(bad)].drop_duplicates("group"), len(bad)


def prepare(root, seed=42):
    root = Path(root)
    bgl = pd.read_csv(root / "bgl_2k.csv")
    log = pd.DataFrame({"text": bgl.Content, "label": (bgl.Label != "-").astype(int),
                        "group": bgl.EventTemplate})
    # Repeated text stays within its template group; do not expose template or severity to models.
    log = log.drop_duplicates(["text", "label"])
    http = pd.DataFrame(http_records(root / "csic_attack.txt", 1) +
                        http_records(root / "csic_normal.txt", 0))
    http, conflicts = remove_conflicts(http)
    datasets = {}
    for name, frame, caps in [("bgl", log, (400, 400, 1000)),
                              ("csic", http, (400, 400, 1000))]:
        parts = grouped_split(frame, seed)
        datasets[name] = {k: cap_rows(parts[k], cap, seed) for k, cap in zip(parts, caps)}
        datasets[name]["audit"] = {"rows_before_caps": len(frame), "groups": frame.group.nunique(),
                                   "conflicting_groups_removed": conflicts if name == "csic" else 0,
                                   "split": "template-disjoint" if name == "bgl" else "decoded-exact-request-disjoint"}
    source = json.loads((root / "clinc_full.json").read_text())
    parts = {}
    seen = set()
    # Give test priority when de-duplicating exact text across official partitions.
    for key in ["test", "val", "train"]:
        rows = []
        for text, label in source[key]:
            group = fingerprint(text.casefold().strip())
            if label in INTENTS and group not in seen:
                rows.append({"text": text, "label": INTENTS.index(label), "group": group})
                seen.add(group)
        frame = pd.DataFrame(rows)
        if key == "train":
            frame = frame.groupby("label", group_keys=False).sample(n=30, random_state=seed)
        parts[key] = frame
    parts["ood_val"] = pd.DataFrame([{"text": t, "label": -1, "group": fingerprint(t)}
                                    for t, _ in source["oos_val"]])
    parts["ood_test"] = pd.DataFrame([{"text": t, "label": -1, "group": fingerprint(t)}
                                     for t, _ in source["oos_test"][:300]])
    parts["audit"] = {"split": "official, exact-text-deduplicated", "intents": INTENTS,
                       "ood_note": "Original CLINC out-of-scope examples; not used to train classifier."}
    datasets["clinc"] = parts
    return datasets


def write_splits(datasets, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    audit = {}
    for name, parts in datasets.items():
        audit[name] = dict(parts["audit"])
        for split, frame in parts.items():
            if split == "audit":
                continue
            frame.to_json(dest / f"{name}_{split}.jsonl", orient="records", lines=True)
            audit[name][split] = {"n": len(frame), "classes": frame.label.value_counts().sort_index().to_dict()}
    (dest / "audit.json").write_text(json.dumps(audit, indent=2))
