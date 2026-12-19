"""Refuse a score when a test sentence appears in the training data.

The comparison is on the normalized sentence, so a change of case or punctuation
still counts as the same sentence. Both the English side and the Kinyarwanda
side are checked. A test number is reported only when this check finds no copy.

    python overlap.py --train /path/to/bitext --flores /path/to/flores-devtest.json
    python overlap.py --train /path/to/bitext --domain data/eval
    python overlap.py --train /path/to/bitext --domain data/eval --near 0.6

The FLORES file is a JSON list of {"id", "en", "kin"}. --domain reads the
data/eval/*.json files. Training files may be plain text (one sentence per
line, including Moses-style .en/.rw/.kin files), TSV, CSV, JSON, or JSONL.
TSV and CSV rows are split into columns and every column is compared on its
own, so a bitext row "english<TAB>kinyarwanda" is two sentences, not one.
Bytes that are not UTF-8 (public corpora contain stray Windows-1252 bytes)
are replaced, so one bad byte changes one sentence instead of stopping the check.
This repository does not contain the training bitext, so the check has to be
pointed at it.

--near reports, without failing, test sentences whose word 5-grams are mostly
found in the training data (a share at or above the threshold). Exact copies
fail the check; near copies are listed for a person to look at.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path


TEXT_SUFFIXES = {
    ".txt", ".tsv", ".csv", ".json", ".jsonl",
    ".en", ".rw", ".kin", ".eng_latn", ".kin_latn",
}
NGRAM = 5
csv.field_size_limit(2**31 - 1)  # Gazette and other legal rows can exceed the 128 KB default


class OverlapError(Exception):
    """The test sentences could not be compared with the training data."""


def normalize(text: str) -> str:
    """Lowercase, drop punctuation, and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).casefold()
    chars = []
    for char in text:
        if char.isalnum() or char.isspace():
            chars.append(char)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def load_domain(directory: Path) -> list[dict]:
    """The domain set as {"id", "en", "kin"} items, from data/eval/*.json."""
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if not files:
        raise OverlapError(f"no domain files (*.json) in {directory}")
    sentences = []
    for path in files:
        for item in json.loads(path.read_text(encoding="utf-8")):
            sentences.append({"id": str(item["id"]), "en": str(item["en"]).strip(), "kin": str(item["kin"]).strip()})
    return sentences


def load_flores(path: Path) -> list[dict]:
    if not path.is_file():
        raise OverlapError(f"FLORES+ file not found: {path}")
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise OverlapError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(items, list) or not items:
        raise OverlapError(f"{path} must be a non-empty JSON list")
    sentences = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or "en" not in item or "kin" not in item:
            raise OverlapError(f"{path} item {index} needs en and kin")
        english = str(item["en"]).strip()
        kinyarwanda = str(item["kin"]).strip()
        if not english or not kinyarwanda:
            raise OverlapError(f"{path} item {index} has an empty sentence")
        sentences.append({"id": str(item.get("id", index)), "en": english, "kin": kinyarwanda})
    return sentences


def _strings_in(value: object, found: list[str]) -> None:
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, list):
        for item in value:
            _strings_in(item, found)
    elif isinstance(value, dict):
        for item in value.values():
            _strings_in(item, found)


def training_sentences(path: Path) -> set[str]:
    """Normalized sentences from a training file or a directory of them."""
    if not path.exists():
        raise OverlapError(f"training path not found: {path}")
    normalized: set[str] = set()
    for line in _training_strings(path):
        key = normalize(line)
        if key:
            normalized.add(key)
    if not normalized:
        raise OverlapError(f"{path} contains no sentences")
    return normalized


def training_files(path: Path) -> list[Path]:
    if not path.exists():
        raise OverlapError(f"training path not found: {path}")
    # Hidden folders (.cache/ from download tools, .git/) hold metadata, not training text.
    files = [path] if path.is_file() else sorted(
        item for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in TEXT_SUFFIXES
        and not any(part.startswith(".") for part in item.relative_to(path).parts)
    )
    if not files:
        raise OverlapError(f"{path} has no training text files")
    return files


def _training_strings(path: Path):
    """Every sentence in the training files: one per line, or one per TSV/CSV column."""
    for file in training_files(path):
        suffix = file.suffix.lower()
        if suffix in {".json", ".jsonl"}:
            yield from _json_strings(file)
        elif suffix in {".tsv", ".csv"}:
            with file.open(encoding="utf-8", errors="replace", newline="") as handle:
                if suffix == ".tsv":
                    rows = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
                else:
                    rows = csv.reader(handle)
                for row in rows:
                    yield from row
        else:
            yield from file.read_text(encoding="utf-8", errors="replace").splitlines()


def _grams(key: str) -> set[str]:
    words = key.split()
    return {" ".join(words[i:i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def training_grams(path: Path) -> set[str]:
    grams: set[str] = set()
    for line in _training_strings(path):
        grams |= _grams(normalize(line))
    return grams


def near_copies(items: list[dict], grams: set[str], threshold: float) -> list[tuple[str, str, float]]:
    """(id, side, share) for each sentence whose word 5-grams are mostly in the training data."""
    found = []
    for item in items:
        for side in ("en", "kin"):
            own = _grams(normalize(item[side]))
            if own:
                share = sum(gram in grams for gram in own) / len(own)
                if share >= threshold:
                    found.append((item["id"], side, round(share, 2)))
    return found


def _json_strings(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    found: list[str] = []
    if path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            _strings_in(json.loads(line), found)
        return found
    _strings_in(json.loads(text), found)
    return found


def find_copies(flores: list[dict], training: set[str]) -> list[str]:
    """Return ids whose English or Kinyarwanda sentence is in the training set."""
    copied = []
    for item in flores:
        if normalize(item["en"]) in training or normalize(item["kin"]) in training:
            copied.append(item["id"])
    return copied


def report(flores: list[dict], training: set[str], label: str = "FLORES+ devtest") -> str:
    copied = find_copies(flores, training)
    if copied:
        shown = ", ".join(copied[:20])
        extra = "" if len(copied) <= 20 else f" (and {len(copied) - 20} more)"
        raise OverlapError(
            f"{len(copied)} of {len(flores)} {label} sentences are in the training data: {shown}{extra}"
        )
    return (
        f"{label} is absent from the training data: "
        f"{len(flores)} sentence pairs, {len(training)} training sentences"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that a test set is not in the training data.")
    parser.add_argument("--train", required=True, type=Path, help="training bitext file or directory")
    test = parser.add_mutually_exclusive_group(required=True)
    test.add_argument("--flores", type=Path, help="FLORES+ devtest JSON with en and kin")
    test.add_argument("--domain", type=Path, help="the domain set directory, data/eval")
    parser.add_argument("--near", type=float, metavar="SHARE",
                        help="also list sentences with at least this share of word 5-grams in training (not a failure)")
    parser.add_argument("--out", type=Path, help="write the exact and near copies found to this JSON file")
    args = parser.parse_args(argv)
    try:
        if args.flores is not None:
            items, label = load_flores(args.flores), "FLORES+ devtest"
        else:
            items, label = load_domain(args.domain), "domain set"
        near: list[tuple[str, str, float]] = []
        if args.near is not None:
            near = near_copies(items, training_grams(args.train), args.near)
            print(f"near copies (>= {args.near:.0%} of word 5-grams in training): {len(near)}")
            for sentence_id, side, share in near:
                print(f"  {sentence_id} {side} {share:.2f}")
        training = training_sentences(args.train)
        exact = find_copies(items, training)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({
                "test": label,
                "n": len(items),
                "training_files": [f.relative_to(args.train).as_posix() if args.train.is_dir() else f.name
                                   for f in training_files(args.train)],
                "training_sentences": len(training),
                "exact": exact,
                "near_threshold": args.near,
                "near": [{"id": i, "side": side, "share": share} for i, side, share in near],
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {args.out}")
        message = report(items, training, label)
    except (OverlapError, json.JSONDecodeError, csv.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
