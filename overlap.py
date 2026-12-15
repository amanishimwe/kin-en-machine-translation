"""Refuse a FLORES+ score when a devtest sentence appears in the training data.

The comparison is on the normalized sentence, so a change of case or punctuation
still counts as the same sentence. Both the English side and the Kinyarwanda
side are checked. A FLORES+ number is reported only when this check finds no
copy.

    python overlap.py --train /path/to/bitext --flores /path/to/flores-devtest.json

The FLORES file is a JSON list of {"id", "en", "kin"}. Training files may be
plain text (one sentence per line), TSV, JSON, or JSONL. This repository does
not contain the training bitext, so the check has to be pointed at it.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path


class OverlapError(Exception):
    """The FLORES+ sentences could not be compared with the training data."""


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
    files = [path] if path.is_file() else [
        item for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in {".txt", ".tsv", ".csv", ".json", ".jsonl", ".en", ".kin"}
    ]
    if not files:
        raise OverlapError(f"{path} has no training text files")
    normalized: set[str] = set()
    for file in files:
        if file.suffix.lower() in {".json", ".jsonl"}:
            raw = _json_strings(file)
        else:
            raw = file.read_text(encoding="utf-8").splitlines()
        for line in raw:
            key = normalize(line)
            if key:
                normalized.add(key)
    if not normalized:
        raise OverlapError(f"{path} contains no sentences")
    return normalized


def _json_strings(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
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


def report(flores: list[dict], training: set[str]) -> str:
    copied = find_copies(flores, training)
    if copied:
        shown = ", ".join(copied[:20])
        extra = "" if len(copied) <= 20 else f" (and {len(copied) - 20} more)"
        raise OverlapError(
            f"{len(copied)} of {len(flores)} FLORES+ sentences are in the training data: {shown}{extra}"
        )
    return (
        f"FLORES+ devtest is absent from the training data: "
        f"{len(flores)} sentence pairs, {len(training)} training sentences"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that FLORES+ devtest is not in the training data.")
    parser.add_argument("--train", required=True, type=Path, help="training bitext file or directory")
    parser.add_argument("--flores", required=True, type=Path, help="FLORES+ devtest JSON with en and kin")
    args = parser.parse_args(argv)
    try:
        message = report(load_flores(args.flores), training_sentences(args.train))
    except (OverlapError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
