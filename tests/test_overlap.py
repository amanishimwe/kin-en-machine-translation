"""FLORES+ sentences must not appear in the training data."""

import json
import tempfile
import unittest
from pathlib import Path

import overlap


FLORES = [
    {"id": "flores.001", "en": "The school day starts at 7:30 a.m.", "kin": "Umunsi w'ishuri utangira saa moya."},
    {"id": "flores.002", "en": "Bring your exercise book.", "kin": "Zana ikaye yawe."},
]


class OverlapTest(unittest.TestCase):
    def test_clean_training_passes(self) -> None:
        training = {"a different english sentence", "undi musomo w'ikinyarwanda"}
        self.assertEqual(overlap.find_copies(FLORES, {overlap.normalize(s) for s in training}), [])

    def test_punctuation_and_case_still_count(self) -> None:
        training = {overlap.normalize("THE SCHOOL DAY STARTS AT 7:30 A.M.")}
        copied = overlap.find_copies(FLORES, training)
        self.assertEqual(copied, ["flores.001"])

    def test_kinyarwanda_copy_counts(self) -> None:
        training = {overlap.normalize("Zana ikaye yawe!")}
        self.assertEqual(overlap.find_copies(FLORES, training), ["flores.002"])

    def test_command_fails_when_a_sentence_was_trained_on(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flores = root / "flores.json"
            train = root / "train.txt"
            flores.write_text(json.dumps(FLORES), encoding="utf-8")
            train.write_text("Bring your exercise book.\n", encoding="utf-8")
            status = overlap.main(["--train", str(train), "--flores", str(flores)])
        self.assertEqual(status, 1)

    def test_command_passes_when_nothing_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flores = root / "flores.json"
            train = root / "train.txt"
            flores.write_text(json.dumps(FLORES), encoding="utf-8")
            train.write_text("Patients should drink water.\n", encoding="utf-8")
            status = overlap.main(["--train", str(train), "--flores", str(flores)])
        self.assertEqual(status, 0)


if __name__ == "__main__":
    unittest.main()
