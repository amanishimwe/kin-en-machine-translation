"""Test sentences (FLORES+ or the domain set) must not appear in the training data."""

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

    def _run(self, name: str, content: str, flores=FLORES) -> int:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test = root / "flores.json"
            train = root / name
            test.write_text(json.dumps(flores), encoding="utf-8")
            train.parent.mkdir(parents=True, exist_ok=True)
            train.write_text(content, encoding="utf-8")
            return overlap.main(["--train", str(root / name.split("/")[0]), "--flores", str(test)])

    def test_tsv_bitext_columns_are_compared_one_by_one(self) -> None:
        # One line holds both sides of the pair. Each column must be compared on its own.
        content = "Bring your exercise book.\tZana ikaye yawe.\n"
        self.assertEqual(self._run("train.tsv", content), 1)

    def test_tsv_with_a_header_and_an_id_column(self) -> None:
        content = "id\tsource\ttarget\n7\tSomething else.\tZana ikaye yawe.\n"
        self.assertEqual(self._run("train.tsv", content), 1)

    def test_csv_bitext_with_quoted_commas(self) -> None:
        content = 'en,kin\n"The school day starts at 7:30 a.m.","Umunsi w\'ishuri utangira saa moya."\n'
        self.assertEqual(self._run("train.csv", content), 1)

    def test_moses_style_rw_file_is_read(self) -> None:
        # A directory holding train.en / train.rw: the .rw side must not be skipped.
        self.assertEqual(self._run("corpus/train.rw", "Zana ikaye yawe.\n"), 1)
        # A clean .rw file must be read and pass, not be skipped and reported as an error.
        self.assertEqual(self._run("corpus/train.rw", "Abarwayi bagomba kunywa amazi.\n"), 0)

    def test_non_utf8_bytes_do_not_stop_the_check(self) -> None:
        # Public corpora contain stray Windows-1252 bytes (0x92). The check must still run.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test = root / "flores.json"
            test.write_text(json.dumps(FLORES), encoding="utf-8")
            train = root / "train.tsv"
            train.write_bytes(b"It\x92s fine.\tNi byiza.\nBring your exercise book.\tZana ikaye yawe.\n")
            self.assertEqual(overlap.main(["--train", str(train), "--flores", str(test)]), 1)

    def test_out_records_exact_and_near_copies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test = root / "flores.json"
            test.write_text(json.dumps(FLORES), encoding="utf-8")
            train = root / "train.tsv"
            train.write_text("Bring your exercise book.\tSomething.\n"
                             "So the school day starts at 7:30 a.m. today.\tX.\n", encoding="utf-8")
            out = root / "found.json"
            status = overlap.main(["--train", str(train), "--flores", str(test), "--near", "0.6", "--out", str(out)])
            found = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(status, 1)
        self.assertEqual(found["exact"], ["flores.002"])
        self.assertEqual([row["id"] for row in found["near"]], ["flores.001"])
        self.assertEqual(found["n"], 2)

    def test_hidden_folders_are_not_training_data(self) -> None:
        # Download tools keep metadata in .cache/ and .git/; that is not training text.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test = root / "flores.json"
            test.write_text(json.dumps(FLORES), encoding="utf-8")
            corpus = root / "corpus"
            (corpus / ".cache").mkdir(parents=True)
            (corpus / ".cache" / "meta.json").write_text(json.dumps({"note": "Bring your exercise book."}), encoding="utf-8")
            (corpus / "train.tsv").write_text("Patients should drink water.\tAbarwayi bagomba kunywa amazi.\n", encoding="utf-8")
            self.assertEqual(overlap.main(["--train", str(corpus), "--flores", str(test)]), 0)

    def test_clean_tsv_passes(self) -> None:
        content = "Patients should drink water.\tAbarwayi bagomba kunywa amazi.\n"
        self.assertEqual(self._run("train.tsv", content), 0)

    def test_domain_set_can_be_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            eval_dir = root / "eval"
            eval_dir.mkdir()
            (eval_dir / "health.json").write_text(json.dumps([
                {"id": "health.x.001", "domain": "health", "topic": "x",
                 "en": "Drink clean water.", "kin": "Nywa amazi meza.", "kin_draft": "Nywa amazi meza."},
            ]), encoding="utf-8")
            train = root / "train.tsv"
            train.write_text("Drink clean water!\tSomething.\n", encoding="utf-8")
            self.assertEqual(overlap.main(["--train", str(train), "--domain", str(eval_dir)]), 1)
            train.write_text("Unrelated.\tSomething.\n", encoding="utf-8")
            self.assertEqual(overlap.main(["--train", str(train), "--domain", str(eval_dir)]), 0)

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
