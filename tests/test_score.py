"""Failure cases for the domain scorer. The happy path is score.py self-check."""

import json
import tempfile
import unittest
from pathlib import Path

import score


class ScorePipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.records = score.load_references()

    def test_self_check(self) -> None:
        report = score.self_check()
        self.assertIn(score.EXPECTED_SIGNATURE, report)
        self.assertIn("identity chrF++: 100.00", report)

    def test_eval_file_is_not_a_hypothesis(self) -> None:
        path = score.EVAL_DIR / "education.json"
        with self.assertRaises(score.ScoreError) as caught:
            score.load_hypotheses(path)
        self.assertIn("hyp", str(caught.exception))

    def test_partial_domain_is_rejected(self) -> None:
        hypotheses = {self.records[0]["id"]: self.records[0]["kin"]}
        with self.assertRaises(score.ScoreError) as caught:
            score.score_system(self.records, hypotheses)
        self.assertIn("health", str(caught.exception))

    def test_one_complete_domain_skips_the_full_set(self) -> None:
        education = [item for item in self.records if item["domain"] == "education"]
        hypotheses = {item["id"]: item["kin"] for item in education}
        result = score.score_system(self.records, hypotheses)
        self.assertEqual(set(result["scores"]), {"education"})
        self.assertEqual(result["scores"]["education"]["chrfpp"], 100.0)
        self.assertNotIn("all", result["scores"])

    def test_unknown_id_is_rejected(self) -> None:
        with self.assertRaises(score.ScoreError):
            score.score_system(self.records, {"missing.id": "ijambo"})

    def test_reverse_direction_uses_english_as_the_reference(self) -> None:
        hypotheses = {item["id"]: item["en"] for item in self.records}
        result = score.score_system(self.records, hypotheses, reference="en")
        self.assertEqual(result["scores"]["all"]["chrfpp"], 100.0)
        self.assertEqual(result["signature"], score.EXPECTED_SIGNATURE)

    def test_hypothesis_file_round_trip(self) -> None:
        payload = [
            {"id": item["id"], "hyp": item["kin"]}
            for item in reversed(self.records)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hyp.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = score.score_system(self.records, score.load_hypotheses(path))
        self.assertEqual(result["scores"]["all"]["n"], 1200)
        self.assertEqual(result["scores"]["all"]["chrfpp"], 100.0)
        self.assertEqual(result["signature"], score.EXPECTED_SIGNATURE)


if __name__ == "__main__":
    unittest.main()
