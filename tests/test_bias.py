"""The reference-bias analysis: closeness to the Google draft, edit subsets, exclusions."""

import unittest

import bias


def record(i: int, en: str, kin: str, draft: str, domain: str = "health") -> dict:
    return {"id": f"{domain}.t.{i:03d}", "domain": domain, "topic": "t", "en": en, "kin": kin, "kin_draft": draft}


RECORDS = [
    # kept almost as drafted
    record(1, "Drink water.", "Nywa amazi menshi buri munsi.", "Nywa amazi menshi buri munsi."),
    record(2, "Wash your hands.", "Karaba intoki zawe neza cyane.", "Karaba intoki zawe neza cyane."),
    # rewritten by the curator
    record(3, "Take one tablet.", "Fata ikinini kimwe gusa.", "Ibinini bibiri birafatwa buri gihe."),
    record(4, "Come back tomorrow.", "Uzagaruke ejo mu gitondo.", "Garuka umunsi umwe nyuma."),
]


class BiasTest(unittest.TestCase):
    def test_edit_distance_marks_rewritten_sentences(self) -> None:
        distance = bias.draft_to_reference(RECORDS)
        self.assertEqual(distance["health.t.001"], 100.0)
        self.assertLess(distance["health.t.003"], 50.0)

    def test_subset_by_edit(self) -> None:
        distance = bias.draft_to_reference(RECORDS)
        heavy = bias.subset(RECORDS, distance, below=50.0)
        light = bias.subset(RECORDS, distance, at_least=80.0)
        self.assertEqual([r["id"] for r in heavy], ["health.t.003", "health.t.004"])
        self.assertEqual([r["id"] for r in light], ["health.t.001", "health.t.002"])

    def test_a_copy_of_the_draft_is_measured_as_one(self) -> None:
        copy = {r["id"]: r["kin_draft"] for r in RECORDS}
        row = bias.closeness(RECORDS, copy)
        self.assertEqual(row["vs_draft"], 100.0)
        self.assertEqual(row["equal_to_draft"], 4)
        self.assertLess(row["vs_kin"], 100.0)

    def test_bootstrap_of_a_system_against_itself_is_zero(self) -> None:
        hyps = {r["id"]: r["kin"] for r in RECORDS}
        delta, low, high = bias.paired_bootstrap(RECORDS, hyps, hyps, "kin", resamples=50)
        self.assertEqual((delta, low, high), (0.0, 0.0, 0.0))

    def test_bootstrap_sign_follows_the_better_system(self) -> None:
        good = {r["id"]: r["kin"] for r in RECORDS}
        bad = {r["id"]: "x y z" for r in RECORDS}
        delta, low, _ = bias.paired_bootstrap(RECORDS, bad, good, "kin", resamples=50)
        self.assertGreater(delta, 0)
        self.assertGreater(low, 0)

    def test_excluded_ids_are_left_out(self) -> None:
        kept = bias.without(RECORDS, {"health.t.001", "health.t.004"})
        self.assertEqual([r["id"] for r in kept], ["health.t.002", "health.t.003"])


if __name__ == "__main__":
    unittest.main()
