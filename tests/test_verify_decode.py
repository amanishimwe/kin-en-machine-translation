"""The decode check samples every domain and topic."""

import unittest

import score
import verify_decode


class SampleTest(unittest.TestCase):
    def test_sample_covers_every_domain_and_topic(self) -> None:
        records = score.load_references()
        items = verify_decode.sample(records, 10)
        self.assertEqual(len(items), 40)
        self.assertEqual({i["domain"] for i in items}, set(score.DOMAINS))
        topics = {(i["domain"], i["topic"]) for i in items}
        self.assertEqual(len(topics), 12)
        self.assertEqual(len({i["id"] for i in items}), 40)


if __name__ == "__main__":
    unittest.main()
