"""The system registry and the tagged input format. Needs requirements-translate.txt (torch, transformers)."""

import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


class FakeTokenizer:
    """Enough of a tokenizer for tagged_input_ids: one id per character, tags at 900+."""

    eos_token_id = 1
    tags = {"<src_en>": 901, "<src_rw>": 902, "<tgt_en>": 903, "<tgt_rw>": 904}

    def __call__(self, text, add_special_tokens=False):
        class Out:
            input_ids = [ord(c) for c in text]
        return Out()

    def convert_tokens_to_ids(self, token):
        return self.tags[token]


@unittest.skipUnless(HAVE_TORCH, "torch and transformers are not installed")
class RegistryTest(unittest.TestCase):
    def setUp(self) -> None:
        import translate
        self.t = translate

    def test_every_mateza_model_runs_both_directions(self) -> None:
        systems = [short for short, *_ in self.t.MATEZA_FAMILY]
        self.assertEqual(len(self.t.MATEZA), 2 * len(systems))
        for short in systems:
            en_rw, rw_en = self.t.MODELS[f"{short}-en-rw"], self.t.MODELS[f"{short}-rw-en"]
            self.assertEqual((en_rw["source"], en_rw["reference"]), ("en", "kin"))
            self.assertEqual((rw_en["source"], rw_en["reference"]), ("kin", "en"))
            self.assertEqual(en_rw["repo"], rw_en["repo"])

    def test_family_runs_from_v3_to_s6(self) -> None:
        repos = [repo for _, repo, *_ in self.t.MATEZA_FAMILY]
        self.assertEqual(repos[0], "mateza/mateza-opus-ft-v3")
        self.assertEqual(repos[-1], "mateza/mateza-marian-s6-big-en-rw")

    def test_v3_uses_one_subfolder_per_direction(self) -> None:
        self.assertEqual(self.t.MODELS["mateza-opus-ft-v3-en-rw"]["subfolder"], "en-rw")
        self.assertEqual(self.t.MODELS["mateza-opus-ft-v3-rw-en"]["subfolder"], "rw-en")

    def test_tagged_codes_match_the_direction(self) -> None:
        spec = self.t.MODELS["mateza-marian-s6-rw-en"]
        self.assertEqual((spec["src_code"], spec["tgt_code"]), ("rw", "en"))
        self.assertEqual(spec["source"], "kin")

    def test_tagged_input_is_tags_tokens_eos(self) -> None:
        ids = self.t.tagged_input_ids(FakeTokenizer(), "ab", "en", "rw")
        self.assertEqual(ids, [901, 904, ord("a"), ord("b"), 1])

    def test_tagged_input_is_truncated(self) -> None:
        ids = self.t.tagged_input_ids(FakeTokenizer(), "x" * 1000, "rw", "en")
        self.assertEqual(len(ids), self.t.TAGGED_MAX_TOKENS)
        self.assertEqual(ids[-1], 1)

    def test_the_reference_is_never_the_source(self) -> None:
        for name, spec in self.t.MODELS.items():
            self.assertNotEqual(spec["source"], spec["reference"], name)
            self.assertNotEqual(spec["source"], "kin_draft", name)


if __name__ == "__main__":
    unittest.main()
