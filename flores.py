"""Score public models on FLORES+ devtest with the same chrF++ setup as the domain set.

Writes the devtest text under out/flores/ (gitignored) and the scores under results/flores/.
The Mateza training bitext is not in this repository, so this script does not claim that
FLORES+ is absent from training. It does refuse to score if a devtest sentence matches
the domain set in data/eval/.

    python flores.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import load_dataset

import overlap
import score
import translate


ROOT = Path(__file__).resolve().parent
FLORES_DIR = ROOT / "out" / "flores"
RESULTS_DIR = ROOT / "results" / "flores"
PUBLIC = (
    "opus-mt-en-rw",
    "opus-mt-rw-en",
    "nllb-200-distilled-600M",
    "nllb-200-distilled-600M-rw-en",
)


def load_devtest() -> list[dict]:
    english = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="devtest")
    kinyarwanda = load_dataset("openlanguagedata/flores_plus", "kin_Latn", split="devtest")
    if len(english) != 1012 or len(kinyarwanda) != 1012:
        raise score.ScoreError(
            f"expected 1012 devtest sentences, found {len(english)} English and {len(kinyarwanda)} Kinyarwanda"
        )
    if [row["id"] for row in english] != [row["id"] for row in kinyarwanda]:
        raise score.ScoreError("English and Kinyarwanda devtest ids do not line up")
    records = []
    for source, target in zip(english, kinyarwanda):
        records.append({
            "id": f"flores.{int(source['id']):04d}",
            "en": str(source["text"]).strip(),
            "kin": str(target["text"]).strip(),
        })
    return records


def domain_sentences() -> set[str]:
    found: set[str] = set()
    for path in sorted((ROOT / "data" / "eval").glob("*.json")):
        for item in json.loads(path.read_text(encoding="utf-8")):
            for field in ("en", "kin", "kin_draft"):
                key = overlap.normalize(item[field])
                if key:
                    found.add(key)
    return found


def main() -> int:
    records = load_devtest()
    copied = overlap.find_copies(records, domain_sentences())
    if copied:
        print(
            f"error: {len(copied)} FLORES+ sentences are in the domain set, first {copied[0]}",
            file=sys.stderr,
        )
        return 1
    print("FLORES+ devtest does not overlap the 1,200 domain sentences")
    FLORES_DIR.mkdir(parents=True, exist_ok=True)
    flores_path = FLORES_DIR / "devtest.json"
    flores_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {flores_path}")
    print(
        "training-bitext check not run: pass this file to overlap.py with the training files "
        "before treating a FLORES+ number as uncontaminated"
    )

    device = translate.pick_device()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name in PUBLIC:
        spec = dict(translate.MODELS[name])
        spec["max_source_length"] = 256
        jsonl_path = FLORES_DIR / f"{name}.jsonl"
        done = translate.read_jsonl(jsonl_path)
        pending = [item for item in records if item["id"] not in done]
        print(f"{name}: {len(done)} already translated, {len(pending)} left, device {device}", flush=True)
        if pending:
            with jsonl_path.open("a", encoding="utf-8") as handle:
                def sink(item: dict, hypothesis: str, handle=handle) -> None:
                    handle.write(json.dumps({"id": item["id"], "hyp": hypothesis}, ensure_ascii=False) + "\n")
                    handle.flush()

                done.update(translate.translate_items(name, spec, pending, device, sink))
        missing = [item["id"] for item in records if item["id"] not in done]
        if missing:
            raise score.ScoreError(f"missing hypothesis {missing[0]}")
        reference = spec["reference"]
        hypotheses = [done[item["id"]] for item in records]
        references = [item[reference] for item in records]
        value, signature = score.chrfpp(hypotheses, references)
        payload = {
            "name": spec["repo"],
            "system": name,
            "test": "flores_plus devtest",
            "n": len(records),
            "reference": reference,
            "metric": "chrF++",
            "signature": signature,
            "num_beams": translate.NUM_BEAMS,
            "device": device,
            "chrfpp": value,
        }
        out_path = RESULTS_DIR / f"{name}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: chrF++ {value:.2f}  signature {signature}")
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except score.ScoreError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
