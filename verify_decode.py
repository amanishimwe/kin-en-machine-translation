"""Check that the committed hypotheses are what the models produce.

Re-translates a sample spread over every domain and topic with the same code path as translate.py
(beam 4, same tags and tokenizers) and compares each sentence with hypotheses/<system>.json.
Nothing in hypotheses/ or results/domain/ is changed.

    python verify_decode.py                                   # the default six systems, 10 per domain
    python verify_decode.py mateza-marian-s6-en-rw --per-domain 25 --device cpu

Writes results/analysis/decode_check.json. Mateza systems need a Hugging Face token that can read
the mateza organisation, as for translate.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sacrebleu

import score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "analysis" / "decode_check.json"
DEFAULT = (
    "mateza-opus-ft-v3-en-rw", "mateza-marian-61m-en-rw", "mateza-marian-s6-en-rw",
    "mateza-marian-s6-rw-en", "opus-mt-en-rw", "nllb-200-distilled-600M",
)


def sample(records: list[dict], per_domain: int) -> list[dict]:
    """Every k-th sentence of each domain, so all three topics of each domain are covered."""
    chosen = []
    for domain in score.DOMAINS:
        items = [r for r in records if r["domain"] == domain]
        step = max(1, len(items) // per_domain)
        chosen += items[::step][:per_domain]
    return chosen


def check(name: str, items: list[dict], device: str) -> dict:
    import translate  # needs torch; imported here so the sample logic can be tested without it

    spec = translate.MODELS[name]
    stored = score.load_hypotheses(ROOT / "hypotheses" / f"{name}.json")
    started = time.time()
    new = translate.translate_items(name, spec, items, device, lambda item, hyp: None)
    ids = [item["id"] for item in items]
    refs = [[item[spec["reference"]] for item in items]]
    chrf = lambda hyps: sacrebleu.CHRF(word_order=2).corpus_score(hyps, refs).score
    differ = [i for i in ids if new[i] != stored[i]]
    return {
        "system": name,
        "n": len(ids),
        "identical": len(ids) - len(differ),
        "chrfpp_committed": chrf([stored[i] for i in ids]),
        "chrfpp_redecoded": chrf([new[i] for i in ids]),
        "differences": [{"id": i, "committed": stored[i], "redecoded": new[i]} for i in differ],
        "device": device,
        "seconds": round(time.time() - started),
    }


def main(argv: list[str] | None = None) -> int:
    import translate

    parser = argparse.ArgumentParser(description="Re-translate a sample and compare it with the committed hypotheses.")
    parser.add_argument("systems", nargs="*", default=list(DEFAULT))
    parser.add_argument("--per-domain", type=int, default=10)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=translate.pick_device())
    args = parser.parse_args(argv)
    items = sample(score.load_references(), args.per_domain)
    rows = []
    for name in args.systems:
        row = check(name, items, args.device)
        rows.append(row)
        print(f"{name}: {row['identical']}/{row['n']} identical; sample chrF++ committed "
              f"{row['chrfpp_committed']:.2f}, re-decoded {row['chrfpp_redecoded']:.2f}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"ids": [i["id"] for i in items], "systems": rows}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT}")
    return 0 if all(r["identical"] == r["n"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
