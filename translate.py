"""Translate the domain set with beam size 4.

Writes hypotheses/<name>.json as a list of {"id", "hyp"} for score.py.
The reference field is never read. kin_draft is not a system.
English→Kinyarwanda reads en and is scored against kin.
Kinyarwanda→English reads kin and is scored against en.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import score


ROOT = Path(__file__).resolve().parent
HYP_DIR = ROOT / "hypotheses"
RESULTS_DIR = ROOT / "results" / "domain"
NUM_BEAMS = 4

# The comparison is the Mateza OPUS family. v1 and v2 are earlier rounds of the
# same fine-tune; the published weights are v3, one Marian checkpoint per
# direction. M2M-100 has no Kinyarwanda code, so it is not a system here.
# --all stays on the two public English→Kinyarwanda models already in the table.
PUBLIC_EN_RW = ("opus-mt-en-rw", "nllb-200-distilled-600M")
MODELS = {
    "mateza-opus-ft-v3-en-rw": {
        "repo": "mateza/mateza-opus-ft-v3",
        "kind": "marian",
        "subfolder": "en-rw",
        "source": "en",
        "reference": "kin",
        "batch_size": 16,
        "gated": True,
    },
    "mateza-opus-ft-v3-rw-en": {
        "repo": "mateza/mateza-opus-ft-v3",
        "kind": "marian",
        "subfolder": "rw-en",
        "source": "kin",
        "reference": "en",
        "batch_size": 16,
        "gated": True,
    },
    "opus-mt-en-rw": {
        "repo": "Helsinki-NLP/opus-mt-en-rw",
        "kind": "marian",
        "source": "en",
        "reference": "kin",
        "batch_size": 16,
    },
    "opus-mt-rw-en": {
        "repo": "Helsinki-NLP/opus-mt-rw-en",
        "kind": "marian",
        "source": "kin",
        "reference": "en",
        "batch_size": 16,
    },
    "nllb-200-distilled-600M": {
        "repo": "facebook/nllb-200-distilled-600M",
        "kind": "nllb",
        "src_lang": "eng_Latn",
        "tgt_lang": "kin_Latn",
        "source": "en",
        "reference": "kin",
        "batch_size": 4,
    },
    "nllb-200-distilled-600M-rw-en": {
        "repo": "facebook/nllb-200-distilled-600M",
        "kind": "nllb",
        "src_lang": "kin_Latn",
        "tgt_lang": "eng_Latn",
        "source": "kin",
        "reference": "en",
        "batch_size": 4,
    },
}


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clean_hypothesis(text: str, sentence_id: str) -> str:
    text = " ".join(text.replace("\n", " ").replace("\r", " ").split())
    if not text:
        raise score.ScoreError(f"{sentence_id} produced an empty translation")
    return text


def load_model(spec: dict, device: str):
    repo = spec["repo"]
    tokenizer_kwargs = {}
    model_kwargs = {}
    if spec.get("subfolder"):
        tokenizer_kwargs["subfolder"] = spec["subfolder"]
        model_kwargs["subfolder"] = spec["subfolder"]
    if spec["kind"] == "nllb":
        tokenizer_kwargs["src_lang"] = spec["src_lang"]
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo, **tokenizer_kwargs)
        model = AutoModelForSeq2SeqLM.from_pretrained(repo, **model_kwargs)
    except OSError as error:
        if spec.get("gated"):
            raise score.ScoreError(
                f"{repo} is not reachable. Log in with a Hugging Face token that can read it."
            ) from error
        raise
    model.eval()
    model.to(device)
    return tokenizer, model


def translate_batch(tokenizer, model, texts: list[str], spec: dict, device: str) -> list[str]:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    # num_beams matches the published setup. max length stays on the checkpoint
    # generation config (512 for OPUS-MT) so we do not override it.
    generate_kwargs = {"num_beams": NUM_BEAMS}
    if spec["kind"] == "nllb":
        bos = tokenizer.convert_tokens_to_ids(spec["tgt_lang"])
        if bos is None or bos == tokenizer.unk_token_id:
            raise score.ScoreError(f"tokenizer has no {spec['tgt_lang']} token")
        generate_kwargs["forced_bos_token_id"] = bos
    with torch.inference_mode():
        generated = model.generate(**encoded, **generate_kwargs)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def read_jsonl(path: Path) -> dict[str, str]:
    done: dict[str, str] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        done[item["id"]] = item["hyp"]
    return done


def write_outputs(name: str, spec: dict, records: list[dict], hypotheses: dict[str, str], device: str) -> Path:
    HYP_DIR.mkdir(parents=True, exist_ok=True)
    payload = [{"id": item["id"], "hyp": hypotheses[item["id"]]} for item in records]
    hyp_path = HYP_DIR / f"{name}.json"
    hyp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {
        "name": name,
        "repo": spec["repo"],
        "kind": spec["kind"],
        "num_beams": NUM_BEAMS,
        "device": device,
        "torch": torch.__version__,
        "n": len(payload),
        "src_lang": spec.get("src_lang", spec.get("source", "en")),
        "tgt_lang": spec.get("tgt_lang", "rw" if spec.get("reference") == "kin" else "en"),
        "source": spec.get("source", "en"),
        "reference": spec.get("reference", "kin"),
        "subfolder": spec.get("subfolder"),
    }
    (HYP_DIR / f"{name}.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return hyp_path


def run(name: str, device: str) -> None:
    if name not in MODELS:
        known = ", ".join(MODELS)
        raise score.ScoreError(f"unknown model {name}. Choose one of: {known}")
    spec = MODELS[name]
    records = score.load_references()
    jsonl_path = HYP_DIR / f"{name}.jsonl"
    HYP_DIR.mkdir(parents=True, exist_ok=True)
    done = read_jsonl(jsonl_path)
    pending = [item for item in records if item["id"] not in done]
    print(
        f"{name}: {len(done)} already translated, {len(pending)} left, device {device}",
        flush=True,
    )
    if pending:
        tokenizer, model = load_model(spec, device)
        batch_size = spec["batch_size"]
        started = time.time()
        with jsonl_path.open("a", encoding="utf-8") as handle:
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                texts = [item[spec.get("source", "en")] for item in batch]
                outputs = translate_batch(tokenizer, model, texts, spec, device)
                if len(outputs) != len(batch):
                    raise score.ScoreError("model returned a different number of sentences")
                for item, output in zip(batch, outputs):
                    hypothesis = clean_hypothesis(output, item["id"])
                    done[item["id"]] = hypothesis
                    handle.write(
                        json.dumps({"id": item["id"], "hyp": hypothesis}, ensure_ascii=False)
                        + "\n"
                    )
                handle.flush()
                finished = len(done)
                elapsed = time.time() - started
                print(f"{name}: {finished}/{len(records)} in {elapsed:.0f}s", flush=True)
        del model
        if device == "mps":
            torch.mps.empty_cache()

    missing = [item["id"] for item in records if item["id"] not in done]
    if missing:
        raise score.ScoreError(f"missing hypothesis {missing[0]}")
    hyp_path = write_outputs(name, spec, records, done, device)
    reference = spec.get("reference", "kin")
    result = score.score_system(records, done, reference)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{name}.json"
    payload = score.result_payload(spec["repo"], result, reference)
    payload["num_beams"] = NUM_BEAMS
    payload["device"] = device
    payload["hypotheses"] = str(hyp_path.relative_to(ROOT))
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(score.format_report(spec["repo"], result, reference))
    print(f"wrote {hyp_path}")
    print(f"wrote {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translate the domain set with beam 4.")
    parser.add_argument("model", nargs="?", choices=sorted(MODELS))
    parser.add_argument(
        "--all",
        action="store_true",
        help="run the public English→Kinyarwanda models",
    )
    parser.add_argument("--device", choices=("cpu", "mps"), default=pick_device())
    args = parser.parse_args(argv)
    names = list(PUBLIC_EN_RW) if args.all or args.model is None else [args.model]
    if args.model is None and not args.all:
        parser.error("name a model or pass --all")
    try:
        for name in names:
            run(name, args.device)
        return 0
    except score.ScoreError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
