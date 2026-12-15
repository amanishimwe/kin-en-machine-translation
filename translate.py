"""Translate the domain set with beam size 4.

Writes hypotheses/<name>.json as a list of {"id", "hyp"} for score.py.
The reference field is never read. kin_draft is not a system.
English→Kinyarwanda reads en and is scored against kin.
Kinyarwanda→English reads kin and is scored against en.

    python translate.py mateza-marian-s6-en-rw        # one system, one direction
    python translate.py --mateza                      # every Mateza model, both directions
    python translate.py --mateza --smoke 5            # 5 sentences per domain: checks access and setup, no score
    python translate.py --list                        # the systems this script knows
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
SMOKE_DIR = ROOT / "out" / "smoke"
NUM_BEAMS = 4
# Tagged models read at most this many source tokens and write at most this many target tokens.
# Their checkpoints carry max_length 20 next to max_new_tokens 256, so the limit is passed explicitly.
TAGGED_MAX_TOKENS = 256

# Public baselines. M2M-100 has no Kinyarwanda code, so it is not a system here.
# --all stays on the two public English→Kinyarwanda models already in the table.
PUBLIC_EN_RW = ("opus-mt-en-rw", "nllb-200-distilled-600M")
MODELS = {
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

# The Mateza family, oldest first. All repos are private: a Hugging Face token that can read
# the mateza organisation is needed (hf auth login, or HF_TOKEN in the environment).
#   opus-ft-v3: two 75M Marian models, en-rw/ and rw-en/, continued from Helsinki-NLP OPUS-MT.
#   marian-*: one tagged Marian model for both directions. The input is <src_X> <tgt_Y> tokens </s>.
MATEZA_FAMILY = (
    # (short name, repo, kind, size, what it is)
    ("mateza-opus-ft-v3", "mateza/mateza-opus-ft-v3", "marian", "75M per direction",
     "OPUS-MT fine-tune, one model per direction"),
    ("mateza-marian-61m", "mateza/mateza-marian-en-rw", "tagged", "61M", "Tagged Marian, both directions"),
    ("mateza-marian-big", "mateza/mateza-marian-big-en-rw", "tagged", "210M", "Tagged Marian-big, stage 2"),
    ("mateza-marian-s3", "mateza/mateza-marian-s3-big-en-rw", "tagged", "210M", "Marian-big, stage 3"),
    ("mateza-marian-s4", "mateza/mateza-marian-s4-big-en-rw", "tagged", "210M", "Marian-big, stage 4"),
    ("mateza-marian-s5", "mateza/mateza-marian-s5-big-en-rw", "tagged", "210M", "Marian-big, stage 5"),
    ("mateza-marian-s6", "mateza/mateza-marian-s6-big-en-rw", "tagged", "210M", "Marian-big, stage 6"),
)
DIRECTIONS = {
    # direction: (source field, reference field, src code, tgt code)
    "en-rw": ("en", "kin", "en", "rw"),
    "rw-en": ("kin", "en", "rw", "en"),
}
MATEZA = []
for short, repo, kind, size, about in MATEZA_FAMILY:
    for direction, (source, reference, src_code, tgt_code) in DIRECTIONS.items():
        name = f"{short}-{direction}"
        spec = {
            "repo": repo,
            "kind": kind,
            "source": source,
            "reference": reference,
            "batch_size": 16,
            "gated": True,
            "family": "mateza",
            "system": short,
            "direction": direction,
            "size": size,
            "about": about,
        }
        if kind == "marian":
            spec["subfolder"] = direction
        else:
            spec["src_code"], spec["tgt_code"] = src_code, tgt_code
        MODELS[name] = spec
        MATEZA.append(name)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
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
                f"{repo} could not be loaded: {str(error).splitlines()[0]}\n"
                "It is private: use a Hugging Face token that can read the mateza organisation "
                "(hf auth login, or set HF_TOKEN). A full disk or a broken download gives the same error; "
                "set HF_HOME to a disk with ~6 GB free for the whole family."
            ) from error
        raise
    if spec["kind"] == "tagged":
        tags = [f"<src_{spec['src_code']}>", f"<tgt_{spec['tgt_code']}>"]
        for tag in tags:
            if tag not in tokenizer.get_vocab():
                raise score.ScoreError(f"{repo} has no {tag} token; it is not a tagged Mateza model")
    model.eval()
    model.to(device)
    return tokenizer, model


def tagged_input_ids(tokenizer, text: str, src_code: str, tgt_code: str) -> list[int]:
    """<src_X> <tgt_Y> tokens </s>, as translator.py in every tagged Mateza repo."""
    ids = tokenizer(text, add_special_tokens=False).input_ids[: TAGGED_MAX_TOKENS - 3]
    tag = tokenizer.convert_tokens_to_ids
    return [tag(f"<src_{src_code}>"), tag(f"<tgt_{tgt_code}>")] + ids + [tokenizer.eos_token_id]


def translate_batch(tokenizer, model, texts: list[str], spec: dict, device: str) -> list[str]:
    if spec["kind"] == "tagged":
        rows = [tagged_input_ids(tokenizer, t, spec["src_code"], spec["tgt_code"]) for t in texts]
        width = max(len(r) for r in rows)
        pad = tokenizer.pad_token_id
        input_ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=device)
        encoded = {"input_ids": input_ids, "attention_mask": (input_ids != pad).long()}
        # Plain beam 4, as every other system here: no reranking, no repetition penalty.
        generate_kwargs = {"num_beams": NUM_BEAMS, "do_sample": False, "max_new_tokens": TAGGED_MAX_TOKENS}
    else:
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=spec.get("max_source_length", 128),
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
        "src_lang": spec.get("src_lang", spec.get("src_code", spec.get("source", "en"))),
        "tgt_lang": spec.get("tgt_lang", spec.get("tgt_code", "rw" if spec.get("reference") == "kin" else "en")),
        "source": spec.get("source", "en"),
        "reference": spec.get("reference", "kin"),
        "subfolder": spec.get("subfolder"),
    }
    (HYP_DIR / f"{name}.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return hyp_path


def translate_items(name: str, spec: dict, items: list[dict], device: str, sink) -> dict[str, str]:
    """Translate items in length order (fewer pad tokens), calling sink(item, hyp) for each."""
    tokenizer, model = load_model(spec, device)
    source = spec.get("source", "en")
    ordered = sorted(items, key=lambda item: len(item[source]))
    batch_size = spec["batch_size"]
    out: dict[str, str] = {}
    started = time.time()
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start : start + batch_size]
        outputs = translate_batch(tokenizer, model, [item[source] for item in batch], spec, device)
        if len(outputs) != len(batch):
            raise score.ScoreError("model returned a different number of sentences")
        for item, output in zip(batch, outputs):
            hypothesis = clean_hypothesis(output, item["id"])
            out[item["id"]] = hypothesis
            sink(item, hypothesis)
        print(f"{name}: {start + len(batch)}/{len(ordered)} in {time.time() - started:.0f}s", flush=True)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return out


def run(name: str, device: str) -> dict:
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
        with jsonl_path.open("a", encoding="utf-8") as handle:
            def sink(item: dict, hypothesis: str) -> None:
                handle.write(json.dumps({"id": item["id"], "hyp": hypothesis}, ensure_ascii=False) + "\n")
                handle.flush()

            done.update(translate_items(name, spec, pending, device, sink))

    missing = [item["id"] for item in records if item["id"] not in done]
    if missing:
        raise score.ScoreError(f"missing hypothesis {missing[0]}")
    hyp_path = write_outputs(name, spec, records, done, device)
    reference = spec.get("reference", "kin")
    result = score.score_system(records, done, reference)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{name}.json"
    payload = score.result_payload(spec["repo"], result, reference)
    payload["system"] = name
    payload["num_beams"] = NUM_BEAMS
    payload["device"] = device
    payload["hypotheses"] = str(hyp_path.relative_to(ROOT)).replace("\\", "/")
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(score.format_report(spec["repo"], result, reference))
    print(f"wrote {hyp_path}")
    print(f"wrote {out_path}")
    return payload


def smoke(name: str, device: str, per_domain: int) -> None:
    """Translate the first sentences of each domain. Checks model access and decoding; not a score."""
    spec = MODELS[name]
    records = score.load_references()
    items = []
    for domain in score.DOMAINS:
        items += [item for item in records if item["domain"] == domain][:per_domain]
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    out = translate_items(name, spec, items, device, lambda item, hyp: None)
    path = SMOKE_DIR / f"{name}.json"
    path.write_text(json.dumps([{"id": i["id"], "src": i[spec["source"]], "hyp": out[i["id"]]} for i in items],
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    first = items[0]
    print(f"{name}: smoke ok, {len(items)} sentences -> {path}")
    print(f"  {first[spec['source']]}\n  -> {out[first['id']]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translate the domain set with beam 4.")
    parser.add_argument("model", nargs="*", help="one or more system names (see --list)")
    parser.add_argument("--all", action="store_true", help="run the public English→Kinyarwanda models")
    parser.add_argument("--mateza", action="store_true", help="run every Mateza model in both directions")
    parser.add_argument("--list", action="store_true", help="print the known systems and stop")
    parser.add_argument("--smoke", type=int, metavar="N",
                        help="translate only N sentences per domain into out/smoke/ (no score)")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=pick_device())
    args = parser.parse_args(argv)
    if args.list:
        for name, spec in MODELS.items():
            print(f"{name:34} {spec['repo']}{'/' + spec['subfolder'] if spec.get('subfolder') else ''}")
        return 0
    names = list(args.model)
    if args.all:
        names += list(PUBLIC_EN_RW)
    if args.mateza:
        names += MATEZA
    if not names:
        parser.error("name a model, or pass --mateza or --all")
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        parser.error(f"unknown model {unknown[0]}; see --list")
    try:
        for name in dict.fromkeys(names):
            if args.smoke:
                smoke(name, args.device, args.smoke)
            else:
                run(name, args.device)
        if not args.smoke:
            import report
            report.main([])
        return 0
    except score.ScoreError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
