# How to run the benchmark

This guide shows how to translate the 1,200-sentence domain set (health, education, finance, government policy) with any model, score it, and build the results table. See [README.md](README.md) for what the test measures and the current results.

## 1. Set up

You need Python 3.10 or newer and about 6 GB of free disk for the Mateza models.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-translate.txt
```

- `requirements.txt` holds only what scoring needs (sacrebleu 2.6.0).
- `requirements-translate.txt` adds torch and transformers so you can translate.
- Scoring stops if a different sacrebleu version is installed, because the numbers would not be comparable.

**Mateza models are private.** Log in with a Hugging Face token that can read the `mateza` organisation:

```bash
hf auth login                          # or: export HF_TOKEN=hf_...
```

The public baselines (OPUS-MT, NLLB) need no token.

**Short on disk?** Point the model downloads to a bigger disk before running:

```bash
export HF_HOME=/path/with/space/hf     # Windows: set HF_HOME=D:\hf
```

## 2. Check the set-up

```bash
python score.py check                  # the 1,200 references are valid
python score.py self-check             # the scorer gives 100 on the references themselves
python -m unittest tests.test_score tests.test_overlap tests.test_bias tests.test_verify_decode tests.test_translate
python translate.py --list             # every system the script can run
```

Then run the **smoke check**. It translates 5 sentences per domain with every Mateza model in both directions, and prints one example per system. It catches a missing token, a failed download or a broken install in a few minutes. It scores nothing and writes only to `out/smoke/`.

```bash
python translate.py --mateza --smoke 5
```

## 3. Run the benchmark

### The whole Mateza family (v3 to S6, both directions)

```bash
python translate.py --mateza
```

This covers 7 models × 2 directions = 14 systems:

| Short name | Model | Size |
|---|---|---|
| `mateza-opus-ft-v3` | mateza/mateza-opus-ft-v3 | 75M per direction |
| `mateza-marian-61m` | mateza/mateza-marian-en-rw | 61M |
| `mateza-marian-big` | mateza/mateza-marian-big-en-rw | 210M |
| `mateza-marian-s3` | mateza/mateza-marian-s3-big-en-rw | 210M |
| `mateza-marian-s4` | mateza/mateza-marian-s4-big-en-rw | 210M |
| `mateza-marian-s5` | mateza/mateza-marian-s5-big-en-rw | 210M |
| `mateza-marian-s6` | mateza/mateza-marian-s6-big-en-rw | 210M |

### One model, or a few

A system name is the short name plus the direction: `-en-rw` (English → Kinyarwanda) or `-rw-en` (Kinyarwanda → English).

```bash
python translate.py mateza-marian-s6-en-rw
python translate.py mateza-marian-s6-en-rw mateza-marian-s6-rw-en
```

### The public baselines

```bash
python translate.py opus-mt-en-rw opus-mt-rw-en
python translate.py nllb-200-distilled-600M nllb-200-distilled-600M-rw-en
python translate.py --all              # the two public English→Kinyarwanda models only
```

You can mix everything in one command:

```bash
python translate.py --mateza opus-mt-rw-en nllb-200-distilled-600M-rw-en --all
```

### Device and time

The script uses an NVIDIA GPU if there is one, then Apple Metal, then the CPU. To force one, pass `--device cuda`, `--device mps` or `--device cpu`.

| Hardware | Whole Mateza family (14 systems) |
|---|---|
| GPU | a few minutes |
| 4-core CPU | about 1.5 hours |

NLLB-600M is the slowest system on a CPU, at about 40–50 minutes per direction.

## 4. Read the results

Every finished system produces these files:

| File | What it holds |
|---|---|
| `hypotheses/<system>.jsonl` | translations, written as they come (used to resume) |
| `hypotheses/<system>.json` | all 1,200 translations as `{"id", "hyp"}`, the input to `score.py` |
| `hypotheses/<system>.meta.json` | model, beam size, device, torch version |
| `results/domain/<system>.json` | chrF++ per domain and for all 1,200 sentences |
| `results/SUMMARY.md` | every scored system in one table per direction |
| `results/REFERENCE_BIAS.md` | closeness to the Google draft, scores on rewritten sentences, scores without training-overlap sentences (`python bias.py`) |
| `results/overlap/*.json` | test sentences found in a training corpus (`python overlap.py ... --out`) |
| `results/analysis/decode_check.json` | re-translated sample compared with the committed hypotheses (`python verify_decode.py`) |

`SUMMARY.md` is rebuilt after every run. The last column is the change against a baseline (NLLB-600M by default), with a 95% interval. **If the interval includes 0, the difference is not reliable.** To compare against another system:

```bash
python report.py --baseline mateza-marian-s5    # or opus-mt, nllb-200-distilled-600M, ...
```

To score a translation file made elsewhere (a JSON list of `{"id", "hyp"}` with the eval ids):

```bash
python score.py score --hyp my-system.json --name my-system                 # English→Kinyarwanda
python score.py score --hyp my-system.json --name my-system --reference en  # Kinyarwanda→English
```

## 5. Resume or run again

- **A stopped run** picks up from the last finished sentence. Run the same command again.
- **A finished system** is not translated again. The command only re-scores it, which takes a second.
- **To translate a system from scratch** (new hardware, a changed model), delete its files first:

```bash
rm hypotheses/mateza-marian-s6-en-rw.json hypotheses/mateza-marian-s6-en-rw.jsonl
python translate.py mateza-marian-s6-en-rw
```

## 6. Add a new model

**A new Mateza stage** (for example S7): add one line to `MATEZA_FAMILY` in `translate.py`. Both directions are created from it.

```python
("mateza-marian-s7", "mateza/mateza-marian-s7-big-en-rw", "tagged", "210M", "Marian-big, stage 7"),
```

**Any other model:** add an entry to `MODELS` in `translate.py`, one per direction. Three kinds are supported:

| `kind` | For | Extra fields |
|---|---|---|
| `marian` | one model per direction, e.g. Helsinki OPUS-MT | `subfolder` if the repo keeps each direction in a folder |
| `nllb` | NLLB-style models with language codes | `src_lang`, `tgt_lang`, e.g. `eng_Latn`, `kin_Latn` |
| `tagged` | Mateza models: one model, `<src_X> <tgt_Y>` tags pick the direction | `src_code`, `tgt_code`: `en` or `rw` |

Every entry also needs these fields:
- `repo`.
- `source`: `en` for English→Kinyarwanda, `kin` for Kinyarwanda→English.
- `reference`: the other side of the pair.
- `batch_size`.
- Set `"gated": True` if the repo is private.

Then run `python -m unittest tests.test_translate` and the smoke check.

## 7. The rules (keep results comparable)

- **Decoding:** beam 4 for every system, with no reranking or repetition penalty. The repos' own `translator.py` "best" mode is a different, higher number.
- **Metric:** corpus chrF++, sacrebleu 2.6.0, word order 2, signature `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`.
- **What is scored:** a domain needs all 300 of its sentences, and the full score needs all 1,200.
- **References:** English→Kinyarwanda is scored against `kin`, Kinyarwanda→English against `en`. `kin_draft` (Google Translate) is never a reference and never a system.
- **Reading the scores:** the references were post-edited from Google drafts, so systems that write like Google gain points. Run `python bias.py` and report its edit-subset table next to any English→Kinyarwanda comparison with a non-Mateza system. Comparisons between Mateza stages are less exposed, because the stages from S3 on are about equally close to the draft (65–67 chrF++), but they are not immune.

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `sacrebleu X is installed; this evaluation uses 2.6.0` | Run `pip install -r requirements.txt` in the venv. |
| `mateza/... could not be loaded` | No access to the private repo (log in with a token that can read `mateza`), a full disk (set `HF_HOME`), or a broken download (delete that model from the HF cache and run again). |
| `CUDA error: out of memory` | The GPU is busy with other work. Use `--device cpu`. |
| `<domain> has N of 300 hypotheses` | The translation file is incomplete. Run `translate.py` again to finish it. |
| `unknown model ...` | Check the name with `python translate.py --list`. |
