# Mateza English–Kinyarwanda evaluation

Mateza translates between English and Kinyarwanda. This folder is where we check the models we serve against a mateza family of models.

We look in both directions: English into Kinyarwanda (en→rw) and Kinyarwanda into English (rw→en). Each direction is judged in two ways.

1. **General domain.** chrF++ on the [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) devtest set: 1,012 sentences, `eng_Latn` and `kin_Latn`. FLORES+ is the OLDI release of FLORES. It is a different test from FLORES-200, and chrF++ is a different number from spBLEU, and from the chrF figures on OPUS sets such as JW300 and Tatoeba.
2. **The work the models are actually asked to do.** 1,200 parallel sentences in health, education, finance, and government policy, 300 in each.

This folder scores the domain set, in both directions. The FLORES+ numbers further down are the published general-domain table, beam 4, same chrF++ signature. They are not domain scores. v3 chose its checkpoint on FLORES+ dev and reported devtest once, so devtest stays unused for tuning.

## The 1,200 sentences

Each line has an English sentence (`en`), a curated Kinyarwanda sentence (`kin`), and a Google Translate draft (`kin_draft`) that curators started from. English→Kinyarwanda is scored against `kin`. Kinyarwanda→English is the same pairs turned around, scored against `en`. The draft stays in the file so you can see what was rewritten. It is never a system, and it is never the reference. The references are post-edited from Google Translate, so Google stays out of the results table.

| Domain | What the 300 sentences cover |
|---|---|
| Health | Patient information, clinic instructions, public health |
| Education | Classroom, assessment, policy |
| Finance | Banking, mobile money, informal SMS |
| Government policy | Notices, legal and admin text, policy |

A health sentence looks like this. The reference is tighter than the draft, which is the point of curating it.

> Take one tablet twice a day after meals for seven days.
>
> *kin:* Fata ikinini kimwe kabiri ku munsi nyuma yo kurya mu gihe cy'iminsi irindwi.

A gap of one or two chrF++ inside a single domain of 300 sentences is too small to treat as a stable result.

## How a score is made

The metric is corpus chrF++ from sacrebleu 2.6.0, with word order 2. That is the same call as the FLORES+ table:

```bash
sacrebleu ref.kin_Latn -i hyp.kin_Latn -m chrf --chrf-word-order 2
```

The signature we lock to is `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`. If a different sacrebleu is installed, scoring stops. Decoding for a number in either table is beam 4. A 100-sentence sample, or greedy decoding, is not the same result.

A hypothesis file is a JSON list of `{"id", "hyp"}`. Ids have to match the eval set. A domain is scored when all 300 of its sentences are present, and the full 1,200 is scored only when every domain is complete. Matching is by id, so the order of the file does not change the number.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python score.py check
python score.py self-check
python score.py score --hyp hypotheses/opus-mt-en-rw.json --name opus-mt-en-rw
python score.py score --hyp hypotheses/opus-mt-rw-en.json --name opus-mt-rw-en --reference en
```

`python -m unittest tests.test_score` covers a partial domain, an unknown id, an eval file handed over as a hypothesis, and the reversed direction.

## Running the domain set

Generation uses beam size 4. English→Kinyarwanda reads `en`. Kinyarwanda→English reads `kin`. The reference is never shown to the model. A run writes `hypotheses/<name>.jsonl` as it goes, so a stopped run continues from the last finished sentence, then writes `hypotheses/<name>.json` and a score under `results/domain/`.

```bash
pip install -r requirements-translate.txt

# public baselines, English → Kinyarwanda
python translate.py opus-mt-en-rw
python translate.py nllb-200-distilled-600M

# the same baselines, Kinyarwanda → English
python translate.py opus-mt-rw-en
python translate.py nllb-200-distilled-600M-rw-en

# the published Mateza OPUS model, both directions
python translate.py mateza-opus-ft-v3-en-rw
python translate.py mateza-opus-ft-v3-rw-en
```

On a Mac the default device is Metal. Pass `--device cpu` to force the CPU. `python translate.py --all` runs the two public English→Kinyarwanda models.

v1 and v2 are earlier rounds of this fine-tune. Their weights are not a separate checkpoint, so the domain run uses [mateza/mateza-opus-ft-v3](https://huggingface.co/mateza/mateza-opus-ft-v3): a 75M Marian model in `en-rw/` and another in `rw-en/`, continued from Helsinki-NLP OPUS-MT. That repo needs a Hugging Face token that can read it. [facebook/m2m100_418M](https://huggingface.co/facebook/m2m100_418M) has no Kinyarwanda language code, so it is not run.

These are not peer systems for the 61M served model, and they are not in this run: NLLB-200 at 1.3B or 3.3B, MADLAD-400, and any commercial API.

## Models

### FLORES+ devtest, beam 4

Published general-domain chrF++. The served 61M model is 0.38 below the 210M model and 3.92 above v3 on en→rw. Treat that second gap as the same setup only if 46.52 was the full 1,012 sentences with this signature and beam size.

| Model | Size | What it is | en→rw | rw→en |
|---|---|---|---:|---:|
| mateza-marian-en-rw | 61M | Served model | 46.52 | |
| Mateza big Marian | 210M | Larger in-house Marian | 46.90 | |
| [mateza/mateza-opus-ft-v3](https://huggingface.co/mateza/mateza-opus-ft-v3) | 75M per direction | Published Mateza OPUS fine-tune | 42.60 | 40.69 |
| Mateza OPUS-FT v2 | 75M | Continued from v1 with education data and screened NLLB bitext | 40.59 | 39.13 |
| Mateza OPUS-FT v1 | 75M | First fine-tune, on Digital Umuganda data | 36.83 | 36.41 |
| [Helsinki-NLP/opus-mt-en-rw](https://huggingface.co/Helsinki-NLP/opus-mt-en-rw) | about 75M | Untouched OPUS-MT, the model v3 was fine-tuned from | 32.77 | 33.58 |
| [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | 600M | Open multilingual system, about ten times the served model. Score it here before putting a number in this column. | | |

The rw→en figure on the OPUS-MT row is [Helsinki-NLP/opus-mt-rw-en](https://huggingface.co/Helsinki-NLP/opus-mt-rw-en). Report NLLB beside the 61M result, not instead of OPUS-MT. Do not copy an NLLB spBLEU from the FLORES-200 paper into this table.

### Domain set, this folder, beam 4

English→Kinyarwanda against `kin`. Empty cells are not scored yet.

| Model | Health | Education | Finance | Government | All |
|---|---:|---:|---:|---:|---:|
| Helsinki-NLP/opus-mt-en-rw | 35.45 | 34.65 | 25.36 | 29.96 | 31.53 |
| facebook/nllb-200-distilled-600M | 49.82 | 48.70 | 42.54 | 47.59 | 47.32 |
| mateza/mateza-opus-ft-v3 | | | | | |

OPUS-MT and NLLB were scored on Apple MPS. On this set, finance is the low end for both. For OPUS-MT it sits about ten points under health. Education sits with health, and government policy falls in between. NLLB is higher in every domain and still lowest on finance. That is a 600M multilingual model next to a 75M bilingual one, so the gap is not a size-matched verdict on the Mateza family. The family number is the v3 row, once that run is in.
