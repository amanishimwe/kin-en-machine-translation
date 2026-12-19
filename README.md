# Mateza English–Kinyarwanda evaluation

Mateza translates between English and Kinyarwanda. This folder is where we check the models we serve against a mateza family of models.

We look in both directions: English into Kinyarwanda (en→rw) and Kinyarwanda into English (rw→en). Each direction is judged in two ways.

1. **General domain.** chrF++ on the [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) devtest set: 1,012 sentences, `eng_Latn` and `kin_Latn`. FLORES+ is the OLDI release of FLORES. It is a different test from FLORES-200, and chrF++ is a different number from spBLEU, and from the chrF figures on OPUS sets such as JW300 and Tatoeba.
2. **The work the models are actually asked to do.** 1,200 parallel sentences in health, education, finance, and government policy, 300 in each.

This folder scores the domain set, in both directions. The FLORES+ numbers further down are general-domain chrF++, beam 4, same signature. They are not domain scores. OPUS-MT and NLLB-200 600M were re-decoded on the FLORES+ devtest in this folder; those scores are in `results/flores/`. The Mateza FLORES+ rows are the published table and were not re-decoded here. v3 chose its checkpoint on FLORES+ dev and reported devtest once, so devtest stays unused for tuning.

A new Mateza FLORES+ devtest number is reported only when none of those 1,012 English sentences and none of the Kinyarwanda sentences appear in the training data. `overlap.py` compares the normalized sentence, so a change of case or punctuation still counts as a copy. Point it at the training bitext. This folder does not contain that bitext, so the published Mateza rows have not been re-checked against it. `flores.py` does check the devtest against the 1,200 domain sentences. That check found no shared sentence.

```bash
python overlap.py --train /path/to/bitext --flores out/flores/devtest.json
python overlap.py --train /path/to/bitext --domain data/eval --near 0.6 --out results/overlap/<name>.json
```

`overlap.py` reads plain text (one sentence per line, including Moses-style `.en`/`.rw`/`.kin` files), TSV, CSV, JSON and JSONL. TSV and CSV rows are split into columns, so a bitext row `english<TAB>kinyarwanda` counts as two sentences. Before 2026-12-19 it read each TSV/CSV line as one sentence and could not find a copy in that format, so a FLORES+ check run on a TSV bitext before then is not valid. See [AUDIT.md](AUDIT.md).

**The domain set against the public training corpora.** The Mateza models were trained on Digital Umuganda Health, the Rwandan Gazette, the Digital Umuganda MT dataset and mbazaNLP Education, among others. Checked against all four (958,589 sentences, train, validation and test splits), 2 of the 1,200 domain sentences are exact copies and 7 more are near copies, all short legal, public-notice or public-health formulas. The list is in [`results/overlap/domain-vs-public-training.json`](results/overlap/domain-vs-public-training.json). Leaving those 9 sentences out moves no comparison against NLLB-200 by more than 0.11 chrF++ and no step between checkpoints by more than 0.15, and no interval changes from excluding 0 to including it or back ([`results/REFERENCE_BIAS.md`](results/REFERENCE_BIAS.md), section 3). The private training sources (Irembo and RRA web pairs, curated packs) were not checked.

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

`python -m unittest tests.test_score` covers a partial domain, an unknown id, an eval file handed over as a hypothesis, and the reversed direction. The full test list is under [Tests](#tests).

## Running the domain set

Step-by-step instructions for running any model, reading the results and adding new models are in [HOW-TO-RUN.md](HOW-TO-RUN.md).

Generation uses beam size 4. English→Kinyarwanda reads `en`. Kinyarwanda→English reads `kin`. The reference is never shown to the model. A run writes `hypotheses/<name>.jsonl` as it goes, so a stopped run continues from the last finished sentence, then writes `hypotheses/<name>.json` and a score under `results/domain/`. After every run, `report.py` rebuilds [`results/SUMMARY.md`](results/SUMMARY.md).

### The Mateza family, v3 to S6

Seven models, each run in both directions (14 systems). All of them are private: you need a Hugging Face token that can read the `mateza` organisation (`hf auth login`, or `HF_TOKEN` in the environment).

| Short name | Repo | Size | What it is |
|---|---|---|---|
| `mateza-opus-ft-v3` | [mateza/mateza-opus-ft-v3](https://huggingface.co/mateza/mateza-opus-ft-v3) | 75M per direction | OPUS-MT fine-tune, `en-rw/` and `rw-en/` |
| `mateza-marian-61m` | [mateza/mateza-marian-en-rw](https://huggingface.co/mateza/mateza-marian-en-rw) | 61M | Tagged Marian, both directions |
| `mateza-marian-big` | [mateza/mateza-marian-big-en-rw](https://huggingface.co/mateza/mateza-marian-big-en-rw) | 210M | Tagged Marian-big, stage 2 |
| `mateza-marian-s3` | [mateza/mateza-marian-s3-big-en-rw](https://huggingface.co/mateza/mateza-marian-s3-big-en-rw) | 210M | Stage 3 |
| `mateza-marian-s4` | [mateza/mateza-marian-s4-big-en-rw](https://huggingface.co/mateza/mateza-marian-s4-big-en-rw) | 210M | Stage 4 |
| `mateza-marian-s5` | [mateza/mateza-marian-s5-big-en-rw](https://huggingface.co/mateza/mateza-marian-s5-big-en-rw) | 210M | Stage 5 |
| `mateza-marian-s6` | [mateza/mateza-marian-s6-big-en-rw](https://huggingface.co/mateza/mateza-marian-s6-big-en-rw) | 210M | Stage 6, the served model |

A system name is the short name plus the direction, for example `mateza-marian-s6-en-rw` or `mateza-marian-s6-rw-en`. `python translate.py --list` prints them all.

The tagged models translate both ways with one set of weights. Two tags in front of the input pick the direction: `<src_en> <tgt_rw> … </s>` or `<src_rw> <tgt_en> … </s>`. `translate.py` adds them; the text itself is never changed. Every system here uses plain beam 4. The repos' own `translator.py` has a "best" mode (reranked candidates plus output checks) that the service uses. It is not what this table measures.

```bash
pip install -r requirements-translate.txt
hf auth login                                   # a token that can read the mateza organisation

python translate.py --mateza --smoke 5          # 1. check: 5 sentences per domain, every model, both directions (a few minutes)
python translate.py --mateza                    # 2. the full run: 14 systems x 1,200 sentences
python translate.py mateza-marian-s6-en-rw      # or one system at a time
python report.py --baseline mateza-marian-s5    # rebuild SUMMARY.md against another baseline
```

- **Device:** CUDA if there is one, then Apple Metal, then the CPU. `--device cpu` forces the CPU. On a 4-core CPU the full family takes about 1.5 hours; on a GPU it takes a few minutes.
- **Disk:** the seven models are about 6 GB of downloads. Set `HF_HOME` to a disk with room if your home disk is small.
- **The smoke check** writes to `out/smoke/` (ignored by git) and prints the first sentence of each system. It scores nothing.
- **Re-running:** delete `hypotheses/<name>.jsonl` and `hypotheses/<name>.json` to translate a system again. Otherwise the finished sentences are reused.

### Public baselines

```bash
# English → Kinyarwanda
python translate.py opus-mt-en-rw
python translate.py nllb-200-distilled-600M

# Kinyarwanda → English
python translate.py opus-mt-rw-en
python translate.py nllb-200-distilled-600M-rw-en
```

`python translate.py --all` runs the two public English→Kinyarwanda models. [facebook/m2m100_418M](https://huggingface.co/facebook/m2m100_418M) has no Kinyarwanda language code, so it is not run. v1 and v2 of the OPUS fine-tune are not separate checkpoints, so v3 stands for them.

### Tests

```bash
python -m unittest tests.test_score tests.test_overlap tests.test_bias tests.test_verify_decode
python -m unittest tests.test_translate          # needs requirements-translate.txt
```

These are not peer systems for the served model, and they are not in this run: NLLB-200 at 1.3B or 3.3B, MADLAD-400, and any commercial API.

## Models

### FLORES+ devtest, beam 4

General-domain chrF++, 1,012 sentences. OPUS-MT and NLLB-200 600M in the table below are a fresh decode from `python flores.py`, beam 4, Apple MPS, written to `results/flores/`. OPUS-MT landed on the published figures. NLLB-200 600M had no published cell; 43.92 en→rw and 51.44 rw→en are this decode. None of the 1,012 sentences appear in the domain set.

The Mateza rows are the published figures from earlier rounds. They were not re-decoded here, and `overlap.py` has not been run on the training bitext. The served model is now stage 6 (`mateza-marian-s6`), which is not in this table. The 61M model was the served model then. It is 0.38 below the 210M model and 3.92 above v3 on en→rw. Treat that second gap as the same setup only if 46.52 was the full 1,012 sentences with this signature and beam size.

| Model | Size | What it is | en→rw | rw→en |
|---|---|---|---:|---:|
| mateza-marian-en-rw | 61M | Served model at the time | 46.52 | |
| Mateza big Marian | 210M | Larger in-house Marian | 46.90 | |
| [mateza/mateza-opus-ft-v3](https://huggingface.co/mateza/mateza-opus-ft-v3) | 75M per direction | Published Mateza OPUS fine-tune | 42.60 | 40.69 |
| Mateza OPUS-FT v2 | 75M | Continued from v1 with education data and screened NLLB bitext | 40.59 | 39.13 |
| Mateza OPUS-FT v1 | 75M | First fine-tune, on Digital Umuganda data | 36.83 | 36.41 |
| [Helsinki-NLP/opus-mt-en-rw](https://huggingface.co/Helsinki-NLP/opus-mt-en-rw) | about 75M | Untouched OPUS-MT, the model v3 was fine-tuned from | 32.77 | 33.58 |
| [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | 600M | Open multilingual system. Measured in this folder on the FLORES+ devtest. | 43.92 | 51.44 |

The rw→en figure on the OPUS-MT row is [Helsinki-NLP/opus-mt-rw-en](https://huggingface.co/Helsinki-NLP/opus-mt-rw-en). Keep OPUS-MT in the table when NLLB is reported. Do not copy an NLLB spBLEU from the FLORES-200 paper into this table. The 61M and 210M cells are published figures. The NLLB cells are the decode in `results/flores/`.

### Domain set, this folder, beam 4

Scored with `translate.py` and `score.py` as above. [`results/SUMMARY.md`](results/SUMMARY.md) has the same numbers with a 95% paired-bootstrap interval against NLLB-200 600M. The Mateza runs were on a 4-core CPU; OPUS-MT and NLLB on Apple MPS.

**English → Kinyarwanda, against `kin`**

| Model | Health | Education | Finance | Government | All |
|---|---:|---:|---:|---:|---:|
| Helsinki-NLP OPUS-MT | 35.45 | 34.65 | 25.36 | 29.96 | 31.53 |
| facebook/nllb-200-distilled-600M | 49.82 | 48.70 | 42.54 | 47.59 | 47.32 |
| mateza-opus-ft-v3 (75M per direction) | 48.41 | 46.04 | 42.53 | 43.65 | 45.19 |
| mateza-marian-61m (61M) | 54.64 | 51.57 | 48.35 | 50.75 | 51.40 |
| mateza-marian-big (210M) | 55.84 | 52.59 | 48.76 | 51.30 | 52.19 |
| mateza-marian-s3 (210M) | 56.72 | 53.26 | 49.41 | 52.38 | 53.02 |
| mateza-marian-s4 (210M) | 56.99 | 53.72 | 49.83 | 52.34 | 53.28 |
| mateza-marian-s5 (210M) | 57.73 | 54.33 | 50.73 | 52.97 | 54.00 |
| **mateza-marian-s6 (210M), served** | 57.82 | 54.89 | 51.72 | 53.88 | 54.63 |

**Kinyarwanda → English, against `en`**

| Model | Health | Education | Finance | Government | All |
|---|---:|---:|---:|---:|---:|
| Helsinki-NLP OPUS-MT | 36.73 | 35.95 | 31.46 | 32.33 | 34.15 |
| facebook/nllb-200-distilled-600M | 54.23 | 49.49 | 49.59 | 48.22 | 50.30 |
| mateza-opus-ft-v3 (75M per direction) | 44.24 | 42.52 | 40.60 | 39.57 | 41.69 |
| mateza-marian-61m (61M) | 51.26 | 46.80 | 47.63 | 48.20 | 48.46 |
| mateza-marian-big (210M) | 52.76 | 47.79 | 48.02 | 49.17 | 49.43 |
| mateza-marian-s3 (210M) | 53.66 | 48.86 | 48.95 | 50.41 | 50.48 |
| mateza-marian-s4 (210M) | 53.86 | 49.10 | 49.48 | 50.93 | 50.85 |
| mateza-marian-s5 (210M) | 55.89 | 49.99 | 50.34 | 52.22 | 52.11 |
| **mateza-marian-s6 (210M), served** | 55.20 | 50.64 | 51.00 | 52.18 | 52.25 |

- **The family improves at every stage**, in both directions: en→rw goes from 45.19 (v3) to 54.63 (S6), rw→en from 41.69 to 52.25.
- **Against NLLB-200 600M** (about three times the size of the 210M models): S6 is +7.3 en→rw and +2.0 rw→en, and both intervals exclude 0. v3 is below NLLB in both directions. The 61M model is above it en→rw and below it rw→en.
- **Finance is the hardest domain in English → Kinyarwanda** for every system (S6: 51.72 on finance, 57.82 on health). In Kinyarwanda → English the domains sit closer together, and health is the easiest.
- **S5 to S6** (`python report.py --baseline mateza-marian-s5`): en→rw +0.63 [+0.31, +0.95], a real gain; rw→en +0.14 [-0.16, +0.45], not a reliable difference. Within one domain, gaps of one or two points are not stable.

### Read the English → Kinyarwanda lead with the reference bias

The `kin` references were post-edited from Google Translate drafts, and the Mateza models write much like Google: S6 scores 66.59 chrF++ against the Google draft and 54.63 against the reference, and 30 of its outputs are identical to the draft. NLLB-200 600M scores 48.29 against the draft and matches it 0 times. Because the reference keeps some of Google's wording, part of the en→rw lead over NLLB comes from that likeness rather than from translation quality alone. `python bias.py` measures it; the full tables are in [`results/REFERENCE_BIAS.md`](results/REFERENCE_BIAS.md).

| Sentences, by how far the curator moved the draft | n | S6 vs NLLB-200 600M, en→rw |
|---|---:|---:|
| All | 1,200 | +7.31 [+6.51, +8.16] |
| Draft-to-reference sentence chrF++ below 60 | 748 | +5.62 [+4.77, +6.53] |
| below 50 (heavily rewritten) | 475 | +3.58 [+2.54, +4.68] |
| below 40 (most rewritten) | 202 | +1.30 [−0.08, +2.90] |

The lead shrinks as the reference moves away from Google, and on the 202 most rewritten sentences the interval includes 0. Report the en→rw comparison with NLLB together with this table. Kinyarwanda → English is scored against the original English, which is not a draft, so S6's +1.96 [+1.24, +2.63] there is not affected by this bias.

### Decode check

`python verify_decode.py` re-translates 40 sentences (10 per domain, all twelve topics) with six systems and compares each with the committed file. On 2026-12-19, on a CPU, all 240 re-translations were identical to the committed hypotheses, including OPUS-MT and NLLB, which were first decoded on Apple MPS. The record is [`results/analysis/decode_check.json`](results/analysis/decode_check.json).
