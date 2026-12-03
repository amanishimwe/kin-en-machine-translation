# Mateza English–Kinyarwanda evaluation

This repository holds the domain test sources and the comparison used to judge the served English→Kinyarwanda model against smaller and earlier Mateza systems, and against public models of a similar size.

The general-domain number is chrF++ on [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) devtest: 1,012 sentences, English (`eng_Latn`) into Kinyarwanda (`kin_Latn`). FLORES+ is the OLDI release of FLORES. It is not interchangeable with FLORES-200, and chrF++ is not interchangeable with spBLEU or with the chrF scores on OPUS test sets such as JW300 or Tatoeba.

Score with sacrebleu chrF++:

```bash
sacrebleu ref.kin_Latn -i hyp.kin_Latn -m chrf --chrf-word-order 2
```

The signature used for the published OPUS-FT v3 table is `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`, beam 4. Put a new model in that table only after it has been run the same way. A score on a 100-sentence sample, or with greedy decoding, is not the same result.

## Models

| Model | Parameters | What it is | en→rw chrF++ |
|---|---:|---|---:|
| mateza-marian-en-rw | 61M | Served model | 46.52 |
| Mateza big Marian | 210M | Larger in-house Marian | 46.90 |
| [mateza/mateza-opus-ft-v3](https://huggingface.co/mateza/mateza-opus-ft-v3) | 75M per direction | Earlier fine-tune of OPUS-MT. The published full-devtest beam-4 score is 42.60 en→rw and 40.69 rw→en (mean 41.65). | 42.60 |

On the numbers above, the served 61M model is 0.38 chrF++ below the 210M model and 3.92 chrF++ above the published v3 en→rw score. Treat the second gap as real only if 46.52 was measured on the full 1,012-sentence devtest with the same signature and beam size. v3 selected checkpoints on FLORES+ dev and reported devtest once, so devtest must stay unused for tuning.

v3 is a Marian Transformer with 6 encoder layers, 6 decoder layers, and width 512, fine-tuned from Helsinki-NLP OPUS-MT. The 61M and 210M figures are the served and larger Marian systems in this evaluation.

## Small models to compare against

Use these as the external baselines. The first three already have a FLORES+ devtest chrF++ from the [v3 model card](https://huggingface.co/mateza/mateza-opus-ft-v3), beam 4, so they can sit in the same table. The last two are the open models a reader will expect to see, and they are larger than 75M, so leave the cell empty until you score them yourself. Do not copy an NLLB spBLEU from the FLORES-200 paper into this column.

| Model | Size | Why it is here | en→rw chrF++ on this setup |
|---|---|---|---:|
| [Helsinki-NLP/opus-mt-en-rw](https://huggingface.co/Helsinki-NLP/opus-mt-en-rw) | Same Marian family as v3, about 75M | Public model v3 was fine-tuned from. This is the small-model baseline that matters. | 32.77 |
| Mateza OPUS-FT v1 | 75M | Same model, first fine-tune, on Digital Umuganda data. Shows how much of the gain is data rather than size. | 36.83 |
| Mateza OPUS-FT v2 | 75M | Continued from v1 with education data and screened NLLB bitext. | 40.59 |
| [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | 600M | The usual open multilingual system for Kinyarwanda (`kin_Latn`). About ten times the served model. Report it beside the 61M result, not instead of OPUS-MT. | — |
| [facebook/m2m100_418M](https://huggingface.co/facebook/m2m100_418M) | 418M | Older many-to-many model. Optional. Useful only if you want a second multilingual system that is still far smaller than NLLB-54B. | — |

Skip these as peer systems for the 61M model: NLLB-200 at 1.3B or 3.3B, MADLAD-400, and any commercial API. They answer a different question. Also skip the chrF numbers printed on the OPUS-MT card for JW300 (33.3 BLEU, chrF 0.569) and Tatoeba. Those are a different metric and a different test set.

The rw→en column, when you need it, is already measured for the small OPUS line on the same devtest: untouched OPUS-MT 33.58, v1 36.41, v2 39.13, v3 40.69.

## Domain test

`data/eval/` is a separate English source set for health, education, finance, and government policy. It is not FLORES+, and it has no scores yet.

| File | Sentences | Topics (100 each) |
|---|---:|---|
| `data/eval/health.json` | 300 | patient information, clinic instructions, public health |
| `data/eval/education.json` | 300 | classroom, assessment, policy |
| `data/eval/finance.json` | 300 | banking, mobile money, informal SMS |
| `data/eval/government_policy.json` | 300 | public notices, legal and administrative text, policy |

Each record has `id`, `domain`, `topic`, `en`, `kin_draft`, and `kin`. The 1,200 English sentences are unique (18,946 words, mean 15.8 words). `kin_draft` is a Google Translate draft. `kin` is empty until a curator rewrites or accepts that draft. Score models against `kin` only. Do not put Google Translate in the results table: the references were edited from its output, so a comparison with Google would favor Google. In the paper, say that the references are post-edited from Google Translate, not translations made from the English alone.

After the references exist, score each domain on its own as well as the full 1,200 lines. A difference of one or two chrF++ points inside a single domain of 300 sentences is too small to treat as a stable result.
