# Audit of the domain evaluation, 2026-12-19

This file records an independent check of the experiment behind the paper *Domain-Sensitive Evaluation of English–Kinyarwanda Machine Translation*: what was checked, how, what was found, what was fixed, and what is still open. Every result below can be re-run with the command next to it.

**Scope.** Commit `7b45835` ("new chanages") on `main`: the 1,200-sentence domain set, the 18 committed hypothesis files (9 systems × 2 directions), their scores, `results/SUMMARY.md`, the FLORES+ re-decodes, and the scripts that produced them. The fixes are on the branch `fix/eval-audit`.

**Short answer.** The numbers are right and reproducible. The committed translations are what the models produce. Two tools had bugs (`overlap.py`), now fixed. One finding changes how the English→Kinyarwanda result must be reported: the references favour systems that write like Google Translate, and the Mateza models do (section 4).

## 1. Is every number right?

| Check | How | Result |
|---|---|---|
| Unit tests and self-check | `python -m unittest tests.test_score tests.test_overlap`, `python score.py check`, `python score.py self-check` | All pass |
| Every score in `results/domain/` | Rescored all 18 hypothesis files with sacrebleu 2.6.0 directly, not through `score.py` | All 90 values (4 domains + all, × 18) identical to 0.00 |
| README and paper tables | Compared every cell of the README tables and Tables 1, 3, 5, 6, 7, 8, 9, 10, 11 of the paper with the recomputed values | All match |
| Bootstrap intervals (`report.py`, paper Tables 7 and 8) | Re-implemented the paired bootstrap; also re-ran it with a different seed (12345) | Same intervals with seed 0; within ±0.03 with seed 12345 |
| Hypothesis files | All 1,200 ids present, no empty output, `.jsonl` equals `.json`, every `meta.json` says beam 4 | All pass |
| Decoding settings in the paper (section 3.4) | Read `generation_config.json` of both OPUS-MT models; `meta.json` of every run | OPUS-MT en→rw default beam 4, rw→en default beam 6 (overridden to 4); Mateza on CPU with torch `2.15.0+cu132`, public models on MPS with torch `2.15.0`, as stated |
| Tagged input format | Compared `translate.py` with `translator.py` in the `mateza-marian-s6-big-en-rw` repo | Same: `<src_X> <tgt_Y>` + tokens + `</s>`, 256-token cap |

## 2. Are the committed translations what the models produce?

`python verify_decode.py --device cpu` re-translates 40 sentences (10 per domain, covering all twelve topics) with six systems, using the same code path as `translate.py`, and compares every sentence with the committed file.

| System | Identical | Sample chrF++, committed | Sample chrF++, re-decoded |
|---|---:|---:|---:|
| mateza-opus-ft-v3-en-rw | 40/40 | 46.61 | 46.61 |
| mateza-marian-61m-en-rw | 40/40 | 53.68 | 53.68 |
| mateza-marian-s6-en-rw | 40/40 | 56.03 | 56.03 |
| mateza-marian-s6-rw-en | 40/40 | 56.97 | 56.97 |
| opus-mt-en-rw | 40/40 | 30.91 | 30.91 |
| nllb-200-distilled-600M | 40/40 | 49.55 | 49.55 |

All 240 re-translations are identical, including OPUS-MT and NLLB, which were first decoded on Apple MPS and here on a CPU. The record is `results/analysis/decode_check.json`.

## 3. Is the test set in the training data?

The Mateza models were trained on in-domain public data (from the `mateza-marian-en-rw` model card): Digital Umuganda Health (60,073 pairs), the Rwandan Gazette (149,314, legal/government), mbazaNLP Education (19,124), the Digital Umuganda MT dataset, and others. Stages 5–6 added Irembo and RRA web pairs.

`python overlap.py --train <the four corpora> --domain data/eval --near 0.6 --out results/overlap/domain-vs-public-training.json` checked the 1,200 domain sentences (English and curated Kinyarwanda) against all four public corpora, train, validation and test splits together: 958,589 sentences.

- **Exact copies:** 2, both Gazette boilerplate (`government_policy.legal_admin.010`, "This law comes into force on the day of its publication…", and `.011`, "All prior provisions contrary to this law are hereby repealed.").
- **Near copies** (60% or more of the word 5-grams found in training): 7 more, all short legal, public-notice or public-health formulas.
- **Effect:** leaving the 9 sentences out moves no comparison against NLLB-200 (paper Table 7) by more than 0.11 chrF++ and no step between checkpoints (paper Table 8) by more than 0.15, and no interval changes from excluding 0 to including it or back (`results/REFERENCE_BIAS.md`, section 3).
- **Not checked:** the private sources (Irembo/RRA web pairs, curated packs) and Kira-Floris `expert_en_rw`, TICO-19, Wikimedia, SMOL. The FLORES+ devtest has still not been checked against any Mateza training data.

To fetch the four public corpora: `hf download <repo> --repo-type dataset --local-dir <dir>` for `DigitalUmuganda/NMT_Health_parallel_data_en_kin`, `DigitalUmuganda/NMT_Rwandan-Gazette_parallel_data_en_kin`, `DigitalUmuganda/kinyarwanda-english-machine-translation-dataset` and `mbazaNLP/NMT_Education_parallel_data_en_kin`.

## 4. Finding: the references favour Google-like output

The `kin` references were post-edited from Google Translate drafts. The paper says so (Limitations, Ethical Statement) but does not measure the effect. `python bias.py` does, from the committed hypotheses only. Full tables: `results/REFERENCE_BIAS.md`.

- **The Mateza models write like Google.** S6 scores 66.59 chrF++ against the Google draft and 54.63 against the reference; 30 outputs are identical to the draft. NLLB-200 600M: 48.29 against the draft, 0 identical. S6 reproduces Google's errors word for word, for example "funga umunwa" ("close your mouth") for "cover your mouth", and missing apostrophes ("byigituntu", "mucyumba").
- **The English→Kinyarwanda lead over NLLB shrinks where the curators rewrote the draft.** Sentences are grouped by the sentence chrF++ between draft and reference: a low value means the curator moved the reference away from Google.

  | Sentences | n | S6 vs NLLB, en→rw | 61M vs NLLB, en→rw |
  |---|---:|---:|---:|
  | All | 1,200 | +7.31 [+6.51, +8.16] | +4.08 [+3.35, +4.89] |
  | draft-to-reference below 60 | 748 | +5.62 [+4.77, +6.53] | +2.95 [+2.06, +3.78] |
  | below 50 | 475 | +3.58 [+2.54, +4.68] | +1.39 [+0.41, +2.37] |
  | below 40 | 202 | +1.30 [−0.08, +2.90] | −0.34 [−1.85, +1.31] |

  On the 202 most rewritten sentences no Mateza model is reliably above NLLB. The smaller subset widens the interval, but the point estimate falls as well.
- **Kinyarwanda→English is not affected** by this bias: its reference is the original English. S6's +1.96 [+1.24, +2.63] over NLLB there is the cleaner comparison.
- **Comparisons between Mateza stages are less exposed** (S3 to S6 are all 65–67 chrF++ against the draft), but not immune.

What it means for the paper: "stage 6 outperforms NLLB-200 600M into Kinyarwanda" holds on the full set and at the 50 cut-off, but its size (+7.31) is roughly halved on heavily rewritten sentences and not reliable on the most rewritten ones. It must be reported with that table. See `PAPER_REVISIONS.md` next to the paper.

## 5. Bugs fixed on `fix/eval-audit`

| Bug | Effect | Fix | Test |
|---|---|---|---|
| `overlap.py` read each TSV/CSV line as one sentence | A bitext stored as `english<TAB>kinyarwanda` never matched a test sentence. A TSV containing the exact test pair was reported "absent from the training data". | Split TSV/CSV rows into columns; compare each column | `test_tsv_bitext_columns_are_compared_one_by_one`, `test_tsv_with_a_header_and_an_id_column`, `test_csv_bitext_with_quoted_commas`, `test_clean_tsv_passes` |
| `overlap.py` skipped `.rw` files | The Kinyarwanda side of a Moses-style `train.en`/`train.rw` pair was ignored | Added `.rw`, `.eng_Latn`, `.kin_Latn` | `test_moses_style_rw_file_is_read` |
| `overlap.py` stopped on a non-UTF-8 byte | The Digital Umuganda corpora contain stray Windows-1252 bytes (0x92); the check crashed with a traceback and checked nothing | Replace undecodable bytes; one bad byte changes one sentence | `test_non_utf8_bytes_do_not_stop_the_check` |
| `overlap.py` read download-tool metadata | Files in `.cache/` (Hugging Face) were read as training text | Skip hidden folders | `test_hidden_folders_are_not_training_data` |
| `overlap.py` could only check FLORES+ | The domain set itself could not be checked against training data | `--domain data/eval`, `--near SHARE`, `--out FILE` | `test_domain_set_can_be_checked`, `test_out_records_exact_and_near_copies` |

Each test was written first and seen to fail before the fix. Any FLORES+ contamination check run with `overlap.py` on TSV or CSV data before this branch is not valid and must be re-run.

## 6. Added on `fix/eval-audit`

| File | What it is |
|---|---|
| `bias.py`, `tests/test_bias.py` | The reference-bias analysis of section 4. Writes `results/REFERENCE_BIAS.md` and `results/analysis/reference_bias.json`. Its full-set intervals equal `report.py`'s. |
| `verify_decode.py`, `tests/test_verify_decode.py` | The decode check of section 2. Writes `results/analysis/decode_check.json`. |
| `results/overlap/domain-vs-public-training.json` | The training-overlap findings of section 3. |
| `AUDIT.md` | This file. |

README and HOW-TO-RUN were updated to match.

## 7. Still open

1. **FLORES+ contamination.** Run `overlap.py --flores out/flores/devtest.json` on the actual Mateza training bitext before reporting any Mateza FLORES+ number as uncontaminated.
2. **Mateza on FLORES+.** The paper's motivation is that FLORES+ misleads about applied domains. No Mateza model has a FLORES+ score under this protocol, so the paper does not test that claim. Re-decoding S6 (and ideally the 61M model) on FLORES+ with `flores.py` would take about an hour on a CPU.
3. **Private training data.** The test set was not checked against the Irembo/RRA web pairs or the curated packs.
4. **Reference independence.** The cleanest fix for section 4 is a set of references translated from the English alone, for at least a sample. Scoring existing hypotheses against new references needs no new translation.

## How to re-run everything

```bash
pip install -r requirements-translate.txt
python -m unittest tests.test_score tests.test_overlap tests.test_bias tests.test_verify_decode tests.test_translate
python score.py self-check
python report.py                    # results/SUMMARY.md
python bias.py                      # results/REFERENCE_BIAS.md (needs results/overlap/domain-vs-public-training.json)
python verify_decode.py --device cpu   # needs a Hugging Face token that can read the mateza organisation
```
