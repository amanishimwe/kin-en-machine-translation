# Domain-Sensitive Evaluation of English–Kinyarwanda Machine Translation

## Abstract

General-domain benchmarks do not show how English–Kinyarwanda systems behave on the text they are asked to translate. We evaluate nine systems in both directions on 1,200 sentences, 300 in each of health, education, finance, and government policy. The metric is corpus chrF++ from sacrebleu 2.6.0 with word order 2 and beam size 4, under one fixed signature. English–Kinyarwanda is scored against a curated Kinyarwanda reference, and Kinyarwanda–English against English. The references were post-edited from a machine draft, and that draft is excluded from the comparison. The served stage-6 model scores 54.63 chrF++ into Kinyarwanda and 52.25 into English. NLLB-200 600M scores 47.32 and 50.30, and OPUS-MT scores 31.53 and 34.15. Finance is the weakest English-to-Kinyarwanda domain for every system. Paired bootstrap intervals place stage 6 above NLLB-200 in both directions. From stage 5 to stage 6 the gain is reliable into Kinyarwanda; into English the interval includes zero. These figures describe the domain set. A separate FLORES+ decode of the two public models is reported apart from them.

## 1 Introduction

English–Kinyarwanda translation is used for health instructions, classroom materials, financial messages, and government notices. A person following a dosage, a school reading a timetable, or a customer opening an account needs the translation of that sentence, not a score on encyclopedia prose. Public test sets answer a different question. FLORES+ measures general-domain translation on 1,012 sentences. It is the Open Language Data Initiative release of FLORES, and it is a different test from FLORES-101 (Goyal et al., 2022) and from FLORES-200 (NLLB Team, 2022). A chrF++ score on that set is likewise a different quantity from spBLEU, and from the chrF figures reported on OPUS collections such as JW300 and Tatoeba (Popović, 2015, 2017; Post, 2018).

Earlier Mateza checkpoints have published FLORES+ numbers. Those numbers place an untouched OPUS-MT model, then two rounds of fine-tuning, then a 61-million-parameter Marian model close to a 210-million-parameter model. They do not say which of the four applied domains is difficult. They do not say whether a later training stage moved the output on the text the service is asked to translate. Stage 6, the checkpoint served now, does not appear in that published table at all.

We evaluate the applied question on a 1,200-sentence set, with 300 sentences in each of four domains, in both directions. Scoring is corpus chrF++ with the signature used for the published Mateza FLORES+ results, and decoding is beam search with beam size 4. The comparison covers the untouched OPUS-MT models (Tiedemann and Thottingal, 2020), the distilled 600M NLLB-200 model (NLLB Team, 2022), a 75M fine-tune of OPUS-MT, and a line of in-house Marian models that ends in the checkpoint served now. Every comparison that we treat as a result on the full set is accompanied by a 95% paired bootstrap interval.

The contributions of this paper are:

1. A domain evaluation set for English–Kinyarwanda, together with an account of how its Kinyarwanda references were curated and how far those references moved from the draft they started from.
2. A scoring protocol that emits a number only for the locked chrF++ signature, and that scores a domain only when all 300 of its hypotheses are present.
3. Bidirectional results for nine systems on the full set, with paired-bootstrap intervals both against NLLB-200 and between successive Mateza checkpoints.
4. A domain analysis: finance is the weakest English-to-Kinyarwanda domain for every system, and two of the later training steps have intervals that include zero.

## 2 Related Work

Character n-gram F-score was introduced as chrF (Popović, 2015). The score averages character n-gram precision and recall, and it was proposed in part because character overlap remains informative when a target language is morphologically rich and a single affix can change the word form. chrF++ adds word n-grams of order 2 to that average (Popović, 2017). The word component penalizes reorderings and missing content words that pure character overlap can absorb. sacrebleu fixes the implementation and prints a signature string so that a reported score can be reproduced (Post, 2018). We use that discipline here. A change of sacrebleu version, of word order, or of case handling would be a different result, so the scorer refuses to emit a number unless the signature matches the one in Section 3.

FLORES-101 established a many-to-many evaluation set for low-resource translation, built from English Wikipedia sentences and professional translations (Goyal et al., 2022). FLORES-200 extended that program and is the benchmark associated with NLLB (NLLB Team, 2022). FLORES+ is a later release of the same family. All three are general-domain tests. They are the right instrument for asking whether a model handles the kind of prose found in reference benchmarks. They are the wrong instrument, used alone, for asking whether a model handles a dosage, a mobile-money warning, or a sector-office notice. We treat a FLORES+ devtest score as evidence about general-domain text, and a score on our 1,200 sentences as evidence about four applied domains. Mixing the two, or copying an spBLEU figure from the FLORES-200 paper into a chrF++ table, would not be a comparison.

OPUS-MT provides bilingual Marian models trained on the OPUS collection (Tiedemann and Thottingal, 2020). M2M-100 is a many-to-many Transformer (Fan et al., 2021). Its language list has no Kinyarwanda code, so it cannot be scored on this pair, and we do not include it as an empty row. NLLB-200 covers Kinyarwanda inside a massively multilingual model, including a distilled 600M checkpoint that is small enough to decode on a single machine (NLLB Team, 2022). Domain mismatch has long been recognized as a separate failure mode from general-domain quality: a system can be strong on the test distribution it was tuned toward and weak on the text a user actually submits (Koehn and Knowles, 2017). The measurements below ask how large that mismatch is for this language pair, under one metric, one beam size, and one signature.

## 3 Methodology

### 3.1 Composition

The set contains 1,200 parallel sentences, 300 in each of four domains. The 1,200 English sentences are unique. They contain 18,945 words. The mean is 15.79 words, and the longest sentence is 30 words. The Kinyarwanda references contain 16,303 words, a mean of 13.59. Kinyarwanda references are shorter in word count than their English sources in every domain, which is expected for an agglutinative target and is not itself a quality signal. Table 1 gives the length of each domain.

**Table 1.** Length of the evaluation set. Means are words per sentence. The range is the shortest and longest sentence in that domain.

| Domain | English words | Mean (range) | Kinyarwanda words | Mean (range) |
|---|---:|---:|---:|---:|
| Health | 4,583 | 15.28 (5–25) | 4,102 | 13.67 (4–26) |
| Education | 4,800 | 16.00 (7–28) | 4,183 | 13.94 (6–24) |
| Finance | 4,356 | 14.52 (2–29) | 3,604 | 12.01 (2–31) |
| Government policy | 5,206 | 17.35 (6–30) | 4,414 | 14.71 (3–31) |
| All 1,200 | 18,945 | 15.79 (2–30) | 16,303 | 13.59 (2–31) |

Government policy is the longest domain in both languages. Finance is the shortest. Its mean sits about three English words below government policy.

Each domain is divided into three topics of 100 sentences (Table 2). The topics are the reason the set exists. Health covers what a patient is told, what a clinic tells the patient to do, and what a public-health message says. Education covers the classroom, assessment, and school policy. Finance covers banking, mobile money, and the short informal messages that travel by SMS. Government policy covers public notices, legal and administrative text, and policy statements. A single domain score therefore mixes three registers. We report the domain, not the topic. One hundred sentences is below the grain at which we would trust a topic-sized gap of one or two points.

**Table 2.** Topics in each domain. Each topic contributes 100 sentences.

| Domain | Topics |
|---|---|
| Health | Patient information, clinic instructions, public health |
| Education | Classroom, assessment, policy |
| Finance | Banking, mobile money, informal SMS |
| Government policy | Public notices, legal and administrative text, policy |

### 3.2 How the references were written

Each record has an identifier, a domain, a topic, an English sentence (`en`), a curated Kinyarwanda sentence (`kin`), and a machine draft (`kin_draft`). The draft is the Google Translate output a curator started from. The reference is the sentence the curator accepted or rewrote. The references are post-edited translations. They began as a commercial draft and were then edited, rather than being produced from the English alone.

A health item shows the kind of edit the curation makes. The English source is “Take one tablet twice a day after meals for seven days.” The draft is “Fata ibinini rimwe kumunsi nyuma yo kurya iminsi irindwi.” The curated reference is “Fata ikinini kimwe kabiri ku munsi nyuma yo kurya mu gihe cy'iminsi irindwi.” The draft uses a plural tablet and does not carry “twice a day.” The reference restores the count, the frequency, the singular, and the seven-day span. That is the reference every system is scored against.

Because the references were edited from one commercial system, a comparison against that system would favor it. Google is therefore excluded. The draft is stored so that the edit can be inspected. It is never shown to a model, and it is never the reference. Table 3 measures the distance between draft and reference with the same chrF++ signature used for systems. The draft, scored as if it were a hypothesis, reaches 55.65 on the full set. It does not reach 100 on any domain. Education is the closest draft (61.80) and finance is the furthest (50.20). This table describes the references. It is not a system result, and the draft does not enter Section 4.

**Table 3.** chrF++ of the Google draft against the curated Kinyarwanda reference. The draft is not a system in the evaluation.

| Domain | Draft against `kin` |
|---|---:|
| Health | 57.28 |
| Education | 61.80 |
| Finance | 50.20 |
| Government policy | 52.63 |
| All 1,200 | 55.65 |

Finance is both the domain where curation moved the text the most and the domain where every system later scores lowest into Kinyarwanda. We report those two facts side by side. We do not treat the draft distance as the cause of the system gap. A reference that differs from a commercial draft can be easier or harder for a given model, and this paper does not separate those effects.

### 3.3 Checks before scoring

Before any system is scored, an automatic check requires 1,200 records, the expected topics, unique identifiers, unique English sentences, and a non-empty English sentence, Kinyarwanda reference, and draft on every line. Surrounding whitespace is stripped. Two finance references had a leading space. That space was removed before the runs reported here. After that removal, the same check passes on the files that produced the tables.

### 3.4 Metric

We report corpus chrF++ (Popović, 2017) as computed by sacrebleu 2.6.0 (Post, 2018). Character order is 6. Word order is 2, which is what distinguishes chrF++ from chrF. Case is mixed. Effective match order is on, so a sentence is not credited for n-gram orders it is too short to contain. Whitespace is removed when character n-grams are extracted, so the score does not depend on how the Kinyarwanda apostrophe was spaced. There is one reference. The signature is:

```text
nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0
```

This is the signature of the published OPUS-FT v3 FLORES+ results. The scorer checks the installed sacrebleu version and the signature string, and it refuses the run when either differs.

The library call and the command-line call `sacrebleu -m chrf --chrf-word-order 2` agree on the education reference scored as its own hypothesis: both return 100.00 and this signature. A hypothesis that copies `kin` scores 100.00 on every domain and on the full set. Scoring the Google draft against `kin` does not return 100, which confirms that the reference field in use is `kin` rather than the draft. Changing a single hypothesis moves the full-set score, so the aggregate is not stuck at a constant.

Hypotheses are aligned to references by identifier. The order of lines in a file does not affect the number. A domain is scored when all 300 of its hypotheses are present. The 1,200-sentence score is produced only when all four domains are complete. A partial domain, an unknown identifier, an empty hypothesis, or an evaluation file submitted in place of a hypothesis file is rejected. Every hypothesis file behind the tables in Section 4 has 1,200 non-empty lines.

The column labeled All is one corpus chrF++ on the 1,200 sentences. It is the score sacrebleu returns for that list. It is not the mean of the four domain scores. A domain with shorter sentences does not cast an equal vote with a domain whose n-gram counts are larger. Readers who average the four domain cells will not recover the All column, and should not try.

### 3.5 What counts as a difference

On a single domain of 300 sentences, a gap of one or two chrF++ points is too small to treat as a stable result. We still print the domain scores, because the pattern across domains is large enough to read. We do not narrate a one-point difference inside one domain as a finding.

On the full set we report a 95% paired bootstrap interval. The procedure draws 1,000 resamples of the 1,200 sentence pairs with replacement, using seed 0, and recomputes the corpus difference on each resample. The interval is the 2.5th and 97.5th percentiles of those differences. An interval that includes zero is not treated as a reliable difference. Pairing matters: both systems are scored on the same resampled sentences, so the interval is for the difference, not for each score alone. The same procedure produces the comparison against NLLB-200 and the step from each Mateza checkpoint to the next.

### 3.6 Decoding

Every number in the domain tables is decoded with beam size 4. A 100-sentence sample, or a greedy decode, is a different experiment and is not entered in the tables. For the Marian checkpoints, beam size 4 is also the value stored in the generation configuration. For NLLB-200, the first generated token is forced to the target language identifier, `kin_Latn` when the target is Kinyarwanda and `eng_Latn` when the target is English. Without that forced token the multilingual model is not committed to the language of the reference. For the tagged Marian models, the source and target language tags are placed in front of the source text, as `<src_en> <tgt_rw>` or `<src_rw> <tgt_en>`. The source text itself is unchanged. One set of weights then serves both directions. The tags are how the direction is chosen.

The public baselines were decoded on Apple Metal (MPS) with torch 2.15.0 and transformers 5.27.0. The Mateza family was decoded on a 4-core CPU with torch 2.15.0 and the same beam size. Beam size, metric, and signature match across those runs. The device does not. We return to that split in Section 6, and we do not read a one-point or two-point gap between a CPU run and an MPS run as a model difference.

The service that hosts the stage-6 model can rerank candidates and apply output checks. That procedure is part of the product. It is a different decoding setup from plain beam 4, and the tables below do not use it. A gain that appears only after reranking is outside the claims of this paper.

Direction determines the source shown to the model and the reference used for the score. English–Kinyarwanda shows the model `en` and scores against `kin`. Kinyarwanda–English shows the model `kin` and scores against `en`. The reference string is never included in the source. The draft is never included either.

### 3.7 Systems

We evaluate nine systems in each direction (Table 4). OPUS-MT is the bilingual Marian baseline from which the Mateza fine-tune was continued, with a separate model of about 75 million parameters in each direction. The English-to-Kinyarwanda checkpoint is `Helsinki-NLP/opus-mt-en-rw`. The reverse checkpoint is `Helsinki-NLP/opus-mt-rw-en`. NLLB-200 distilled 600M is one multilingual checkpoint. The language tokens select the direction. The model has roughly ten times the parameter count of the 61M Marian model and roughly three times the count of the 210M models. It is a public reference. It is not a size-matched peer, and a lead over it is not a lead over an equal-capacity bilingual system.

OPUS-FT v3 is a 75M Marian model in each direction, continued from OPUS-MT, with separate `en-rw` and `rw-en` weights. OPUS-FT v1 and v2 are earlier rounds of that fine-tune. They are not separate checkpoints in this run. Their published FLORES+ scores are listed in Section 4.5 so that the published order stays visible. They are not given domain cells.

The tagged Marian models use one set of weights for both directions. The 61M model, `mateza-marian-en-rw`, was the served model when its published FLORES+ number was recorded. `mateza-marian-big-en-rw` is the 210M model at stage 2. Stages 3 through 6 continue that larger model under the names `mateza-marian-s3-big-en-rw` through `mateza-marian-s6-big-en-rw`. Stage 6 is the model served now.

**Table 4.** Systems evaluated on the domain set. Each system is run in both directions.

| System | Parameters | Role |
|---|---|---|
| OPUS-MT | 75M per direction | Untouched bilingual Marian baseline |
| NLLB-200 600M | 600M | Public multilingual reference |
| OPUS-FT v3 | 75M per direction | Fine-tune of OPUS-MT |
| Marian 61M | 61M | Earlier served tagged Marian |
| Marian-big | 210M | Tagged Marian, stage 2 |
| Marian S3–S5 | 210M | Later stages of the 210M line |
| Marian S6 | 210M | Stage 6, the model served now |

M2M-100 418M is not included, because it has no Kinyarwanda language code (Fan et al., 2021). NLLB-200 at 1.3B and 3.3B, MADLAD-400, and commercial APIs are outside the comparison. Leaving them out is a scope decision. It is not a claim about how they would have scored.

### 3.8 Previously published FLORES+ numbers

Table 10 lists published FLORES+ devtest scores for earlier Mateza checkpoints. v3 was selected on the FLORES+ development split, and the development test was reported once, so that split is not used for tuning here. We do not run a development experiment on devtest and then report devtest as if it were unseen. The 46.52 figure for the 61M model should be read as the same setup only if it was measured on the full 1,012 sentences with this signature and beam size 4. The published table does not itself show the signature string next to that cell. Stage 6 does not appear in the published table. We do not copy any of these figures into the domain results. Section 4.5 reports a fresh FLORES+ decode only for the two public models, which we could decode for this paper.

## 4 Results

### 4.1 English to Kinyarwanda

Table 5 reports corpus chrF++ against `kin`. The full-set point estimate rises from OPUS-MT at 31.53 through OPUS-FT v3 at 45.19 to stage 6 at 54.63. Health is the highest domain for every system in the table. Finance is the lowest domain for every system in the table. That pattern holds for the 75M baseline, for the 600M multilingual model, and for every Mateza checkpoint. For OPUS-MT, finance (25.36) lies 10.09 below health (35.45). For stage 6 the same gap is 51.72 against 57.82, a difference of 6.10. The gap narrows. It does not change which domain is lowest.

**Table 5.** English→Kinyarwanda corpus chrF++. The reference is the curated field `kin`. All is one corpus score on 1,200 sentences.

| Model | Health | Education | Finance | Government | All |
|---|---:|---:|---:|---:|---:|
| OPUS-MT | 35.45 | 34.65 | 25.36 | 29.96 | 31.53 |
| NLLB-200 600M | 49.82 | 48.70 | 42.54 | 47.59 | 47.32 |
| OPUS-FT v3 | 48.41 | 46.04 | 42.53 | 43.65 | 45.19 |
| Marian 61M | 54.64 | 51.57 | 48.35 | 50.75 | 51.40 |
| Marian-big | 55.84 | 52.59 | 48.76 | 51.30 | 52.19 |
| Marian S3 | 56.72 | 53.26 | 49.41 | 52.38 | 53.02 |
| Marian S4 | 56.99 | 53.72 | 49.83 | 52.34 | 53.28 |
| Marian S5 | 57.73 | 54.33 | 50.73 | 52.97 | 54.00 |
| Marian S6 | 57.82 | 54.89 | 51.72 | 53.88 | 54.63 |

### 4.2 Kinyarwanda to English

Table 6 reports corpus chrF++ against `en`. The full-set point estimate again rises along the Mateza line, from OPUS-MT at 34.15 through v3 at 41.69 to stage 6 at 52.25. Health is the highest domain for every system. The other three domains lie closer together than they do in Table 5. From the 61M model onward, education is the lowest domain. For stage 6, health is 55.20 and education is 50.64. Finance (51.00) and government policy (52.18) sit between them. The English-to-Kinyarwanda weakness of finance does not reappear, at the same size, when the same sentences are translated back into English.

**Table 6.** Kinyarwanda→English corpus chrF++. The reference is the English field `en`. All is one corpus score on 1,200 sentences.

| Model | Health | Education | Finance | Government | All |
|---|---:|---:|---:|---:|---:|
| OPUS-MT | 36.73 | 35.95 | 31.46 | 32.33 | 34.15 |
| NLLB-200 600M | 54.23 | 49.49 | 49.59 | 48.22 | 50.30 |
| OPUS-FT v3 | 44.24 | 42.52 | 40.60 | 39.57 | 41.69 |
| Marian 61M | 51.26 | 46.80 | 47.63 | 48.20 | 48.46 |
| Marian-big | 52.76 | 47.79 | 48.02 | 49.17 | 49.43 |
| Marian S3 | 53.66 | 48.86 | 48.95 | 50.41 | 50.48 |
| Marian S4 | 53.86 | 49.10 | 49.48 | 50.93 | 50.85 |
| Marian S5 | 55.89 | 49.99 | 50.34 | 52.22 | 52.11 |
| Marian S6 | 55.20 | 50.64 | 51.00 | 52.18 | 52.25 |

NLLB-200 is the exception to the education-is-lowest pattern among the stronger systems. Into English its lowest domain is government policy (48.22), and finance (49.59) is within a point of education (49.49). OPUS-MT’s lowest domain into English is finance (31.46), with government policy at 32.33. The uniform result across Tables 5 and 6 is health at the top. The identity of the bottom domain depends on the direction.

### 4.3 Comparison with NLLB-200

Table 7 gives the full-set difference from NLLB-200 600M. On English–Kinyarwanda, v3 is below NLLB and every tagged Marian model is above it. Those intervals exclude zero. The 61M model, which has about one tenth the parameter count, is already +4.08 [+3.35, +4.89] on this set. Stage 6 is +7.31 [+6.51, +8.16]. OPUS-MT is −15.79 [−16.60, −14.90], a gap large enough that the choice of device cannot explain it.

On Kinyarwanda–English the ranking against NLLB is tighter and it changes along the 210M line. v3 is −8.61 [−9.36, −7.88]. The 61M model is −1.84 [−2.56, −1.08]. Marian-big is −0.87 [−1.63, −0.11]. Stages 3 and 4 have intervals that include zero: +0.18 [−0.54, +0.89] and +0.55 [−0.17, +1.28]. Stage 5 is +1.82 [+1.12, +2.51]. Stage 6 is +1.96 [+1.24, +2.63]. Into English, a lead over the 600M multilingual model appears at stage 5 and remains at stage 6. It does not appear at stage 3 or stage 4.

**Table 7.** Change in full-set chrF++ relative to NLLB-200 600M. Brackets are 95% paired-bootstrap intervals over the 1,200 sentences. An interval that includes zero is not a reliable difference.

| Model | en→rw | rw→en |
|---|---:|---:|
| OPUS-MT | −15.79 [−16.60, −14.90] | −16.15 [−16.97, −15.36] |
| OPUS-FT v3 | −2.13 [−2.86, −1.34] | −8.61 [−9.36, −7.88] |
| Marian 61M | +4.08 [+3.35, +4.89] | −1.84 [−2.56, −1.08] |
| Marian-big | +4.87 [+4.15, +5.65] | −0.87 [−1.63, −0.11] |
| Marian S3 | +5.70 [+4.96, +6.49] | +0.18 [−0.54, +0.89] |
| Marian S4 | +5.96 [+5.20, +6.79] | +0.55 [−0.17, +1.28] |
| Marian S5 | +6.68 [+5.88, +7.53] | +1.82 [+1.12, +2.51] |
| Marian S6 | +7.31 [+6.51, +8.16] | +1.96 [+1.24, +2.63] |

### 4.4 From one checkpoint to the next

Table 8 reports the same paired bootstrap for each step along the training line, from OPUS-MT to v3 and then through the tagged models. The point estimate is positive at every step in both directions. Two intervals include zero. Into Kinyarwanda, stage 3 to stage 4 is +0.26 [−0.07, +0.62]. Into English, stage 5 to stage 6 is +0.14 [−0.16, +0.45]. The other steps exclude zero.

The large steps are the first two. Fine-tuning OPUS-MT into v3 is +13.66 [+12.87, +14.38] into Kinyarwanda and +7.54 [+6.97, +8.16] into English. Moving from that 75M fine-tune to the 61M tagged model is +6.20 [+5.64, +6.78] and +6.77 [+6.14, +7.43]. Later 210M stages add less. Stage 4 to stage 5 is still a reliable gain in both directions, +0.71 [+0.38, +1.05] and +1.26 [+0.86, +1.65]. Stage 5 to stage 6 is reliable only into Kinyarwanda, +0.63 [+0.31, +0.95].

**Table 8.** Full-set chrF++ change from each checkpoint to the next. Brackets are 95% paired-bootstrap intervals over the 1,200 sentences.

| Step | en→rw | rw→en |
|---|---:|---:|
| OPUS-MT to v3 | +13.66 [+12.87, +14.38] | +7.54 [+6.97, +8.16] |
| v3 to Marian 61M | +6.20 [+5.64, +6.78] | +6.77 [+6.14, +7.43] |
| 61M to Marian-big | +0.80 [+0.35, +1.25] | +0.97 [+0.51, +1.42] |
| Marian-big to S3 | +0.83 [+0.41, +1.25] | +1.05 [+0.61, +1.45] |
| S3 to S4 | +0.26 [−0.07, +0.62] | +0.37 [+0.02, +0.71] |
| S4 to S5 | +0.71 [+0.38, +1.05] | +1.26 [+0.86, +1.65] |
| S5 to S6 | +0.63 [+0.31, +0.95] | +0.14 [−0.16, +0.45] |

A positive point estimate at every step is a true description of the rounded scores. It is not the same statement as “every step is a reliable gain.” Table 8 is the distinction. Into English, the step from stage 3 to stage 4 excludes zero only narrowly, with a lower end of +0.02. We report that interval as excluding zero, and we do not describe a third of a point as a large gain.

### 4.5 FLORES+ devtest

We re-decoded the two public models on the FLORES+ devtest: 1,012 aligned sentences, beam size 4, the signature in Section 3.4, on Apple MPS. English–Kinyarwanda is scored against `kin_Latn` and Kinyarwanda–English against `eng_Latn`. No devtest sentence matches a sentence in the domain set, on the English side, the Kinyarwanda side, or the draft. The domain evaluation and the FLORES+ evaluation are disjoint as sentence strings, including under a comparison that ignores case and punctuation.

OPUS-MT reproduces the published figures, 32.77 and 33.58 (Table 9). NLLB-200 600M had no cell in that published table. Its scores under this protocol are 43.92 and 51.44. Table 10 keeps the previously published Mateza rows in the same section so that they are not copied into Tables 5 or 6 by a reader who wants every model to have a number. Those rows were not re-decoded for this paper. Stage 6 is absent from them.

**Table 9.** FLORES+ devtest chrF++ for the public models, decoded for this paper on all 1,012 sentences.

| Model | en→rw | rw→en |
|---|---:|---:|
| OPUS-MT | 32.77 | 33.58 |
| NLLB-200 600M | 43.92 | 51.44 |

**Table 10.** Previously published FLORES+ devtest chrF++. These rows were not re-decoded here. Empty cells were empty in the published table.

| Model | en→rw | rw→en |
|---|---:|---:|
| OPUS-FT v1 | 36.83 | 36.41 |
| OPUS-FT v2 | 40.59 | 39.13 |
| OPUS-FT v3 | 42.60 | 40.69 |
| Marian 61M | 46.52 | |
| Marian-big | 46.90 | |

The OPUS-MT domain scores, 31.53 and 34.15, lie near these FLORES+ scores of 32.77 and 33.58. NLLB-200’s domain scores, 47.32 and 50.30, lie further from its FLORES+ scores of 43.92 and 51.44: higher into Kinyarwanda on the domain set, and slightly lower into English. The two tests contain different sentences. Nearness is a description of the two numbers. It is not evidence that the tests are interchangeable, and it is not a reason to fill a missing Mateza FLORES+ cell with a domain score.

## 5 Discussion

### 5.1 Where the domain set is hard

The English-to-Kinyarwanda domain pattern is uniform. Health is the high end and finance is the low end for every system in Table 5, from the 75M baseline to the served 210M model. Table 11 lists the health-minus-finance gap. The smallest gap is 5.88, for v3. The largest is 10.09, for OPUS-MT. Stage 6 still sits 6.10 below its own health score. These gaps are differences of 300-sentence corpus scores. They are several times the one-point or two-point margin we refuse to interpret inside a single domain. The OPUS-MT finance score of 25.36 is the weakest cell in either direction for any system in the study.

**Table 11.** English→Kinyarwanda health score minus finance score, from Table 5. Positive means health is higher.

| Model | Health | Finance | Gap |
|---|---:|---:|---:|
| OPUS-MT | 35.45 | 25.36 | 10.09 |
| NLLB-200 600M | 49.82 | 42.54 | 7.28 |
| OPUS-FT v3 | 48.41 | 42.53 | 5.88 |
| Marian 61M | 54.64 | 48.35 | 6.29 |
| Marian-big | 55.84 | 48.76 | 7.08 |
| Marian S3 | 56.72 | 49.41 | 7.31 |
| Marian S4 | 56.99 | 49.83 | 7.16 |
| Marian S5 | 57.73 | 50.73 | 7.00 |
| Marian S6 | 57.82 | 51.72 | 6.10 |

### 5.2 Which gains survive the interval

The gains a reader can treat as stable are the steps in Table 8 whose intervals exclude zero. That includes the fine-tune from OPUS-MT to v3, the move to the 61M model, the move to the 210M model, the move to stage 3, the move from stage 4 to stage 5, and the move from stage 5 to stage 6 into Kinyarwanda. It does not include stage 3 to stage 4 into Kinyarwanda, and it does not include stage 5 to stage 6 into English. The point estimates of those two steps are positive. The intervals say each one includes zero in one direction. The margin over NLLB belongs to these checkpoints, this beam size, and these 1,200 sentences. It is not a size-matched verdict, and it is not the service's reranked decoding mode.

The published FLORES+ order, OPUS-MT then v1, v2, and v3, then the 61M model close to the 210M model, is a general-domain finding from the published table. On that table the 61M model is 0.38 below the 210M model into Kinyarwanda, 46.52 against 46.90. On the domain set the same two checkpoints are 51.40 and 52.19, and the paired interval for that step excludes zero. The domain order in Tables 5 and 6 is the finding of this set. Stage 6 has a domain score. It does not have a FLORES+ score in this paper.

### 5.3 Three sentences

Three sentences show the kind of difference behind Tables 5 and 8. They are illustrations, not a rated error sample.

For “Take one tablet twice a day after meals for seven days,” the reference is “Fata ikinini kimwe kabiri ku munsi nyuma yo kurya mu gihe cy'iminsi irindwi.” Stage 6 keeps the count, the frequency, and the seven days, and drops “mu gihe cy'.” OPUS-MT does not preserve the regimen. v3 uses “pisine” where the reference has “ikinini.”

For “The school day starts at 7:30 a.m. and ends at 4:15 p.m.,” the reference uses the Rwandan clock, “saa moya n'igice za mugitondo” to “saa kumi n'iminota cumi n'itanu z'umugoroba.” Stage 6 matches it except for “za mu gitondo.” OPUS-MT keeps the Western digits 7:30 and 4:15. v3 puts the start at night and the end in the morning.

For “To open a savings account, bring your national ID and a passport photo,” stage 6 stays on that instruction. v3 renders the national ID as “igihugu cyawe cyigenga.” NLLB-200 renders the account as “konti y'ubudehe.” OPUS-MT does not ask for the identity card or the photograph. Finance is the low domain in Table 11, and this sentence is one place that score is visible.

On a 1,200-sentence domain set, English–Kinyarwanda chrF++ rises from an untouched OPUS-MT baseline, through a 75M fine-tune, to the served stage-6 model. The first two steps are large in both directions, and their bootstrap intervals exclude zero. Later steps are smaller. Stage 3 to stage 4 is not a reliable gain into Kinyarwanda, and stage 5 to stage 6 is not a reliable gain into English. Stage 6 leads NLLB-200 600M in both directions, by a margin whose interval excludes zero, despite having about one third of the parameter count. Finance is the hardest domain when translating into Kinyarwanda, for every system we tested, by six points or more against health. FLORES+ remains a separate measurement. We re-decoded it only for the public models, and we do not use it to fill a domain cell.

## 6 Limitation

The Kinyarwanda references were post-edited from Google Translate. They retain some of the wording of that draft after curation. Table 3 puts a number on that retention: the draft still scores 55.65 chrF++ against the reference. Every system is scored against the curated sentence. The draft is not a system in the tables, and a comparison that put Google back in would be biased toward it. Curators saw the draft before they wrote the reference, so the reference is not an independent translation from the English alone.

The public models were decoded on Apple MPS and the Mateza models on CPU. Beam size, metric, and signature match across those runs. A shift of one or two chrF++ points inside one domain, including a shift of that size between the two devices, is below the grain at which we interpret a result. The intervals in Tables 7 and 8 are statistical intervals over sentences. They are not intervals over devices, and they do not absorb an unknown device effect.

This paper does not add a new Mateza FLORES+ number. The training bitext is not available here, so we have not checked whether any of the 1,012 devtest sentences occur in training. A normalized comparison, in which a change of case or punctuation still counts as the same sentence, is required before a new Mateza devtest number would be reported. Overlap with the domain set was checked and found empty. Overlap with the domain set is not overlap with the training data. The Mateza checkpoints were also not re-decoded on the devtest for this paper. v3 was selected on the FLORES+ development split. We do not tune on the devtest.

We report automatic chrF++ only. We do not present a human evaluation, and the three sentences in Section 5.3 are illustrations rather than a rated error sample. We do not evaluate the reranked decoding mode used in the service. Domains contain 300 sentences and topics contain 100, so small within-domain gaps are not treated as findings. The bootstrap resamples the 1,200 sentences of this set. It does not estimate performance on a new draw of health or finance text. Larger NLLB models, MADLAD-400, M2M-100, and commercial APIs are outside the study.

The evaluation set is parallel text in health, education, finance, and government language. We do not collect new personal data for this paper, and the sentences are evaluation items rather than records drawn from a patient’s chart or a customer’s account. We do not claim that an automatic score against post-edited references substitutes for the judgment of Kinyarwanda speakers, particularly on dosage, payment, and official notices, where a fluent but wrong sentence has a cost the metric does not name. Because the references were edited from the output of a commercial system, that system is left out of the comparison.

## References

Fan, A., Bhosale, S., Schwenk, H., Ma, Z., El-Kishky, A., Goyal, S., Baines, M., Celebi, O., Wenzek, G., Chaudhary, V., Goyal, N., Birch, T., Liptchinsky, V., Edunov, S., Auli, M., and Joulin, A. (2021). Beyond English-centric multilingual machine translation. *Journal of Machine Learning Research*, 22(107).

Goyal, N., Gao, C., Chaudhary, V., Chen, P.-J., Wenzek, G., Ju, D., Krishnan, S., Ranzato, M., Guzmán, F., and Fan, A. (2022). The Flores-101 evaluation benchmark for low-resource and multilingual machine translation. *Transactions of the Association for Computational Linguistics*, 10:522–538.

Koehn, P. and Knowles, R. (2017). Six challenges for neural machine translation. In *Proceedings of the First Workshop on Neural Machine Translation*, pages 28–39.

NLLB Team. (2022). No language left behind: Scaling human-centered machine translation. arXiv:2207.04672.

Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. In *Proceedings of the Tenth Workshop on Statistical Machine Translation*, pages 392–395.

Popović, M. (2017). chrF++: words helping character n-grams. In *Proceedings of the Second Conference on Machine Translation*, pages 612–618.

Post, M. (2018). A call for clarity in reporting BLEU scores. In *Proceedings of the Third Conference on Machine Translation: Research Papers*, pages 186–191.

Tiedemann, J. and Thottingal, S. (2020). OPUS-MT — building open translation services for the world. In *Proceedings of the 22nd Annual Conference of the European Association for Machine Translation*, pages 479–480.
