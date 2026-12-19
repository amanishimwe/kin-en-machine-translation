"""How much do the Google-derived references favour systems that write like Google?

The kin references were post-edited from Google Translate drafts (kin_draft). A system whose
output resembles Google's can score well partly because the reference kept Google's wording.
This script measures that, from the committed hypotheses only (nothing is translated):

  1. Closeness: chrF++ of each English→Kinyarwanda system against kin and against kin_draft,
     and how many outputs are identical to the draft.
  2. Edit subsets: scores on the sentences the curators rewrote heavily (draft-to-kin sentence
     chrF++ below 50) and on those they barely changed (80 or more). On the heavily rewritten
     sentences the reference is furthest from Google, so a lead there is not explained by
     Google's wording. Thresholds 40 and 60 are reported too, to show the result is not
     tied to one cut-off.
  3. Exclusion: both directions again without the sentences that overlap the public training
     corpora (results/overlap/domain-vs-public-training.json, exact and near copies), for the
     changes against the baseline and for each step along the checkpoint line.

Each change against the baseline has a 95% paired-bootstrap interval (1,000 resamples, seed 0),
computed the same way as report.py.

    python bias.py                                   # baseline NLLB-200 600M
    python bias.py --baseline mateza-marian-s5

Writes results/REFERENCE_BIAS.md and results/analysis/reference_bias.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sacrebleu

import score

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "domain"
OVERLAP = ROOT / "results" / "overlap" / "domain-vs-public-training.json"
OUT_MD = ROOT / "results" / "REFERENCE_BIAS.md"
OUT_JSON = ROOT / "results" / "analysis" / "reference_bias.json"
RESAMPLES = 1000
HEAVY, LIGHT = 50.0, 80.0
SENSITIVITY = (40.0, 50.0, 60.0)
CHAIN = ("opus-mt", "mateza-opus-ft-v3", "mateza-marian-61m", "mateza-marian-big",
         "mateza-marian-s3", "mateza-marian-s4", "mateza-marian-s5", "mateza-marian-s6")
ORDER = ("opus-mt", "nllb-200-distilled-600M", "mateza-opus-ft-v3", "mateza-marian-61m", "mateza-marian-big",
         "mateza-marian-s3", "mateza-marian-s4", "mateza-marian-s5", "mateza-marian-s6")


def _metric() -> sacrebleu.CHRF:
    return sacrebleu.CHRF(word_order=2)


def draft_to_reference(records: list[dict]) -> dict[str, float]:
    """Sentence chrF++ of the Google draft against kin: low means the curator rewrote it."""
    metric = _metric()
    return {r["id"]: metric.sentence_score(r["kin_draft"].strip(), [r["kin"].strip()]).score for r in records}


def subset(records: list[dict], distance: dict[str, float], below: float | None = None,
           at_least: float | None = None) -> list[dict]:
    return [r for r in records
            if (below is None or distance[r["id"]] < below) and (at_least is None or distance[r["id"]] >= at_least)]


def without(records: list[dict], ids: set[str]) -> list[dict]:
    return [r for r in records if r["id"] not in ids]


def corpus(records: list[dict], hyps: dict[str, str], field: str) -> float:
    return _metric().corpus_score([hyps[r["id"]].strip() for r in records],
                                  [[r[field].strip() for r in records]]).score


def closeness(records: list[dict], hyps: dict[str, str]) -> dict:
    norm = lambda text: " ".join(text.split())
    return {
        "vs_kin": corpus(records, hyps, "kin"),
        "vs_draft": corpus(records, hyps, "kin_draft"),
        "equal_to_draft": sum(norm(hyps[r["id"]]) == norm(r["kin_draft"]) for r in records),
    }


def paired_bootstrap(records: list[dict], hyp_a: dict, hyp_b: dict, reference: str,
                     resamples: int = RESAMPLES) -> tuple[float, float, float]:
    """chrF++(b) - chrF++(a) on these records, with a 95% interval. Same method as report.py."""
    metric = _metric()
    refs = [r[reference].strip() for r in records]
    stats_a = np.array(metric._extract_corpus_statistics([hyp_a[r["id"]].strip() for r in records], [refs]), dtype=np.int64)
    stats_b = np.array(metric._extract_corpus_statistics([hyp_b[r["id"]].strip() for r in records], [refs]), dtype=np.int64)
    f = lambda s: metric._compute_score_from_stats(list(s)).score
    rng = np.random.default_rng(0)
    n = len(records)
    counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(resamples)])
    xa, xb = counts @ stats_a, counts @ stats_b
    deltas = np.array([f(xb[k]) - f(xa[k]) for k in range(resamples)])
    low, high = np.percentile(deltas, [2.5, 97.5])
    return round(f(stats_b.sum(0)) - f(stats_a.sum(0)), 10), float(low), float(high)


def load_systems() -> dict[str, dict[str, dict]]:
    """{direction: {system key: {"name", "hyps"}}} from results/domain/*.json."""
    systems: dict[str, dict[str, dict]] = {"en-rw": {}, "rw-en": {}}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        direction = "en-rw" if data["reference"] == "kin" else "rw-en"
        name = data.get("system") or path.stem
        key = next((k for k in ORDER if name.startswith(k)), name)
        systems[direction][key] = {"name": name, "hyps": score.load_hypotheses(ROOT / data["hypotheses"])}
    for direction in systems:
        systems[direction] = {k: systems[direction][k] for k in ORDER if k in systems[direction]}
    return systems


def _ci(row: tuple[float, float, float]) -> dict:
    return {"delta": row[0], "low": row[1], "high": row[2]}


def build(records: list[dict], systems: dict, baseline: str, excluded: set[str]) -> dict:
    distance = draft_to_reference(records)
    heavy = subset(records, distance, below=HEAVY)
    light = subset(records, distance, at_least=LIGHT)
    kept = without(records, excluded)
    en_rw = systems["en-rw"]
    base = en_rw[baseline]["hyps"]
    out: dict = {
        "baseline": baseline,
        "n": {"all": len(records), "heavy": len(heavy), "light": len(light), "kept": len(kept)},
        "thresholds": {"heavy_below": HEAVY, "light_at_least": LIGHT},
        "draft_vs_kin": {"all": corpus(records, {r["id"]: r["kin_draft"] for r in records}, "kin"),
                         "unchanged": sum(" ".join(r["kin"].split()) == " ".join(r["kin_draft"].split())
                                          for r in records)},
        "closeness": {}, "edit_subsets": {}, "sensitivity": {}, "exclusion": {"en-rw": {}, "rw-en": {}},
        "exclusion_steps": {"en-rw": {}, "rw-en": {}},
        "excluded_ids": sorted(excluded),
    }
    for key, system in en_rw.items():
        hyps = system["hyps"]
        out["closeness"][key] = closeness(records, hyps)
        row = {"all": corpus(records, hyps, "kin"), "heavy": corpus(heavy, hyps, "kin"),
               "light": corpus(light, hyps, "kin")}
        if key != baseline:
            row["vs_baseline_all"] = _ci(paired_bootstrap(records, base, hyps, "kin"))
            row["vs_baseline_heavy"] = _ci(paired_bootstrap(heavy, base, hyps, "kin"))
            out["sensitivity"][key] = {
                f"below_{int(t)}": {"n": len(part), **_ci(paired_bootstrap(part, base, hyps, "kin"))}
                for t in SENSITIVITY for part in [subset(records, distance, below=t)]
            }
        out["edit_subsets"][key] = row
    for direction, reference in (("en-rw", "kin"), ("rw-en", "en")):
        base_hyps = systems[direction][baseline]["hyps"]
        for key, system in systems[direction].items():
            if key == baseline:
                continue
            out["exclusion"][direction][key] = {
                "all": _ci(paired_bootstrap(records, base_hyps, system["hyps"], reference)),
                "kept": _ci(paired_bootstrap(kept, base_hyps, system["hyps"], reference)),
            }
        chain = [k for k in CHAIN if k in systems[direction]]
        for a, b in zip(chain, chain[1:]):
            ha, hb = systems[direction][a]["hyps"], systems[direction][b]["hyps"]
            out["exclusion_steps"][direction][f"{a} -> {b}"] = {
                "all": _ci(paired_bootstrap(records, ha, hb, reference)),
                "kept": _ci(paired_bootstrap(kept, ha, hb, reference)),
            }
    return out


def _fmt(ci: dict) -> str:
    return f"{ci['delta']:+.2f} [{ci['low']:+.2f}, {ci['high']:+.2f}]"


def render(result: dict) -> str:
    b, n = result["baseline"], result["n"]
    lines = [
        "# Reference bias and robustness",
        "",
        "Generated by `python bias.py`; do not edit by hand. Corpus chrF++, signature `"
        + score.EXPECTED_SIGNATURE + "`. Intervals are 95% paired-bootstrap (1,000 resamples, seed 0).",
        "",
        "The `kin` references were post-edited from Google Translate drafts (`kin_draft`). "
        f"The draft scores {result['draft_vs_kin']['all']:.2f} chrF++ against `kin`, and "
        f"{result['draft_vs_kin']['unchanged']} of {n['all']} drafts were kept unchanged. "
        "A system that writes like Google can therefore score well partly because the reference kept "
        "Google's wording. The tables below measure that. Kinyarwanda→English is scored against the "
        "original English, which is not a draft, so only the exclusion check applies to it.",
        "",
        "## 1. How close is each system to the Google draft? (English → Kinyarwanda)",
        "",
        "| System | vs `kin` (reference) | vs `kin_draft` (Google) | Outputs identical to the draft |",
        "|---|---:|---:|---:|",
    ]
    for key, row in result["closeness"].items():
        lines.append(f"| {key} | {row['vs_kin']:.2f} | {row['vs_draft']:.2f} | {row['equal_to_draft']} |")
    lines += [
        "",
        "## 2. Scores where the curators rewrote the draft (English → Kinyarwanda)",
        "",
        f"Heavy rewrite: draft-to-`kin` sentence chrF++ below {result['thresholds']['heavy_below']:.0f} "
        f"({n['heavy']} sentences). Light: {result['thresholds']['light_at_least']:.0f} or more "
        f"({n['light']} sentences). On the heavy subset the reference is furthest from Google's wording.",
        "",
        f"| System | All ({n['all']}) | Heavy ({n['heavy']}) | Light ({n['light']}) | vs {b}, all | vs {b}, heavy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in result["edit_subsets"].items():
        all_ci = _fmt(row["vs_baseline_all"]) if "vs_baseline_all" in row else "baseline"
        heavy_ci = _fmt(row["vs_baseline_heavy"]) if "vs_baseline_heavy" in row else "baseline"
        lines.append(f"| {key} | {row['all']:.2f} | {row['heavy']:.2f} | {row['light']:.2f} | {all_ci} | {heavy_ci} |")
    lines += [
        "",
        f"### Sensitivity to the cut-off (change vs {b}, English → Kinyarwanda)",
        "",
        "| System | " + " | ".join(f"below {int(t)}" for t in SENSITIVITY) + " |",
        "|---|" + "---:|" * len(SENSITIVITY),
    ]
    first = next(iter(result["sensitivity"].values()), None)
    if first:
        lines.append("| *sentences* | " + " | ".join(str(first[f"below_{int(t)}"]["n"]) for t in SENSITIVITY) + " |")
    for key, row in result["sensitivity"].items():
        lines.append(f"| {key} | " + " | ".join(_fmt(row[f"below_{int(t)}"]) for t in SENSITIVITY) + " |")
    lines += [
        "",
        "## 3. Without the sentences found in public training corpora (both directions)",
        "",
        f"{len(result['excluded_ids'])} sentences are left out: the exact and near copies in "
        "`results/overlap/domain-vs-public-training.json` (made by `overlap.py --domain data/eval --near 0.6`). "
        f"That leaves {n['kept']} sentences.",
        "",
        f"| System | en→rw vs {b}, all | en→rw, without overlap | rw→en vs {b}, all | rw→en, without overlap |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in result["exclusion"]["en-rw"]:
        er, re_ = result["exclusion"]["en-rw"][key], result["exclusion"]["rw-en"].get(key)
        rw_cells = f"{_fmt(re_['all'])} | {_fmt(re_['kept'])}" if re_ else " | "
        lines.append(f"| {key} | {_fmt(er['all'])} | {_fmt(er['kept'])} | {rw_cells} |")
    lines += [
        "",
        "### Each step along the checkpoint line, without the overlap sentences",
        "",
        "| Step | en→rw, all | en→rw, without overlap | rw→en, all | rw→en, without overlap |",
        "|---|---:|---:|---:|---:|",
    ]
    for step, er in result["exclusion_steps"]["en-rw"].items():
        re_ = result["exclusion_steps"]["rw-en"].get(step)
        rw_cells = f"{_fmt(re_['all'])} | {_fmt(re_['kept'])}" if re_ else " | "
        lines.append(f"| {step} | {_fmt(er['all'])} | {_fmt(er['kept'])} | {rw_cells} |")
    moves = [abs(row["all"]["delta"] - row["kept"]["delta"])
             for section in ("exclusion", "exclusion_steps") for direction in result[section].values()
             for row in direction.values()]
    significant = lambda ci: ci["low"] > 0 or ci["high"] < 0
    flips = sum(significant(row["all"]) != significant(row["kept"])
                for section in ("exclusion", "exclusion_steps") for direction in result[section].values()
                for row in direction.values())
    lines += ["", f"Largest change from leaving the overlap sentences out: {max(moves):.2f} chrF++. "
              f"Comparisons whose interval changes between excluding and including 0: {flips}."]
    return "\n".join(lines) + "\n"


def load_excluded(path: Path = OVERLAP) -> set[str]:
    if not path.is_file():
        raise score.ScoreError(f"{path} not found: run overlap.py --domain data/eval --near 0.6 --out {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data["exact"]) | {row["id"] for row in data["near"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure how much the Google-derived references favour Google-like output.")
    parser.add_argument("--baseline", default="nllb-200-distilled-600M")
    args = parser.parse_args(argv)
    records = score.load_references()
    systems = load_systems()
    if args.baseline not in systems["en-rw"]:
        parser.error(f"unknown baseline {args.baseline}; choose one of {', '.join(systems['en-rw'])}")
    result = build(records, systems, args.baseline, load_excluded())
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = render(result)
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {OUT_MD}\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
