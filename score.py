"""Score domain hypotheses with sacrebleu chrF++.

English→Kinyarwanda is scored against kin. Kinyarwanda→English is the same
pairs reversed, scored against en. kin_draft is a Google Translate draft and
is never used as a reference. The metric is sacrebleu chrF++ with word order
2, the same call as the FLORES+ table:

    sacrebleu ref.kin_Latn -i hyp.kin_Latn -m chrf --chrf-word-order 2

The published signature is
nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import sacrebleu
except ImportError as error:
    raise SystemExit(
        "sacrebleu is not installed. From the project root, run: "
        "pip install -r requirements.txt"
    ) from error


ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "data" / "eval"
DOMAINS = ("health", "education", "finance", "government_policy")
EXPECTED_TOPICS = {
    "health": {
        "patient_info": 100,
        "clinic_instructions": 100,
        "public_health": 100,
    },
    "education": {"classroom": 100, "assessment": 100, "policy": 100},
    "finance": {"banking": 100, "mobile_money": 100, "sms_informal": 100},
    "government_policy": {"notices": 100, "legal_admin": 100, "policy": 100},
}
REQUIRED_FIELDS = ("id", "domain", "topic", "en", "kin", "kin_draft")
EXPECTED_VERSION = "2.6.0"
EXPECTED_SIGNATURE = (
    "nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0"
)


class ScoreError(Exception):
    """The reference set or a hypothesis file cannot be scored."""


def require_sacrebleu_version() -> None:
    if sacrebleu.__version__ != EXPECTED_VERSION:
        raise ScoreError(
            f"sacrebleu {sacrebleu.__version__} is installed; "
            f"this evaluation uses {EXPECTED_VERSION}"
        )


def _sentence(text: object, label: str) -> tuple[str, bool]:
    """Return the sentence and whether surrounding whitespace was removed."""
    if not isinstance(text, str):
        raise ScoreError(f"{label} is not a string")
    if "\n" in text or "\r" in text:
        raise ScoreError(f"{label} contains a line break")
    stripped = text.strip()
    if not stripped:
        raise ScoreError(f"{label} is empty")
    return stripped, stripped != text


def load_references(eval_dir: Path = EVAL_DIR) -> list[dict]:
    """Load kin references in domain order. Does not read kin_draft as a reference."""
    records: list[dict] = []
    for domain in DOMAINS:
        path = eval_dir / f"{domain}.json"
        if not path.is_file():
            raise ScoreError(f"missing reference file {path}")
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ScoreError(f"{path} is not valid JSON: {error}") from error
        if not isinstance(items, list):
            raise ScoreError(f"{path} must be a JSON list")
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise ScoreError(f"{path} item {index} is not an object")
            item["_source"] = str(path)
            records.append(item)
    load_references.notes = validate_references(records)
    return records


def validate_references(records: list[dict]) -> list[str]:
    """Check the reference set. Surrounding whitespace is stripped for scoring."""
    if len(records) != 1200:
        raise ScoreError(f"expected 1200 references, found {len(records)}")

    seen_ids: set[str] = set()
    seen_en: set[str] = set()
    topic_counts: dict[str, dict[str, int]] = {domain: {} for domain in DOMAINS}
    notes: list[str] = []

    for item in records:
        for field in REQUIRED_FIELDS:
            if field not in item:
                raise ScoreError(f"record missing {field}")
        domain = item["domain"]
        if domain not in EXPECTED_TOPICS:
            raise ScoreError(f"unknown domain {domain!r} on {item.get('id')}")
        source = Path(item["_source"]).name
        if source != f"{domain}.json":
            raise ScoreError(f"{item.get('id')} is in {source} but domain is {domain}")

        sentence_id, _ = _sentence(item["id"], f"{item.get('id')} id")
        item["id"] = sentence_id
        if sentence_id in seen_ids:
            raise ScoreError(f"duplicate id {sentence_id}")
        seen_ids.add(sentence_id)

        english, _ = _sentence(item["en"], f"{sentence_id} en")
        item["en"] = english
        if english in seen_en:
            raise ScoreError(f"duplicate English sentence on {sentence_id}")
        seen_en.add(english)

        for field in ("kin", "kin_draft"):
            text, trimmed = _sentence(item[field], f"{sentence_id} {field}")
            item[field] = text
            if trimmed:
                notes.append(f"{sentence_id} {field} had surrounding whitespace")

        topic = item["topic"]
        if not isinstance(topic, str) or not topic:
            raise ScoreError(f"{sentence_id} has an empty topic")
        topic_counts[domain][topic] = topic_counts[domain].get(topic, 0) + 1

    for domain, expected in EXPECTED_TOPICS.items():
        if topic_counts[domain] != expected:
            raise ScoreError(
                f"{domain} topics are {topic_counts[domain]}, expected {expected}"
            )
    return notes


def references_for(records: list[dict], field: str = "kin") -> list[str]:
    """Return the reference strings. kin_draft is not a reference."""
    if field not in ("kin", "en"):
        raise ScoreError(f"reference must be kin or en, not {field}")
    return [item[field] for item in records]


def chrfpp(hypotheses: list[str], references: list[str]) -> tuple[float, str]:
    """Corpus chrF++. Returns the score and the sacrebleu signature."""
    require_sacrebleu_version()
    if len(hypotheses) != len(references) or not hypotheses:
        raise ScoreError(
            f"hypothesis length {len(hypotheses)} != reference length {len(references)}"
        )
    metric = sacrebleu.CHRF(word_order=2)
    result = metric.corpus_score(hypotheses, [references])
    signature = str(metric.get_signature())
    if signature != EXPECTED_SIGNATURE:
        raise ScoreError(f"signature {signature} != {EXPECTED_SIGNATURE}")
    return float(result.score), signature


def load_hypotheses(path: Path) -> dict[str, str]:
    """Load a JSON list of {"id": "...", "hyp": "..."} objects."""
    if not path.is_file():
        raise ScoreError(f"hypothesis file not found: {path}")
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ScoreError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(items, list) or not items:
        raise ScoreError(f"{path} must be a non-empty JSON list")

    hypotheses: dict[str, str] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ScoreError(f"{path} item {index} is not an object")
        if "hyp" not in item:
            raise ScoreError(
                f"{path} item {index} has no hyp field. "
                "Eval files hold references in kin; a hypothesis file needs id and hyp."
            )
        if "id" not in item:
            raise ScoreError(f"{path} item {index} has no id field")
        sentence_id, _ = _sentence(item["id"], f"{path} item {index} id")
        if sentence_id in hypotheses:
            raise ScoreError(f"duplicate hypothesis id {sentence_id}")
        hypotheses[sentence_id], _ = _sentence(item["hyp"], f"{sentence_id} hyp")
    return hypotheses


def score_system(
    records: list[dict], hypotheses: dict[str, str], reference: str = "kin"
) -> dict:
    """Score each complete domain. Score the full set only when all domains are present."""
    known = {item["id"] for item in records}
    unknown = sorted(set(hypotheses) - known)
    if unknown:
        raise ScoreError(f"unknown hypothesis id {unknown[0]}")

    by_domain: dict[str, list[dict]] = {}
    for domain in DOMAINS:
        domain_records = [item for item in records if item["domain"] == domain]
        covered = [item["id"] for item in domain_records if item["id"] in hypotheses]
        if not covered:
            continue
        if len(covered) != len(domain_records):
            missing = [
                item["id"] for item in domain_records if item["id"] not in hypotheses
            ]
            raise ScoreError(
                f"{domain} has {len(covered)} of {len(domain_records)} hypotheses; "
                f"first missing id is {missing[0]}"
            )
        by_domain[domain] = domain_records

    if not by_domain:
        raise ScoreError("hypothesis file covers no reference ids")

    scores: dict[str, dict] = {}
    signature = ""
    for domain, domain_records in by_domain.items():
        hyps = [hypotheses[item["id"]] for item in domain_records]
        value, signature = chrfpp(hyps, references_for(domain_records, reference))
        scores[domain] = {"n": len(domain_records), "chrfpp": value}

    if len(by_domain) == len(DOMAINS):
        ordered = [item for domain in DOMAINS for item in by_domain[domain]]
        hyps = [hypotheses[item["id"]] for item in ordered]
        value, signature = chrfpp(hyps, references_for(ordered, reference))
        scores["all"] = {"n": len(ordered), "chrfpp": value}

    return {"signature": signature, "scores": scores}


def format_report(name: str, result: dict, reference: str = "kin") -> str:
    lines = [
        f"reference: {reference}",
        f"signature: {result['signature']}",
        f"system: {name}",
        "",
        f"{'domain':<20} {'n':>6} {'chrF++':>8}",
    ]
    for domain in list(DOMAINS) + ["all"]:
        row = result["scores"].get(domain)
        if row is None:
            continue
        lines.append(f"{domain:<20} {row['n']:>6} {row['chrfpp']:>8.2f}")
    if "all" not in result["scores"]:
        lines.append("")
        lines.append("full 1,200 not scored; a domain needs all 300 hypotheses")
    return "\n".join(lines)


def export_references(records: list[dict], out_dir: Path) -> None:
    """Write one kin sentence per line, in the order score_system uses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_lines: list[str] = []
    for domain in DOMAINS:
        lines = references_for(
            [item for item in records if item["domain"] == domain]
        )
        (out_dir / f"{domain}.kin_Latn").write_text(
            "".join(f"{line}\n" for line in lines),
            encoding="utf-8",
        )
        all_lines.extend(lines)
    (out_dir / "all.kin_Latn").write_text(
        "".join(f"{line}\n" for line in all_lines),
        encoding="utf-8",
    )


def _cli_chrf(reference: Path, hypothesis: Path) -> dict:
    command = [
        str(Path(sys.executable).with_name("sacrebleu")),
        str(reference),
        "-i",
        str(hypothesis),
        "-m",
        "chrf",
        "--chrf-word-order",
        "2",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise ScoreError(f"sacrebleu CLI failed: {detail}")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ScoreError(f"sacrebleu CLI did not return JSON: {completed.stdout}") from error


def self_check() -> str:
    """Prove the scorer, the signature, id alignment, and the sacrebleu CLI agree."""
    records = load_references()
    perfect = {item["id"]: item["kin"] for item in records}
    reversed_ids = list(reversed(records))
    reversed_hyp = {item["id"]: item["kin"] for item in reversed_ids}
    perfect_result = score_system(records, perfect)
    reversed_result = score_system(records, reversed_hyp)
    for label, result in ("file order", perfect_result), ("reversed ids", reversed_result):
        for domain in list(DOMAINS) + ["all"]:
            row = result["scores"][domain]
            if row["chrfpp"] != 100.0:
                raise ScoreError(f"{label} {domain} scored {row['chrfpp']}, expected 100")
        if result["signature"] != EXPECTED_SIGNATURE:
            raise ScoreError(f"signature {result['signature']}")

    changed = dict(perfect)
    first = records[0]["id"]
    changed[first] = perfect[first] + " x"
    changed_score = score_system(records, changed)["scores"]["all"]["chrfpp"]
    if not changed_score < 100.0:
        raise ScoreError("changing one hypothesis left the full-set score at 100")

    with tempfile.TemporaryDirectory() as directory:
        out_dir = Path(directory)
        export_references(records, out_dir)
        education_ref = out_dir / "education.kin_Latn"
        cli_result = _cli_chrf(education_ref, education_ref)
        library_score = perfect_result["scores"]["education"]["chrfpp"]
        if cli_result.get("score") != library_score:
            raise ScoreError(
                f"CLI score {cli_result.get('score')} != library score {library_score}"
            )
        if cli_result.get("signature") != EXPECTED_SIGNATURE:
            raise ScoreError(f"CLI signature {cli_result.get('signature')}")

    drafts = {item["id"]: item["kin_draft"] for item in records}
    draft_score = score_system(records, drafts)["scores"]["all"]["chrfpp"]
    if draft_score >= 100.0:
        raise ScoreError("kin_draft matched kin on every sentence")

    lines = [
        "references ok: 1200 sentences, 4 domains, reference field kin",
        f"signature: {EXPECTED_SIGNATURE}",
        "identity chrF++: 100.00 on every domain and the full set",
        "id order does not change the score",
        "a one-sentence edit moves the full-set score",
        "kin_draft is not the reference",
        "sacrebleu CLI matches the library on education",
    ]
    for note in getattr(load_references, "notes", []):
        lines.append(f"note: {note}; stripped before scoring")
    return "\n".join(lines)


def result_payload(name: str, result: dict, reference: str = "kin") -> dict:
    return {
        "name": name,
        "reference": reference,
        "metric": "chrF++",
        "signature": result["signature"],
        "scores": result["scores"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score domain hypotheses with sacrebleu chrF++. en→rw uses kin; rw→en uses en."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="validate the 1,200 kin references")
    commands.add_parser("self-check", help="score the references against themselves")
    score_parser = commands.add_parser("score", help="score a hypothesis JSON file")
    score_parser.add_argument("--hyp", required=True, type=Path)
    score_parser.add_argument("--name", default="system")
    score_parser.add_argument(
        "--reference",
        choices=("kin", "en"),
        default="kin",
        help="kin for English→Kinyarwanda, en for Kinyarwanda→English",
    )
    score_parser.add_argument("--out", type=Path)
    export_parser = commands.add_parser("export", help="write kin lines for the sacrebleu CLI")
    export_parser.add_argument("--out", required=True, type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            records = load_references()
            print(f"references ok: {len(records)} sentences, reference field kin")
            for note in load_references.notes:
                print(f"note: {note}; stripped before scoring")
            return 0
        if args.command == "self-check":
            print(self_check())
            return 0
        if args.command == "export":
            records = load_references()
            export_references(records, args.out)
            print(f"wrote kin references to {args.out}")
            return 0
        hypotheses = load_hypotheses(args.hyp)
        result = score_system(load_references(), hypotheses, args.reference)
        print(format_report(args.name, result, args.reference))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(
                    result_payload(args.name, result, args.reference), indent=2
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"wrote {args.out}")
        return 0
    except ScoreError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
