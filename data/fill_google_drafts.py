"""Fill kin_draft from Google Translate. Leave kin empty for curators.

kin_draft is a machine draft. kin is the text a curator accepts or rewrites.
Do not score a model against kin_draft.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "eval"
FILES = [
    "health.json",
    "education.json",
    "finance.json",
    "government_policy.json",
]


def translate(text: str) -> str:
    url = (
        "https://translate.googleapis.com/translate_a/single?client=gtx"
        "&sl=en&tl=rw&dt=t&q=" + urllib.parse.quote(text)
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    last_error = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode())
            parts = [piece[0] for piece in data[0] if piece and piece[0]]
            out = "".join(parts).strip()
            if not out:
                raise RuntimeError("empty translation")
            return out
        except Exception as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_error)


def main() -> None:
    done = 0
    for name in FILES:
        path = ROOT / name
        items = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for item in items:
            if item.get("kin_draft"):
                done += 1
                continue
            item["kin_draft"] = translate(item["en"])
            if "kin" not in item:
                item["kin"] = ""
            changed = True
            done += 1
            if done % 20 == 0:
                path.write_text(
                    json.dumps(items, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                changed = False
                print(f"{done} {item['id']}", flush=True)
            time.sleep(0.15)
        if changed:
            path.write_text(
                json.dumps(items, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        print(f"wrote {name}", flush=True)
    print(f"drafts {done}", flush=True)


if __name__ == "__main__":
    main()
