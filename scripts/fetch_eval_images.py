"""Download a small real-photo evaluation set from Wikipedia/Wikimedia.

Polite: one request at a time, backoff on 429, a descriptive User-Agent.
Images are lead/article images, which are typically a single specimen on a plain
background - the regime the colour-profile classifier is designed for.

    python scripts/fetch_eval_images.py --out eval_data
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "SmartFoodAI-eval/1.0 (educational student project)"}

ARTICLES = {
    "paneer": ["Paneer"],
    "egg": ["Chicken egg", "Egg as food"],
    "apple": ["Apple"],
    "strawberry": ["Strawberry"],
    "tomato": ["Tomato"],
    "banana": ["Banana"],
    "potato": ["Potato"],
    "carrot": ["Carrot"],
    "onion": ["Onion"],
    "spinach": ["Spinach"],
    "broccoli": ["Broccoli"],
    "cucumber": ["Cucumber"],
}


def get(url: str, tries: int = 5, base_sleep: float = 4.0) -> bytes | None:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait = base_sleep * (attempt + 1)
                print(f"    429, waiting {wait:.0f}s")
                time.sleep(wait)
                continue
            print(f"    HTTP {exc.code}")
            return None
        except Exception as exc:  # noqa: BLE001
            print(f"    {type(exc).__name__}")
            return None
    return None


def lead_image(title: str) -> str | None:
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}"
    raw = get(url)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return (data.get("originalimage") or {}).get("source") or (data.get("thumbnail") or {}).get("source")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="eval_data")
    parser.add_argument("--only", default="", help="comma separated class keys")
    args = parser.parse_args()

    wanted = [c.strip() for c in args.only.split(",") if c.strip()] or list(ARTICLES)
    out_root = Path(args.out)

    for key in wanted:
        titles = ARTICLES.get(key, [key])
        folder = out_root / key
        folder.mkdir(parents=True, exist_ok=True)
        got = 0
        for title in titles:
            print(f"{key} <- '{title}'")
            src = lead_image(title)
            time.sleep(3.5)
            if not src:
                continue
            blob = get(src)
            time.sleep(3.5)
            if not blob or len(blob) < 8000:
                continue
            suffix = ".jpg" if ".jpg" in src.lower() or ".jpeg" in src.lower() else ".png"
            path = folder / f"{title.replace(' ', '_').lower()}{suffix}"
            path.write_bytes(blob)
            got += 1
            print(f"    saved {path.name} ({len(blob) / 1024:.0f} KB)")
        print(f"  {key}: {got} image(s)\n")


if __name__ == "__main__":
    main()
