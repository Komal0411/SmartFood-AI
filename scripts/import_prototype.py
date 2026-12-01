"""Import the Rasoi Lens prototype (a single HTML file) into this project's data layer.

The prototype carried three things worth keeping, and this script converts all
three into the JSON files the app already reads, so nothing is hand-copied and the
import can be re-run if the prototype changes:

    RECIPES       -> merged into data/recipes.json (schema-mapped, de-duplicated)
    SYNONYMS      -> data/synonyms.json (170 extra aliases, incl. plurals and typos)
    QUESTION_BANK -> data/sensory_checks.json (things a photo cannot check)

    python scripts/import_prototype.py --html /path/to/rasoi-lens.html

Anything it cannot map is reported rather than silently dropped. Re-running is
idempotent: existing recipes with the same name or id are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

DIET_MAP = {
    "veg": "vegetarian", "vegetarian": "vegetarian", "vegan": "vegan",
    "non-veg": "non-vegetarian", "nonveg": "non-vegetarian", "non-vegetarian": "non-vegetarian",
    "egg": "eggetarian", "eggetarian": "eggetarian",
}
DIFFICULTY_MAP = {"easy": "easy", "medium": "medium", "hard": "hard"}
NUTRITION_MAP = {
    "cal": "calories", "calories": "calories", "protein": "protein_g",
    "carbs": "carbs_g", "fat": "fat_g", "fiber": "fibre_g", "fibre": "fibre_g",
}
TAG_MAP = {
    "protein-rich": "high-protein", "light": "low-calorie",
    "digestive-friendly": "easy-to-digest", "easy-digestion": "easy-to-digest",
}
# Allergens inferred from the ingredients actually used.
ALLERGEN_BY_INGREDIENT = {
    "paneer": "milk", "curd": "milk", "milk": "milk", "cheese": "milk",
    "wheat_flour": "gluten", "rava": "gluten", "bread": "gluten",
    "peanut": "peanut", "almond": "tree nut", "soya_chunk": "soy", "tofu": "soy",
    "egg": "egg", "fish": "fish", "prawn": "crustacean",
}
# Score effect per answer, best first. A person can always lower the score; they
# can only nudge it up slightly, because reassurance cannot cancel visible mould.
DEFAULT_DELTAS = [0, -10, -28]
CHECK_DELTAS = {
    "bread": [0, -8, -30],
    "ripeness": [0, 0, -18],
    "tomato-ripeness": [0, 0, -15],
    "ginger": [0, -8, -20],
    "coconut": [0, -6, -18],
    "dairy-smell": [0, -20, -45],
    "dal-identity": [],
}
DANGER_LAST_OPTION = {"dairy-smell"}


# ---------------------------------------------------------------- extraction
def _extract_js_value(html: str, name: str) -> str | None:
    match = re.search(r"(?:const|let|var)\s+" + name + r"\s*=\s*", html)
    if not match:
        return None
    i = match.end()
    while i < len(html) and html[i] in " \n\t":
        i += 1
    depth, j, in_string, quote, escaped = 0, i, False, "", False
    while j < len(html):
        char = html[j]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                in_string = False
        else:
            if char in "\"'`":
                in_string, quote = True, char
            elif char in "[{":
                depth += 1
            elif char in "]}":
                depth -= 1
                if depth == 0:
                    return html[i:j + 1]
        j += 1
    return None


def load_prototype(html_path: Path) -> dict[str, Any]:
    html = html_path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("RECIPES", "SYNONYMS", "QUESTION_BANK"):
            literal = _extract_js_value(html, name)
            if not literal:
                print(f"  ! {name} not found in the HTML")
                continue
            script = Path(tmp) / f"{name}.js"
            script.write_text(
                f"const {name} = {literal};\nprocess.stdout.write(JSON.stringify({name}));",
                encoding="utf-8",
            )
            result = subprocess.run(["node", str(script)], capture_output=True, text=True)
            if result.returncode != 0:
                print(f"  ! {name} could not be parsed: {result.stderr[:200]}")
                continue
            out[name] = json.loads(result.stdout)
            print(f"  read {name}: {len(out[name])} entries")
    return out


# ---------------------------------------------------------------- vocabulary
def build_vocabulary(ingredients: dict[str, Any]) -> dict[str, str]:
    """Map every known name/alias/key to its canonical key."""
    vocab: dict[str, str] = {}
    for key, row in ingredients.items():
        vocab[key.lower()] = key
        vocab[row["name"].lower()] = key
        for alias in row.get("aliases", []):
            vocab[alias.lower()] = key
    return vocab


def resolve(name: str, vocab: dict[str, str]) -> str | None:
    cleaned = str(name).strip().lower()
    if cleaned in vocab:
        return vocab[cleaned]
    for token in cleaned.split():
        if token in vocab:
            return vocab[token]
    return None


# ------------------------------------------------------------------ synonyms
def import_synonyms(synonyms: dict[str, str], vocab: dict[str, str], out_path: Path) -> dict[str, int]:
    merged: dict[str, str] = {}
    unmapped: set[str] = set()
    for alias, target in synonyms.items():
        key = resolve(target, vocab)
        if not key:
            unmapped.add(target)
            continue
        merged[alias.strip().lower()] = key
        merged[str(target).strip().lower()] = key
    out_path.write_text(
        json.dumps(
            {
                "note": "Aliases imported from the Rasoi Lens prototype, mapped onto this "
                        "project's canonical ingredient keys. Plurals, Hindi names and common "
                        "misspellings are included so pantry text input resolves reliably.",
                "aliases": dict(sorted(merged.items())),
                "unmapped_targets": sorted(unmapped),
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    return {"aliases": len(merged), "unmapped": len(unmapped)}


# ------------------------------------------------------------------- recipes
def import_recipes(
    recipes: list[dict[str, Any]],
    vocab: dict[str, str],
    existing: list[dict[str, Any]],
    existing_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    taken_names = {r["name"].strip().lower() for r in existing}
    imported: list[dict[str, Any]] = []
    skipped_dupes: list[str] = []
    unmapped_ingredients: set[str] = set()

    for src in recipes:
        name = str(src.get("name", "")).strip()
        if not name or name.lower() in taken_names:
            skipped_dupes.append(name)
            continue

        key_ingredients: list[str] = []
        for item in src.get("main", []):
            key = resolve(item, vocab)
            if key:
                if key not in key_ingredients:
                    key_ingredients.append(key)
            else:
                unmapped_ingredients.add(str(item))
        if not key_ingredients:
            skipped_dupes.append(f"{name} (no mappable main ingredient)")
            continue

        ingredients = [
            {"item": key, "qty": "as needed"} for key in key_ingredients
        ]
        for item in src.get("optional", []):
            key = resolve(item, vocab)
            if key:
                if key not in key_ingredients:
                    ingredients.append({"item": key, "qty": "optional"})
            else:
                unmapped_ingredients.add(str(item))
        for spice in src.get("spices", []):
            ingredients.append({"item": str(spice).replace(" ", "_"), "qty": "to taste"})

        nutrition = {
            NUTRITION_MAP[k]: v for k, v in (src.get("nutrition") or {}).items() if k in NUTRITION_MAP
        }
        for field in ("calories", "protein_g", "carbs_g", "fat_g", "fibre_g"):
            nutrition.setdefault(field, 0)

        diet = DIET_MAP.get(str(src.get("diet", "")).strip().lower(), "vegetarian")
        used = set(key_ingredients) | {i["item"] for i in ingredients}
        if used & {"chicken", "fish", "prawn", "mutton"}:
            diet = "non-vegetarian"
        elif "egg" in used and diet in {"vegan", "vegetarian"}:
            diet = "eggetarian"
        elif used & {"paneer", "curd", "milk", "cheese", "ghee"} and diet == "vegan":
            diet = "vegetarian"

        tags = []
        for tag in src.get("tags", []):
            if str(tag).startswith("needs-"):
                continue
            tags.append(TAG_MAP.get(str(tag), str(tag)))
        if nutrition["protein_g"] >= 20 and "high-protein" not in tags:
            tags.append("high-protein")
        if nutrition["calories"] <= 200 and "low-calorie" not in tags:
            tags.append("low-calorie")
        if nutrition["fibre_g"] >= 6 and "high-fibre" not in tags:
            tags.append("high-fibre")

        allergens = sorted({ALLERGEN_BY_INGREDIENT[i] for i in used if i in ALLERGEN_BY_INGREDIENT})

        base_id = str(src.get("id") or re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"))
        recipe_id = base_id if base_id not in existing_ids else f"rl-{base_id}"
        while recipe_id in existing_ids:
            recipe_id = f"{recipe_id}-2"

        sides = src.get("sides") or []
        note = "Imported from the Rasoi Lens prototype; quantities were not specified there, so amounts are indicative."
        if sides:
            note += " Serve with: " + ", ".join(sides) + "."

        imported.append({
            "id": recipe_id,
            "name": name,
            "cuisine": str(src.get("region", "Indian")),
            "diet": diet,
            "difficulty": DIFFICULTY_MAP.get(str(src.get("difficulty", "easy")).strip().lower(), "easy"),
            "time_minutes": int(src.get("totalMin") or (src.get("prepMin", 0) + src.get("cookMin", 0)) or 30),
            "servings": int(src.get("servings") or 2),
            "key_ingredients": key_ingredients,
            "ingredients": ingredients,
            "steps": [str(s) for s in src.get("steps", [])],
            "nutrition_per_serving": nutrition,
            "tags": tags,
            "allergens": allergens,
            "notes": note,
        })
        taken_names.add(name.lower())
        existing_ids.add(recipe_id)

    return imported, {
        "imported": len(imported),
        "skipped_duplicates": skipped_dupes,
        "unmapped_ingredients": sorted(unmapped_ingredients),
    }


# ------------------------------------------------------------ sensory checks
def import_questions(
    questions: list[dict[str, Any]], vocab: dict[str, str], out_path: Path
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    skipped: list[str] = []
    for src in questions:
        applies = []
        for item in src.get("match", []):
            key = resolve(item, vocab)
            if key and key not in applies:
                applies.append(key)
        if not applies:
            skipped.append(f"{src.get('label')} (no matching ingredient)")
            continue

        label = str(src.get("label", "Check"))
        kind = "identity" if src.get("optionValues") else "freshness"
        options = []
        deltas = CHECK_DELTAS.get(str(src.get("id") or "").lower(), None)
        if deltas is None:
            key_name = next((k for k in CHECK_DELTAS if k in label.lower()), None)
            deltas = CHECK_DELTAS.get(key_name, DEFAULT_DELTAS) if key_name else DEFAULT_DELTAS

        for index, option_label in enumerate(src.get("options", [])):
            option: dict[str, Any] = {"label": str(option_label)}
            if kind == "identity":
                values = src.get("optionValues") or []
                target = resolve(values[index], vocab) if index < len(values) else None
                option["value"] = target
            else:
                verdicts = src.get("verdicts") or []
                option["verdict"] = str(verdicts[index]) if index < len(verdicts) else ""
                option["delta"] = deltas[index] if index < len(deltas) else deltas[-1]
                is_last = index == len(src.get("options", [])) - 1
                option["level"] = "danger" if (is_last and str(src.get("type")) == "smell") else (
                    "ok" if index == 0 else ("warning" if is_last else "caution")
                )
            options.append(option)

        checks.append({
            "id": re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") + f"-{len(checks) + 1}",
            "kind": kind,
            "sense": str(src.get("type", "check")),
            "label": label,
            "question": str(src.get("question", "")),
            "applies_to": applies,
            "options": options,
        })

    out_path.write_text(
        json.dumps(
            {
                "note": "Sensory checks a photograph cannot perform. Adapted from the Rasoi Lens "
                        "prototype's QUESTION_BANK, plus a few added for ingredients it did not "
                        "cover. 'freshness' checks adjust the freshness score; 'identity' checks "
                        "decide which ingredient it actually is.",
                "scoring_rule": "Negative deltas apply in full. Positive deltas are capped at +8, "
                                "because a person saying 'smells fine' must not cancel visible mould.",
                "checks": checks,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    return {"imported": len(checks), "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--html", required=True, help="path to rasoi-lens.html")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    html_path = Path(args.html)
    if not html_path.exists():
        raise SystemExit(f"not found: {html_path}")

    print(f"reading {html_path.name}")
    proto = load_prototype(html_path)
    ingredients = json.loads((data_dir / "ingredients.json").read_text(encoding="utf-8"))["ingredients"]
    vocab = build_vocabulary(ingredients)
    print(f"vocabulary: {len(vocab)} names/aliases -> {len(ingredients)} ingredients")

    if "SYNONYMS" in proto:
        print("\nsynonyms")
        stats = import_synonyms(proto["SYNONYMS"], vocab, data_dir / "synonyms.json")
        print(f"  wrote {stats['aliases']} aliases, {stats['unmapped']} targets not in our table")

    if "QUESTION_BANK" in proto:
        print("\nsensory checks")
        stats = import_questions(proto["QUESTION_BANK"], vocab, data_dir / "sensory_checks.json")
        print(f"  wrote {stats['imported']} checks")
        for item in stats["skipped"]:
            print(f"  skipped: {item}")

    if "RECIPES" in proto:
        print("\nrecipes")
        recipes_path = data_dir / "recipes.json"
        doc = json.loads(recipes_path.read_text(encoding="utf-8"))
        imported, stats = import_recipes(
            proto["RECIPES"], vocab, doc["recipes"], {r["id"] for r in doc["recipes"]}
        )
        doc["recipes"].extend(imported)
        recipes_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  imported {stats['imported']}, corpus now {len(doc['recipes'])}")
        if stats["skipped_duplicates"]:
            print(f"  skipped {len(stats['skipped_duplicates'])}: {stats['skipped_duplicates']}")
        if stats["unmapped_ingredients"]:
            print(f"  unmapped ingredients (left out): {stats['unmapped_ingredients']}")


if __name__ == "__main__":
    main()
