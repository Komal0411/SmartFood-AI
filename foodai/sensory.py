"""Sensory checks: the questions a photograph cannot answer.

A camera cannot smell milk, press a tomato, shake a coconut or taste salt from
sugar. The prototype's question bank encoded exactly that insight, so it is wired
in here as a first-class part of the freshness verdict rather than a help page.

Two kinds of check:

* ``freshness`` - press / smell / shake / look. Each answer carries a score delta
  and a level. Answers adjust the CV score, and one "clearly off" answer overrides
  the verdict to discard regardless of what the photo showed.
* ``identity`` - dals, flours and powders look alike in photos. Answering these
  picks the actual ingredient, which then flows through freshness, nutrition and
  the recipe matcher.

Asymmetry is deliberate: a negative delta applies in full, a positive one is capped
at +8. A person saying "smells fine" must not be able to cancel visible mould, but
a person saying "this is slimy" should absolutely be able to overrule a clean photo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .freshness import cookability_verdict, grade_for

POSITIVE_CAP = 8.0
DANGER_SCORE_CAP = 25.0

DISCARD_DETAIL = (
    "You reported a clear sign of spoilage that a photograph cannot detect. That "
    "overrides the image score - discard it."
)


class SensoryChecks:
    def __init__(self, data_dir: str | Path) -> None:
        self.checks: list[dict[str, Any]] = []
        path = Path(data_dir) / "sensory_checks.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as fh:
                self.checks = json.load(fh).get("checks", [])

    # -- lookup --------------------------------------------------------------
    def for_ingredient(self, key: str | None) -> list[dict[str, Any]]:
        """Checks that apply to this ingredient, ready to render as questions."""
        if not key:
            return []
        return [check for check in self.checks if key in check.get("applies_to", [])]

    def _find(self, check_id: str) -> dict[str, Any] | None:
        for check in self.checks:
            if check["id"] == check_id:
                return check
        return None

    # -- identity ------------------------------------------------------------
    def resolve_identity(self, answers: dict[str, int]) -> str | None:
        """If an identity question was answered, return the ingredient it names."""
        for check_id, index in (answers or {}).items():
            check = self._find(str(check_id))
            if not check or check.get("kind") != "identity":
                continue
            options = check.get("options", [])
            if isinstance(index, int) and 0 <= index < len(options):
                value = options[index].get("value")
                if value:
                    return str(value)
        return None

    # -- freshness -----------------------------------------------------------
    def apply(
        self,
        answers: dict[str, int],
        key: str | None,
        freshness: dict[str, Any],
    ) -> dict[str, Any]:
        """Adjust a freshness result using the answers supplied for this ingredient."""
        applicable = self.for_ingredient(key)
        answered: list[dict[str, Any]] = []
        delta_total = 0.0
        danger = False

        for check in applicable:
            if check.get("kind") != "freshness":
                continue
            check_id = check["id"]
            if check_id not in (answers or {}):
                continue
            index = answers[check_id]
            options = check.get("options", [])
            if not isinstance(index, int) or not (0 <= index < len(options)):
                continue
            option = options[index]
            delta = float(option.get("delta", 0.0))
            if delta > 0:
                delta = min(delta, POSITIVE_CAP)
            delta_total += delta
            if option.get("level") == "danger":
                danger = True
            answered.append({
                "check_id": check_id,
                "label": check.get("label", ""),
                "sense": check.get("sense", ""),
                "answer": option.get("label", ""),
                "verdict": option.get("verdict", ""),
                "delta": round(delta, 1),
                "level": option.get("level", "ok"),
            })

        before = float(freshness.get("score", 0.0))
        after = max(3.0, min(99.0, before + delta_total))
        if danger:
            after = min(after, DANGER_SCORE_CAP)
        after = round(after, 1)

        grade = grade_for(after)
        verdict = cookability_verdict(after)
        if danger:
            verdict = {
                "verdict": "No - discard",
                "detail": DISCARD_DETAIL,
                "level": "danger",
            }

        return {
            "available": applicable,
            "answered": answered,
            "delta": round(delta_total, 1),
            "score_before": round(before, 1),
            "score_after": after,
            "grade": grade,
            "verdict": verdict["verdict"],
            "verdict_detail": verdict["detail"],
            "verdict_level": verdict["level"],
            "overridden_by_senses": danger,
            "note": (
                "Your answers moved the score by "
                f"{delta_total:+.0f} points." if answered else
                "No sensory answers given; the score is from the photograph alone."
            ),
        }
