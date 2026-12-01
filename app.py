"""Flask entry point.

    python app.py                 # dev server on http://127.0.0.1:5000
    flask --app app run --debug   # equivalent, with the reloader

Every route under /api returns JSON, including errors, so the frontend never has
to parse an HTML error page.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.datastructures import FileStorage

from config import Config
from foodai.imageio import ImageDecodeError
from foodai.pipeline import AnalyzeOptions, FoodAnalyzer
from foodai.recommender import GOALS

DIETS = [
    ("any", "Any diet"),
    ("vegan", "Vegan only"),
    ("vegetarian", "Vegetarian (dairy ok)"),
    ("eggetarian", "Vegetarian + egg"),
    ("non-vegetarian", "Non-vegetarian"),
]

DIFFICULTIES = [("any", "Any difficulty"), ("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard")]


def _csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _answers(value: Any) -> dict[str, int]:
    """Parse the sensory answers field: {"check-id": option_index, ...}."""
    if not value:
        return {}
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, int] = {}
    for key, index in parsed.items():
        try:
            out[str(key)] = int(index)
        except (TypeError, ValueError):
            continue
    return out


def _int(value: Any, default: int | None = None) -> int | None:
    if value in (None, "", "any"):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def create_app(config_object: type = Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_object)

    analyzer = FoodAnalyzer(
        data_dir=app.config["DATA_DIR"],
        food_model=app.config["FOOD_MODEL"],
        freshness_model=app.config["FRESHNESS_MODEL"],
        clip_dir=app.config["CLIP_DIR"],
        classifier_backend=app.config["CLASSIFIER_BACKEND"],
        memory_path=app.config["MEMORY_PATH"],
        head_path=app.config["HEAD_PATH"],
        learn_from_corrections=app.config["LEARN_FROM_CORRECTIONS"],
    )
    app.extensions["analyzer"] = analyzer

    # -- pages ---------------------------------------------------------------
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            goals=[(k, v["label"]) for k, v in GOALS.items()],
            diets=DIETS,
            difficulties=DIFFICULTIES,
            allergens=analyzer.store.all_allergens(),
            capabilities=analyzer.capabilities(),
            stats=analyzer.store.stats(),
        )

    # -- API -----------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "capabilities": analyzer.capabilities()})

    @app.get("/api/memory")
    def memory_status():
        return jsonify({"ok": True, "memory": analyzer.memory.describe()})

    @app.post("/api/memory/clear")
    def memory_clear():
        payload = request.get_json(silent=True) or request.form
        label = (payload.get("label") or "").strip() or None
        result = analyzer.memory.clear(label)
        return jsonify({"ok": True, **result, "memory": analyzer.memory.describe()})

    @app.get("/api/ingredients")
    def ingredients():
        rows = []
        for key, row in analyzer.store.ingredients.items():
            rows.append({
                "key": key,
                "name": row["name"],
                "aliases": row.get("aliases", []),
                "perish_class": row.get("perish_class"),
                "shelf_life_days": row.get("shelf_life_days"),
                "nutrition_per_100g": row["nutrition_per_100g"],
            })
        rows.sort(key=lambda r: r["name"])
        return jsonify({"count": len(rows), "ingredients": rows})

    @app.get("/api/recipes")
    def recipes():
        keys: list[str] = []
        unresolved: list[str] = []
        for item in _csv(request.args.get("ingredients")):
            key = analyzer.store.resolve(item)
            if key is None:
                unresolved.append(item)
            elif key not in keys:
                keys.append(key)
        if not keys:
            return jsonify({"ok": False, "error": "Pass at least one recognised ingredient, "
                                                   "e.g. ?ingredients=tomato,onion"}), 400
        result = analyzer.book.recommend(
            keys,
            diet=request.args.get("diet"),
            goal=request.args.get("goal", "any"),
            max_time=_int(request.args.get("max_time")),
            difficulty=request.args.get("difficulty"),
            exclude_allergens=_csv(request.args.get("allergens")),
            limit=_int(request.args.get("limit"), 12) or 12,
        )
        result["ok"] = True
        result["unresolved_ingredients"] = unresolved
        return jsonify(result)

    @app.get("/api/recipes/<recipe_id>")
    def recipe_detail(recipe_id: str):
        row = analyzer.store.recipe(recipe_id)
        if not row:
            return jsonify({"ok": False, "error": f"No recipe with id '{recipe_id}'"}), 404
        return jsonify({"ok": True, "recipe": row})

    @app.post("/api/analyze")
    def analyze():
        upload = request.files.get("image")
        if upload is None:
            # Some clients post the file as an ordinary form field; accept that too.
            candidate = request.form.get("image")
            upload = candidate if isinstance(candidate, FileStorage) else None
        if upload is None or not upload.filename:
            return jsonify({"ok": False, "error": "No image uploaded. Send a file in the "
                                                  "'image' field."}), 400

        extension = upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""
        if extension and extension not in app.config["ALLOWED_EXTENSIONS"]:
            return jsonify({
                "ok": False,
                "error": f"'{extension}' is not supported. Use "
                         f"{', '.join(sorted(app.config['ALLOWED_EXTENSIONS']))}.",
            }), 415

        form = request.form
        if form.get("learn") in {"0", "false", "False"}:
            analyzer.memory.enabled = False
        else:
            analyzer.memory.enabled = app.config["LEARN_FROM_CORRECTIONS"]
        options = AnalyzeOptions(
            diet=form.get("diet") or None,
            goal=form.get("goal", "any"),
            max_time=_int(form.get("max_time")),
            difficulty=form.get("difficulty") or None,
            exclude_allergens=_csv(form.get("allergens")),
            extra_ingredients=_csv(form.get("extra")),
            ingredient=(form.get("ingredient") or "").strip() or None,
            answers=_answers(form.get("answers")),
            limit=_int(form.get("limit"), app.config["DEFAULT_RECIPE_LIMIT"])
            or app.config["DEFAULT_RECIPE_LIMIT"],
            reference_grams=_int(form.get("grams"), int(app.config["REFERENCE_GRAMS"]))
            or app.config["REFERENCE_GRAMS"],
        )

        try:
            payload = analyzer.analyze_bytes(upload.read(), options)
        except ImageDecodeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 422
        return jsonify(payload)

    # -- error handling ------------------------------------------------------
    @app.errorhandler(413)
    def too_large(_err):
        limit_mb = app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024)
        return jsonify({"ok": False, "error": f"Image is larger than {limit_mb:.0f} MB."}), 413

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"ok": False, "error": "Not found."}), 404

    @app.errorhandler(500)
    def server_error(err):
        app.logger.exception("Unhandled error: %s", err)
        return jsonify({"ok": False, "error": "Something went wrong on the server."}), 500

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")  # set HOST=0.0.0.0 inside a container
    app.run(host=host, port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
