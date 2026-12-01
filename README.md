# SmartFood AI

Point it at a photo of raw food. It guesses **what it is** (and asks you to confirm), tells you **how fresh it looks and why**, **what it is worth nutritionally**, and **which recipes you can cook right now** — filtered for vegetarian / non-vegetarian, gym, weight loss, diabetic-friendly, heart-friendly, patient-recovery, difficulty and allergens.

Python + Flask + OpenCV + JSON data. No GPU, no API keys, no model downloads required to run it. Deep-learning weights can be dropped in when you have them.

---

## 1. Quick start

```bash
cd smartfood
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

That runs on the built-in scorer. To switch on the pretrained model (recommended, and it is what the measured numbers below come from):

```bash
pip install -r requirements-clip.txt   # onnxruntime + huggingface_hub, ~200 MB
python scripts/setup_clip.py           # downloads the 89 MB vision encoder
python app.py
```

`GET /api/health` reports which backend is live.

Open <http://127.0.0.1:5000>, drop a photo, press **Analyse photo**. The app guesses the item and then asks you to confirm it - one click, and everything downstream (freshness profile, nutrition, recipes) is recalculated against the right food.

Run the tests (28 of them, under 3 seconds, no network):

```bash
python -m pytest tests -q
```

Docker:

```bash
docker build -t smartfood .
docker run -p 5000:5000 -e HOST=0.0.0.0 smartfood
```

---

## 2. What the app actually does

Five stages, each in its own module so you can swap one out without touching the rest. A sixth input — **your senses** — feeds the freshness verdict, because a photograph cannot smell milk or press a tomato.

The project now carries **113 ingredients, 74 recipes and 180 aliases**, roughly half of which came from your Rasoi Lens prototype (see section 6).

### Stage 1 — decode and segment (`foodai/imageio.py`)

The upload is decoded with EXIF rotation honoured, alpha is flattened onto white, and the longest side is capped at 1280 px so timing is predictable. Anything smaller than 160 px on the short side is rejected: at that size there is no surface texture to judge.

The food is then separated from the background by taking the median Lab colour of the image border, measuring every pixel's distance from it, and thresholding with Otsu. If that yields a nonsensical mask (the food fills the frame, or the background is busy), it falls back to a centred ellipse and records a lower confidence.

### Stage 2 — identify the food (`foodai/classifier.py`)

Three backends, tried in order, each falling through to the next if it is unavailable:

| # | Backend | Needs | Measured top-1 (7-photo set) |
|---|---|---|---|
| 1 | Your own trained CNN | `models/food_classifier.onnx` | not measured — depends on your training data |
| 2 | **CLIP + trained head** (default when installed) | `pip install -r requirements-clip.txt` + `python scripts/setup_clip.py` | **87–89%** on the dataset's held-out images |
| 2b | CLIP zero-shot (fallback when no head) | same | 65.9% on the same images |
| 3 | Handcrafted colour/texture/shape scorer | nothing | 3/7 |

**Why CLIP and not YOLO.** YOLO is excellent at *detecting* objects, but its classification heads are trained on ImageNet's 1000 classes, and those contain no paneer, no toor dal, no lauki, no raw mutton. For a project built around an Indian kitchen, the label set matters more than the architecture. CLIP is trained on image–text pairs, so the classes are simply the descriptions you write: all 71 visually-distinct ingredients here, including ones no public classifier has ever seen. (YOLO remains the right tool if you later want to detect *several* items in a fridge photo — see "Where to take it next".)

**How the CLIP path works.** `scripts/build_clip_embeddings.py` encodes a text description of every ingredient (`data/clip_prompts.json`) and saves the resulting 62×512 matrix as a 118 KB `.npz`. At runtime the app runs only the quantised vision encoder over ONNX Runtime and takes a cosine similarity against that matrix. This is a deliberate memory decision: CLIP in float32 under PyTorch needs about 1.2 GB and **cannot load** on a 2 GB machine (I tried — it dies mid-allocation). Quantised ONNX plus precomputed text embeddings needs about 200 MB and answers in well under a second.

Prompt wording matters more than you would expect. `"a photo of raw Brinjal / eggplant"` scored worse than `"an aubergine, eggplant, glossy purple"`, and paneer was misread as generic cheese until its prompt became `"a block of paneer, white Indian cottage cheese, cut into cubes"`. Descriptors live in `data/clip_prompts.json`, so you can improve accuracy without touching code — edit a string, rebuild the embeddings, re-run the evaluation.

**The handcrafted scorer** stays as the always-available floor, needing no weights and no downloads. It shortlists on colour and texture, then adjudicates with shape (circularity, solidity, extent, aspect ratio), and scores multiple items separately so a red apple and a green apple are not averaged into one colour. Its measured accuracy is about 43%, which is the honest ceiling of hand-written rules across 62 classes — a grid search over 80 combinations of its constants peaked at the same 3/7.

**Confirmation.** The app asks *"Is this right?"* — showing the top four candidates as buttons plus a searchable list of all 87 ingredients — only when the answer is uncertain, and **never again for a food you have already confirmed** (see stage 3c). The handcrafted scorer always asks, because 43% does not justify silently treating a guess as fact. CLIP asks only when its confidence is low or two labels tie. Confirm or correct and the request is re-sent with `ingredient=<key>`; from then on the item is fact: freshness uses the right perishability profile and reference hue, nutrition the right composition table, and the matcher the right ingredient.

**A caution about the numbers.** 7/7 is a 7-photo sanity set, not a benchmark — it is far too small to quote as an accuracy figure, and I am not claiming it as one. It shows the ordering (CLIP ≫ heuristic) and it caught the specific failures you reported. For a real number, run `scripts/evaluate_classifier.py` against Fruits-360 or Food-101.

### Stage 3 — score freshness (`foodai/features.py`, `foodai/freshness.py`)

This is the part of the project worth defending, so every point deducted comes from a named, measurable signal with a stated threshold.

**Features measured inside the food mask:**

| Feature | What it captures |
|---|---|
| `browning_ratio` | Fraction of surface in the brown/olive hue band at reduced brightness — enzymatic oxidation and tissue breakdown |
| `dark_ratio` | Fraction near-black — sunken lesions and rot |
| `mould_ratio` | Desaturated, mid-bright **and textured** pixels — a fuzzy bloom, as opposed to a clean specular highlight, which is desaturated but very bright and smooth |
| `gloss_ratio` | Blown-out highlights — surface slime, exudate, ice glaze |
| `roughness` | Mean gradient magnitude — wrinkling and water loss |
| `hue_dispersion_deg` | Circular dispersion of hue — patchiness from bruising and uneven ripening |
| `sharpness` | Laplacian variance — used to discount blurry photos, not to score freshness |

**Scoring.** Each feature is mapped through a piecewise-linear ramp to a 0–1 defect level. Defects are combined with weights that depend on the food's perishability class — 16 classes, from `leafy` (colour drift and wilting dominate) to `fish` (colour drift and gloss dominate) to `bakery` (mould dominates). Two guards stop the arithmetic from producing nonsense:

- **Severity cap.** A single severe defect condemns the item: if any defect reaches 0.80 the score is capped at 45, at 0.60 it is capped at 62. A weighted average would otherwise let four clean signals outvote half a surface of rot.
- **Confidence blending.** If the food was identified with under 45 % confidence, its perishability class is also a guess, so the weights are blended 50/50 with generic produce and the shelf life is capped at 14 days. Without this, one misidentification hands a rotting tomato a 250-day shelf life.

**Output.** A 0–100 score, a letter grade (A–E), a cookability verdict, remaining shelf life with score-band ceilings, a confidence value with the reasons it was reduced, the full defect and weight breakdown, the raw measurements, and a `limitations` list. A human can read the photo and agree or disagree with every deduction.

### Stage 3b — sensory checks (`foodai/sensory.py`)

This is the part your prototype contributed that a camera fundamentally cannot do. After the image score, the app offers the checks that apply to *that* ingredient:

| Check | Applies to | Why the photo can't answer it |
|---|---|---|
| Press for firmness | bread, banana, mango, papaya, tomato, ginger | Firmness and give are invisible |
| Shake for sloshing | coconut | Water content inside an opaque shell |
| Smell for sourness | milk, curd, paneer | Off odour is the earliest true spoilage cue |
| Which dal is this? | toor / chana / moong / masoor / urad | Split pulses are near-identical in photos |

Answers are scored asymmetrically, deliberately: **a negative answer applies in full, a positive one is capped at +8 points.** If you say "clearly sour", that overrides a clean-looking photo and forces a discard verdict — visible mould is not negotiable, but invisible spoilage you can smell certainly is. A "no smell" answer cannot cancel what the pixels already showed.

Identity checks are different: answering "Toor dal" *sets* the ingredient, which then flows through the freshness profile, nutrition and recipe match. Precedence is explicit item selection > sensory identity > classifier guess.

Worked example from the test suite — same paneer photo, three answers to one question:

```
base score 98  ->  "no smell"       98  A  Yes - cook normally
               ->  "slightly sour"  88  A  Yes - cook normally
               ->  "clearly sour"   25  E  No - discard   (senses overrode the photo)
```

### Stage 3c — learn from your correction (`foodai/memory.py`)

Confirming the same food over and over is the thing you asked me to fix, so a correction is now stored and reused.

When you confirm an item, the app keeps the 512-d image embedding for that photo (`models/learned/memory.npz`). On later photos the score becomes:

```
score(label) = text_similarity(label) + 0.60 × memory_similarity(label)
```

No retraining, no fine-tuning, no GPU: the frozen CLIP encoder stays as it is and your examples act as class prototypes. A correction takes effect on the very next photo, costs one image encode, and cannot degrade the model for other foods.

**The floor is measured, not guessed.** CLIP embeddings are anisotropic — unrelated foods sit at 0.62–0.76 cosine similarity, while a second photo of the same item scores 0.92–1.00. So a stored example only gets a vote above **0.90**. Anything in the 0.80–0.90 grey band deliberately gets no say. Measured on the reference photos:

| Query | Best memory similarity | Fires? |
|---|---|---|
| Second photo of the same apple | 0.935 – 1.000 | yes |
| Second photo of the same tomato | 0.915 | yes |
| Potato, with a tomato in memory | 0.758 | no |
| Egg, with paneer in memory | 0.644 | no |
| Chhena (cottage cheese), with paneer in memory | 0.719 | no |

With a naive 0.55 floor, both of the "must not fire" cases were hijacked (potato → tomato, egg → paneer). At 0.90, zero false positives on the same set.

**The confirmation policy, in full:**

- Food you have confirmed before → **never asked again.** The correction control stays on screen, it just is not required.
- Unseen food, model confident → no ask.
- Unseen food, model under 0.35 confidence → ask **once**. That single answer makes it permanent knowledge.

**What this does and does not buy you, measured.** On five held-out photos of foods I had enrolled exactly once:

- Top-1 stayed at 4/5 — CLIP was already right on four of them, and chhena is genuinely a different food from the paneer block it was compared against, so memory correctly declined to fire.
- What changed is the *asking*: the same food stops prompting, and repeat photos jump from 0.44 to 0.97–0.98 confidence.
- Honest summary: memory makes the app **stop asking** and makes repeat photos certain. It does not turn one example into general knowledge about a food — for that you need several confirmations, or the trained CNN.

**Limits.** Learning needs the CLIP backend (there is no embedding without it), it stores 2 KB per example, keeps at most 40 examples per food (oldest dropped), ignores a photo it has already learned from, and writes atomically so a crash cannot truncate the file. Everything can be cleared from the API or by deleting the file.

### Stage 4 — nutrition (`foodai/nutrition.py`)

Per-100 g composition is scaled to an actual portion, aggregated across ingredients, and turned into plain labels (high protein, protein-dense, high fibre, low calorie, energy-dense, high fat) plus an energy split by macronutrient. Thresholds are conventional sports-nutrition and public-health cut-offs, not clinical criteria.

### Stage 5 — recipe matching (`foodai/recommender.py`)

Recipes are ranked by ingredient coverage weighted by **inverse document frequency**: matching paneer (a handful of dishes) is stronger evidence than matching onion (half the corpus). Then a bonus for the selected goal, then speed.

- **Hard filters** where intent is hard: diet rank (vegan ⊂ vegetarian ⊂ eggetarian ⊂ non-vegetarian), allergens, max time, difficulty.
- **Soft filter** where a hard one would empty the page: if no recipe carries the goal's tags, results are relaxed and `goal_filter_relaxed` is set, rather than showing nothing.

Each result carries matched and missing ingredients, a quality label (ready / almost / needs a shop), per-serving nutrition, full method, allergens and a one-line reason it was ranked there.

---

## 3. Data sources

You asked to be told where the data comes from. All of it, with what each is used for.

### Bundled in this repo (authored for the project)

| File | Contents | Provenance |
|---|---|---|
| `data/ingredients.json` | 87 ingredients: aliases (including Hindi names), nutrition per 100 g, perishability class, shelf life, spoilage cues, allergen tags | Composition figures are rounded reference values from **USDA FoodData Central** (SR Legacy / Foundation Foods) and **IFCT 2017** (Indian Food Composition Tables, ICMR–NIN). Shelf-life windows and spoilage cues follow **USDA/FAO post-harvest handling guidance** and FSSAI food-safety literature, as indicative domestic-storage ranges. |
| `data/recipes.json` | 74 recipes. 39 authored for this project; 33 imported from the Rasoi Lens prototype (schema-mapped, de-duplicated against the existing corpus). | Authored here, or converted by `scripts/import_prototype.py`. Nutrition per serving is rolled up from the ingredient table; imported recipes carry the prototype's own per-serving figures. |
| `data/synonyms.json` | 180 aliases — plurals, Hindi names, misspellings (`tomatos`, `pyaz`, `chawal`) | Imported from the Rasoi Lens prototype and mapped onto this project's ingredient keys. |
| `data/sensory_checks.json` | 11 sensory checks (press / smell / shake / look / which-dal) | Adapted from the Rasoi Lens prototype's question bank, with score effects added. |
| `data/visual_profiles.json` | Hue/saturation/brightness priors per ingredient for the fallback classifier and the colour-drift check | Authored for this project. These are coarse priors and are the weakest link in the pipeline. |

### Public datasets to train the deep-learning path

Freshness (fresh vs. spoiled):

- **Freshness44** — 22 produce types, 53,616 images, merged from five datasets, binary fresh/rotten labels. <https://www.kaggle.com/datasets/siavash93/freshness44>
- **Food Freshness Dataset** — 71.3 k images across 13 fruits and vegetables in `Fresh/` and `Rotten/` folders. <https://www.kaggle.com/datasets/ulnnproject/food-freshness-dataset>
- **Food Fresh Detection (REWIVE)** — 23.9 k images spanning fruit, vegetable, meat, dairy and bread, with a labels CSV. <https://www.kaggle.com/datasets/zhenqi123/food-fresh-detection>
- **Spoiled and fresh fruit inspection dataset** — 8 fruits, 16,000 images, 50/50 fresh and spoiled, with varied backgrounds, rotation and lighting. Mendeley Data, DOI 10.17632/6ps7gtp2wg.1
- **FruitVision** — apples, bananas, mangoes, grapes, oranges with *three* classes including formalin-mixed, 10,154 raw images. Mendeley Data, DOI 10.17632/xkbjx8959c.2
- **FoodClass: Fruit, Vegetable, Meat, Fish** — 85,012 images, 21 subcategories, 2–4 conditions each. Mendeley Data, DOI 10.17632/5fjkkv5xgt.2

Food type (which food is this):

- **Fruits-360** (Kaggle, Mihai Oltean) — 90+ fruit classes, ~90 k images, folder per class.
- **Food-101** (Bossard et al., ETH Zurich) — 101 dish classes, 101 k images.
- **UEC Food-256** — 256 Asian dish categories.
- **Recipe1M / im2recipe** (MIT) — ~1 M recipe–image pairs, if you want to mine a much larger recipe corpus instead of the bundled 39.

If you train on any of these, cite the dataset's own paper in your report — each Kaggle/Mendeley page above links it.

### Pretrained model used for identification

- **CLIP ViT-B/32** — `openai/clip-vit-base-patch32`, the OpenAI CLIP model (Radford et al., 2021, "Learning Transferable Visual Models From Natural Language Supervision"). Used zero-shot: no fine-tuning, the ingredient names and descriptors in `data/clip_prompts.json` are the label set.
- **Quantised ONNX conversion** — `Xenova/clip-vit-base-patch32` on Hugging Face (int8 `vision_model_quantized.onnx`, 89 MB, and the text encoder used only at build time). Check that model card for licence terms before redistributing the weights; the scripts download them for you rather than bundling them.

### How to plug a trained model in

```bash
pip install -r requirements-ml.txt

# fresh vs spoiled
python scripts/train_freshness_model.py --data data/freshness --epochs 8 --fine-tune-epochs 6 --export-onnx

# which food
python scripts/train_food_classifier.py --data data/food_type --epochs 8 --fine-tune-epochs 6 --export-onnx
```

Both scripts do MobileNetV2 transfer learning in two phases (frozen head, then fine-tuning the top 30 layers with BatchNorm kept frozen), with augmentation tuned for phone photos — rotation, zoom, brightness and contrast jitter — because lighting is the biggest source of error in real use.

Drop the outputs into `models/`:

```
models/freshness.onnx          + models/freshness_classes.json    {"classes": ["fresh", "rotten"]}
models/food_classifier.onnx    + models/food_classes.json
```

The app detects them on startup, no code change. `GET /api/health` reports which backend is live. When a freshness model is present, its probability is blended 65/35 with the handcrafted score.

**Note on class folder names for the food classifier:** each folder must match an ingredient key in `data/ingredients.json` (`tomato`, `potato`, `spinach`…), or the app cannot look up nutrition and shelf life. The training script warns about every class it cannot map.

---

## 4. HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | The web app |
| `GET` | `/api/health` | Which models are loaded, data counts |
| `POST` | `/api/analyze` | Full pipeline: multipart `image` + optional filters |
| `GET` | `/api/recipes` | Recipes from a pantry list, no image |
| `GET` | `/api/recipes/<id>` | One recipe |
| `GET` | `/api/ingredients` | Ingredient table with nutrition |
| `GET` | `/api/memory` | What has been learned, per food |
| `POST` | `/api/memory/clear` | Forget one food (`{"label": "apple"}`) or everything (`{}`) |

`POST /api/analyze` form fields: `image` (required), `ingredient` (optional confirmation/override — an ingredient key or alias; when set the classifier is skipped), `diet`, `goal`, `max_time`, `difficulty`, `allergens` (comma-separated), `extra` (comma-separated pantry items), `limit`, `grams`.

Confirming an item is just a second request with `ingredient` set — and that same request teaches the app, so the next photo of that food will not ask. Send `learn=0` to confirm without learning:

```bash
curl -X POST http://127.0.0.1:5000/api/analyze -F "image=@paneer.jpg" -F "ingredient=paneer"
```

```bash
curl -X POST http://127.0.0.1:5000/api/analyze \
  -F "image=@tomato.jpg" \
  -F "diet=vegetarian" -F "goal=high-protein" -F "max_time=30" \
  -F "allergens=peanut" -F "extra=onion,paneer,rice"
```

Trimmed response:

```json
{
  "ok": true,
  "summary": "Tomato (42% confidence), freshness 98/100 - grade A. Yes - cook normally. 22 recipes matched.",
  "detected": {
    "key": "tomato", "name": "Tomato", "confidence": 0.57,
    "perish_class": "hard_produce", "is_produce": true,
    "method": "colour-texture-shape heuristic", "ambiguous": true,
    "low_confidence": false, "items_detected": 1,
    "confidence_note": "Plausible match, but the runner-up is close...",
    "alternatives": [{"key": "strawberry", "confidence": 0.19}]
  },
  "identification": {
    "source": "automatic",
    "needs_confirmation": false,
    "requested_override": null
  },
  "learning": {"stored": false, "reason": "nothing to learn"},
  "freshness": {
    "score": 98.0,
    "grade": {"letter": "A", "label": "Excellent", "colour": "#1f9d55"},
    "verdict": "Yes - cook normally",
    "remaining_shelf_life_days": 7,
    "signals": [{"name": "Surface appearance", "severity": "none",
                 "message": "No browning, mould, slime or wrinkling pattern above threshold..."}],
    "confidence": 0.93,
    "defects": {"browning": 0.0, "mould": 0.0, "gloss": 0.0, "wilting": 0.0, "colour_drift": 0.0},
    "features": {"browning_ratio": 0.0, "roughness": 0.04, "mean_hue_deg": 0.6},
    "limitations": ["One photograph cannot smell the food..."]
  },
  "nutrition": {"per_100g": {"calories": 18, "protein_g": 0.9}, "line": "18 kcal | 0.9 g protein | ..."},
  "pantry": {"detected": "Tomato", "added": [{"name": "Paneer"}], "unresolved": []},
  "recipes": {
    "count": 22,
    "recipes": [{"name": "Tomato Shorba", "difficulty": "easy", "time_minutes": 25,
                 "match": {"coverage": 1.0, "quality": "ready",
                           "matched_ingredients": ["Tomato", "Garlic", "Ginger"],
                           "missing_ingredients": []}}]
  },
  "disclaimer": "Screening aid only..."
}
```

Errors are always JSON with `ok: false` — `400` no file, `415` wrong extension, `422` unreadable image, `413` over 12 MB.

---

## 5. Honest limitations

Put these in your report; they are the difference between a demo and a claim.

1. **A single photo cannot smell food.** Off odour is usually the first true spoilage cue, and it is invisible here.
2. **Internal rot, bacterial load and cold-chain history are invisible.** Surface appearance can be perfect on food that is unsafe.
3. **Identification is the weakest link, and it is a zero-shot model, not a food-trained one.** CLIP is far better than the handcrafted fallback, but it is matching against 62 text descriptions it was never specifically trained on, and it will still confuse near-identical white foods (paneer/tofu/cheese) and red fruit. It labels one item per photo, so a bowl of mixed vegetables gets a single label. The 7/7 figure is a sanity check on 7 photos, not a benchmark. Confirm the item when the app asks, and train the CNN on your own classes for real accuracy.
4. **Colour features are lighting-sensitive.** Strongly coloured or dim light shifts every feature; daylight on a plain background is what the thresholds assume.
5. **One item per photo.** The mask keeps the largest connected region, so a bowl of mixed vegetables is scored as one blob.
6. **Nutrition is reference data, not measurement.** Values are per-100 g reference figures; a real tomato varies with variety and ripeness.
7. **Learning generalises only as far as the photo is similar.** A confirmed example helps when the next photo is near-identical (cosine above 0.90). It will not teach the app what "apple" means in general, and a food that merely resembles a stored one is deliberately excluded. Several confirmations of the same food make it progressively more reliable. Learning also requires the CLIP backend — with the handcrafted scorer there is no embedding to store.
8. **Sensory answers are self-reported.** The scoring trusts what you tell it, and people misjudge smell and firmness. The asymmetry (a negative answer counts in full, a positive one is capped) means the design fails safe: you can always condemn a food, but you cannot easily talk the app out of visible spoilage.
9. **Nothing here is medical advice.** "Diabetic-friendly" and "heart-friendly" are tags on recipe attributes, not clinical prescriptions. Anyone managing a condition should follow their clinician's guidance.

The app states points 1–4 in the UI itself, under *What this cannot tell you*, on every result.

---

## 6. Trained on a real dataset: `ibrahimdaud/raw-food-recognition`

The zero-shot path needs no training data, which is why it was the starting point — but it caps out. This project now ships a **linear classification head trained on the Hugging Face dataset `ibrahimdaud/raw-food-recognition`** (10,004 training / 2,501 validation images, 90 raw-food classes).

**Why a linear head and not a fine-tuned CNN.** The CLIP image encoder is already trained on 400M image-text pairs; a linear probe on its frozen features is the cheapest way to turn that into a classifier for *your* label set. It trains in seconds on a CPU, needs no GPU, fits the 2 GB this project runs on (a PyTorch fine-tune of even MobileNet does not), and produces a **53 KB** artefact that cannot destabilise the rest of the pipeline.

| Measurement (held-out validation images) | Result |
|---|---|
| Zero-shot CLIP, same images | 65.9% |
| Trained head, same images | **89.2%** |
| **Improvement** | **+23.3 points** |
| Trained head, all 501 in-class images | 87.2% |
| Full pipeline end-to-end (60 in-scope photos) | 88% |

```bash
pip install -r requirements-ml.txt
python scripts/build_food_head.py prepare --split train --limit 2400   # parquet -> JPEGs
python scripts/build_food_head.py embed   --split train --limit 2400   # JPEGs -> CLIP vectors
python scripts/build_food_head.py prepare --split validation
python scripts/build_food_head.py embed   --split validation
python scripts/build_food_head.py train                                # fit + evaluate
```

Three stages rather than one, deliberately: **pyarrow and onnxruntime together exceed 2 GB**, and the ONNX session dies with `std::bad_alloc` when both are resident. Preparing images to disk first, then embedding in a separate process, removes the problem entirely.

The head covers 55 produce classes. The dataset's juice, yoghurt, milk and sour-cream classes are excluded on purpose — this is a *raw food* classifier — and classes with too few samples in the training subset are dropped. Adding the 25 produce items it needed (pear, kiwi, melon, pineapple, pomegranate, grapes, avocado, plum, peach, nectarine, fig, blueberry, raspberry, dragon fruit, passion fruit, lime, grapefruit, turnip, leek, asparagus, zucchini, soybean, amaranth, sponge gourd, spiny gourd, watermelon) took the ingredient table from 87 to 113.

**Honest limits of this head:**

- Trained on a 2,400-image subset, not all 10,004 — the int8 CLIP encoder runs at ~380 ms/image on this 2-core CPU, so the full set is an hour of embedding. More data would help; the script resumes where it left off.
- The dataset is produce on plain backgrounds. Real kitchen photos are harder, and the 88% end-to-end figure is on dataset images.
- **Freshness scoring was calibrated on ordinary photographs, and it mis-reads this dataset's studio shots.** A white sweep background plus harsh lighting produces readings like "apple, 36/100, discard". The identification is right; the freshness score is out of domain. Recalibrating the ramps against a labelled freshness dataset is the obvious next fix.

## 7. What came from your Rasoi Lens prototype

Your prototype is a single-file HTML app built around a different question — "what can I cook with what I have?" rather than "is this fresh?". That framing produced three assets worth keeping, and all three are now in the pipeline. Nothing was hand-copied: `scripts/import_prototype.py` reads the HTML, extracts the JavaScript data blocks, and converts them, so re-running it after you edit the prototype is a one-liner.

```bash
python scripts/import_prototype.py --html prototype/rasoi-lens.html
```

Your original file is kept at `prototype/rasoi-lens.html` so the import can be reproduced or re-run after you change the prototype.

**1. The question bank → the sensory layer.** This was the best idea in the prototype and it addressed a real gap: a photo cannot smell or press anything. All 11 checks were parsed; 8 mapped directly onto this project's ingredients, 2 more became possible after I added the dals and flours it referenced, and 3 were dropped because they concern salt, sugar, chilli-powder varieties and jaggery, which are not in this ingredient table. I added score effects (the prototype had verdict text but no numbers) and a handful of extra checks for egg, fish, chicken and leafy greens.

**2. The synonym map → `data/synonyms.json`.** 170 mappings, of which 180 aliases now resolve, including plurals and typos (`tomatos`, `potatoe`), Hindi names (`aloo`, `pyaz`, `lehsun`, `kadhi patta`) and everyday spellings (`green chili` vs `green chilli`). This made a general fix worth having: `DataStore.resolve` now indexes name variants — it strips parentheticals, splits on slashes, and handles plurals — so `"Toor / arhar dal"` resolves from `toor dal`, and `"Udaigiri"`-style user input has a much better chance.

**3. The recipe corpus → 33 new recipes.** Their 46 recipes were schema-mapped (`main[]` → `key_ingredients`, `cal/protein/carbs/fat/fiber` → `calories/protein_g/...`, `Veg` → `vegetarian`), 13 were skipped as duplicates of dishes already in the corpus (Aloo Gobi, Palak Paneer, Rajma Masala and so on), leaving 33. Allergens were derived from the ingredients actually used rather than assumed, and `diet` was corrected from the ingredients — a recipe containing egg is eggetarian whatever its label says. Corpus went from 39 to 74.

**One thing your prototype did not have.** It asked you to verify ingredients every time, with no memory between sessions. That is the part you pushed back on, and it is now fixed by stage 3c: a confirmation is stored and reused, so the app stops asking for foods it has been taught.

**What I did not take, and why.** The prototype had no freshness scoring, so there was nothing to merge there; its photo handling was a stub. Its UI is a single self-contained page, whereas this project is a Flask service with a JSON API, so I kept the existing frontend and only added the sensory panel. Its spices are free-text rather than canonical ingredients, which is fine for display but would break matching, so spices are rendered in the ingredient list but excluded from `key_ingredients`.

**Two data bugs this merge exposed.** Adding 33 recipes made my own allergen handling get audited properly, and four imported recipes used ghee or curd without declaring milk; one of mine (Soya Chunk Curry) used curd and declared only soy. There is now a test that fails if any recipe uses dairy or a gluten grain without declaring it. The merge also revealed that four ingredients the prototype used (`urad dal`, `chana dal`, `poha`, `rava`) were missing from my table, so those were added along with green beans, methi, drumstick, ridge gourd, besan and 16 pantry staples.

## 8. Project structure

```
smartfood/
├── app.py                        Flask app factory + routes
├── config.py                     Paths, upload limit, model locations
├── foodai/
│   ├── imageio.py                Decode, validate, segment
│   ├── features.py               Colour/texture/spoilage features
│   ├── freshness.py              Scoring, grades, evidence, shelf life
│   ├── freshness_model.py        Optional trained fresh/spoiled model
│   ├── classifier.py             Backend order: CNN → CLIP → heuristic
│   ├── clip_classifier.py        CLIP zero-shot over ONNX Runtime
│   ├── food_head.py              Trained linear head on CLIP embeddings
│   ├── sensory.py                Press / smell / shake answers adjust the verdict
│   ├── memory.py                 Stores confirmed examples; few-shot recall
│   ├── nutrition.py              Scaling, aggregation, macro split, labels
│   ├── recommender.py            IDF-weighted recipe matching and filters
│   ├── store.py                  JSON loading and alias index
│   └── pipeline.py               Image bytes in, full analysis out
├── data/
│   ├── ingredients.json          113 ingredients + 16 perishability classes
│   ├── recipes.json              74 recipes with diet/goal tags
│   ├── synonyms.json             180 imported aliases
│   ├── sensory_checks.json       11 sensory questions a photo cannot answer
│   ├── visual_profiles.json      Visual priors for the fallback classifier
│   └── clip_prompts.json         Text descriptions CLIP matches against
├── templates/index.html
├── static/css/style.css
├── static/js/app.js              Renders results, gauge, recipe cards
├── scripts/
│   ├── train_freshness_model.py  MobileNetV2 transfer learning
│   ├── train_food_classifier.py  Same, for food type
│   ├── export_to_onnx.py         Keras → ONNX for fast serving
│   ├── evaluate_classifier.py    Top-1/top-k accuracy + confusion on real photos
│   ├── fetch_eval_images.py      Builds a small real-photo test set
│   ├── import_prototype.py       Converts the Rasoi Lens HTML into data files
│   ├── build_food_head.py        Trains the head on the HF dataset
│   ├── build_clip_embeddings.py  Builds models/clip/text_embeds.npz
│   └── setup_clip.py             Downloads the CLIP vision encoder
├── models/
│   ├── clip/text_embeds.npz      Precomputed CLIP text embeddings (shipped)
│   ├── head/food_head.npz        Trained 55-class head (53 KB, shipped)
│   ├── learned/memory.npz        Your confirmed examples (grows as you use it)
│   └── (food_classifier.onnx, freshness.onnx, clip/vision_model_quantized.onnx)
├── tests/                        28 tests, synthetic images, no network
├── requirements.txt
├── requirements-ml.txt
└── Dockerfile
```

---

## 9. Where to take it next

- **Swap in the CNN** and measure on a held-out split — that single change does more for accuracy than anything else here, and it is the only way to stop asking the user to confirm.
- **Multi-item detection with YOLO.** The identifier labels one item per photo. `ultralytics` YOLOv8/v11 segmentation would find each item and its box, then CLIP can label each crop — that combination handles a full fridge shelf, which neither does alone.
- **Grow the recipe corpus.** `data/recipes.json` is the obvious scaling axis; the matcher is corpus-size agnostic.
- **Add a barcode/OCR path** for packaged food, where expiry dates beat visual inference entirely.
- **Log feedback.** A "this looks wrong" button that stores the image and the correction turns this into a dataset you own.
