/* SmartFood AI - frontend. Vanilla JS, no build step.
   All user-visible strings from the API are escaped before insertion. */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ESCAPES[c]);
  const pct = (v) => `${Math.round(Number(v) * 100)}%`;
  const num = (v, digits = 1) => Number(v ?? 0).toFixed(digits);

  const form = $("#analyze-form");
  const fileInput = $("#file-input");
  const dropzone = $("#dropzone");
  const preview = $("#preview");
  const dropzoneEmpty = $("#dropzone-empty");
  const statusBox = $("#status");
  const results = $("#results");
  const submitBtn = $("#submit-btn");
  const ingredientField = $("#ingredient-field");
  const MAX_BYTES = 12 * 1024 * 1024;

  let chosenFile = null;
  let ingredientOptions = [];   // [{key, name}] for the "choose another" picker
  let lastPayload = null;
  let selectedAnswers = {};     // {check_id: option_index} from the sensory questions

  /* ---------------- upload handling ---------------- */
  function showStatus(kind, message) {
    statusBox.hidden = false;
    statusBox.className = `status ${kind}`;
    statusBox.textContent = message;
  }
  function hideStatus() { statusBox.hidden = true; }

  function setFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showStatus("error", "That is not an image file. Use a JPG, PNG or WEBP photo.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showStatus("error", "That image is larger than 12 MB. Resize it and try again.");
      return;
    }
    chosenFile = file;
    selectedAnswers = {};
    hideStatus();
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    dropzoneEmpty.hidden = true;
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

  ["dragenter", "dragover"].forEach((type) =>
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((type) =>
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (event) => setFile(event.dataTransfer.files[0]));

  /* ---------------- ingredient picker ---------------- */
  async function loadIngredients() {
    try {
      const response = await fetch("/api/ingredients");
      const data = await response.json();
      ingredientOptions = (data.ingredients || []).map((row) => ({ key: row.key, name: row.name }));
    } catch (error) {
      ingredientOptions = [];
    }
  }

  /* ---------------- analyse ---------------- */
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitAnalysis({});
  });

  async function submitAnalysis(overrides) {
    if (!chosenFile) {
      showStatus("error", "Choose a food photo first.");
      return;
    }
    const body = new FormData(form);
    body.set("image", chosenFile);
    body.set("ingredient", overrides.ingredient ?? "");
    body.set("answers", JSON.stringify(selectedAnswers));
    if (overrides.ingredient) ingredientField.value = overrides.ingredient;

    submitBtn.disabled = true;
    showStatus("loading", overrides.ingredient
      ? "Re-scoring freshness and recipes with the confirmed item..."
      : "Analysing the photo: identifying the food, scoring freshness, matching recipes...");

    try {
      const response = await fetch("/api/analyze", { method: "POST", body });
      const data = await response.json().catch(() => null);
      if (!data) throw new Error("The server sent a response that could not be read.");
      if (!response.ok || !data.ok) throw new Error(data.error || `Request failed (${response.status}).`);
      lastPayload = data;
      render(data);
      hideStatus();
      results.hidden = false;
      if (!overrides.ingredient) results.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      showStatus("error", error.message || "Something went wrong.");
    } finally {
      submitBtn.disabled = false;
    }
  }

  /* ---------------- rendering ---------------- */
  function render(data) {
    $("#summary-bar").textContent = data.summary;
    renderDetected(data.detected, data.identification, data.learning);
    renderFreshness(data.freshness);
    renderSensory(data.freshness, data.identification);
    renderNutrition(data.nutrition, data.detected);
    renderPantry(data.pantry, data.recipes);
    renderRecipes(data.recipes);
    $("#disclaimer").textContent = data.disclaimer;
  }

  function renderDetected(detected, identification, learning) {
    const alternatives = (detected.alternatives || [])
      .map((alt) => `<li><span>${esc(alt.name)}</span><span>${pct(alt.confidence)}</span></li>`)
      .join("");

    const tags = [
      `<span class="tag">${esc(detected.perish_class_label)}</span>`,
      detected.is_produce ? `<span class="tag tag-good">produce</span>`
                          : `<span class="tag tag-warn">animal / processed</span>`,
      detected.shelf_life_days ? `<span class="tag">typical shelf life ${esc(detected.shelf_life_days)} d</span>` : "",
    ].filter(Boolean).join("");

    const memoryTag = detected.memory_examples > 0
      ? `<span class="tag tag-good" title="Examples you confirmed earlier">learned &times;${esc(detected.memory_examples)}</span>`
      : "";
    const learningNote = learning && learning.stored
      ? `<div class="learned-note">Learned it. ${esc(detected.name)} now has
           ${esc(learning.examples_for_label)} example(s) stored, so this food will not ask you
           to confirm again.</div>`
      : "";

    const needsConfirm = Boolean(identification && identification.needs_confirmation);
    let confirmBlock = "";
    if (identification && identification.source === "confirmed") {
      confirmBlock = `<div class="confirmed-note">Using the item you confirmed. Freshness, nutrition
        and recipes below are all based on it.</div>${learningNote}`;
    } else if (needsConfirm) {
      confirmBlock = `
        <div class="confirm-box" id="confirm-box">
          <p><strong>Is this right?</strong> I have not seen this food before. Confirming it once
             teaches the app, and it will not ask again for this item.</p>
          ${candidatePickerHtml(detected)}
        </div>`;
    }

    $("#detected-panel").innerHTML = `
      <h3>${identification && identification.source === "confirmed" ? "Confirmed food" : "Identified food (a guess)"}</h3>
      <p class="big-name">${esc(detected.name)}</p>
      <div class="meta-row">${tags}${memoryTag}</div>
      <div class="confidence-bar"><span style="width:${Math.max(2, detected.confidence * 100)}%"></span></div>
      <p class="muted">Confidence ${pct(detected.confidence)} &middot; method: ${esc(detected.method)}${
        detected.items_detected > 1 ? ` &middot; ${esc(detected.items_detected)} items in frame` : ""}</p>
      ${detected.confidence_note ? `<p class="muted">${esc(detected.confidence_note)}</p>` : ""}
      ${confirmBlock}
      ${needsConfirm ? "" : `<p class="muted" style="margin-bottom:0">
        <button type="button" class="link-btn" id="toggle-change">Not right? Change it</button></p>
        <div class="confirm-box" id="confirm-box" hidden></div>`}
      ${alternatives ? `<p class="muted" style="margin-bottom:0">Other candidates</p><ul class="alt-list">${alternatives}</ul>` : ""}
      ${detected.notes ? `<p class="muted" style="margin-top:12px">${esc(detected.notes)}</p>` : ""}
    `;

    const toggle = $("#toggle-change");
    if (toggle) {
      toggle.addEventListener("click", () => {
        const box = $("#confirm-box");
        box.innerHTML = candidatePickerHtml(detected);
        box.hidden = false;
        bindPicker();
        toggle.parentElement.hidden = true;
      });
    }
    bindPicker();
  }

  function candidatePickerHtml(detected) {
    const candidates = [detected, ...(detected.alternatives || [])].slice(0, 4);
    const buttons = candidates.map((cand, index) => `
      <button type="button" class="candidate-btn ${index === 0 ? "is-current" : ""}"
              data-ingredient="${esc(cand.key)}">${esc(cand.name)}</button>`).join("");
    return `
      <div class="candidate-row">${buttons}</div>
      <div class="confirm-pick">
        <select id="ingredient-select" aria-label="Choose the correct ingredient">
          <option value="">Choose another item...</option>
          ${ingredientOptions.map((item) =>
            `<option value="${esc(item.key)}"${item.key === detected.key ? " selected" : ""}>${esc(item.name)}</option>`
          ).join("")}
        </select>
        <button type="button" class="btn-small" id="confirm-btn">Use this item</button>
      </div>`;
  }

  function bindPicker() {
    document.querySelectorAll(".candidate-btn").forEach((button) => {
      button.addEventListener("click", () => submitAnalysis({ ingredient: button.dataset.ingredient }));
    });
    const confirmBtn = $("#confirm-btn");
    if (confirmBtn) {
      confirmBtn.addEventListener("click", () => {
        const select = $("#ingredient-select");
        if (!select.value) {
          showStatus("error", "Pick an item from the list first.");
          return;
        }
        submitAnalysis({ ingredient: select.value });
      });
    }
  }

  function renderSensory(fresh, identification) {
    const panel = $("#sensory-panel");
    const sensory = fresh.sensory || {};
    const checks = sensory.available || [];
    if (!checks.length) {
      panel.hidden = true;
      panel.innerHTML = "";
      return;
    }
    panel.hidden = false;

    const applied = (sensory.answered || []).length
      ? `<div class="sensory-applied"><strong>${num(sensory.score_before, 0)} &rarr; ${num(sensory.score_after, 0)}</strong>
           (${sensory.delta > 0 ? "+" : ""}${num(sensory.delta, 0)} points from your answers)</div>`
      : "";

    const blocks = checks.map((check) => {
      const options = (check.options || []).map((option, index) => `
        <label class="sensory-option">
          <input type="radio" name="chk-${esc(check.id)}" value="${index}"
                 data-check="${esc(check.id)}" ${selectedAnswers[check.id] === index ? "checked" : ""}>
          <span>${esc(option.label)}${option.verdict ? `<em>${esc(option.verdict)}</em>` : ""}</span>
        </label>`).join("");
      return `
        <fieldset class="sensory-check">
          <legend>${esc(check.label)}<span class="sensory-sense">${esc(check.sense)}</span></legend>
          <p class="sensory-q">${esc(check.question)}</p>
          ${options}
        </fieldset>`;
    }).join("");

    const hasIdentity = checks.some((check) => check.kind === "identity");
    panel.innerHTML = `
      <h3>Quick check - a photo cannot tell us everything</h3>
      <p class="muted" style="margin-top:-6px">${esc(sensory.note || "")}</p>
      ${applied}
      ${blocks}
      <div class="actions">
        <button type="button" class="btn-small" id="apply-sensory">Apply these answers</button>
        <span class="actions-note">Answers re-score freshness${hasIdentity ? " and can correct which item it is" : ""}.</span>
      </div>
    `;

    document.querySelectorAll("input[data-check]").forEach((radio) => {
      radio.addEventListener("change", () => {
        selectedAnswers[radio.dataset.check] = Number(radio.value);
      });
    });
    const applyBtn = $("#apply-sensory");
    if (applyBtn) applyBtn.addEventListener("click", () => submitAnalysis({}));
  }

  function gaugeSvg(score, colour) {
    const radius = 50;
    const circumference = 2 * Math.PI * radius;
    const dash = (circumference * Math.max(0, Math.min(100, score))) / 100;
    return `<svg viewBox="0 0 120 120" width="118" height="118" aria-hidden="true">
      <circle cx="60" cy="60" r="${radius}" fill="none" stroke="#eee9e0" stroke-width="11"/>
      <circle cx="60" cy="60" r="${radius}" fill="none" stroke="${colour}" stroke-width="11"
              stroke-linecap="round" stroke-dasharray="${dash} ${circumference - dash}"/>
    </svg>`;
  }

  function renderFreshness(fresh) {
    const signals = (fresh.signals || []).map((signal) => `
      <li class="sev-${esc(signal.severity)}">
        <div class="signal-head">
          <span>${esc(signal.name)}</span>
          <span class="signal-val">${esc(signal.value)} ${esc(signal.unit)}</span>
        </div>
        <div class="signal-msg">${esc(signal.message)}</div>
      </li>`).join("");

    const confNotes = (fresh.confidence_notes || []).map((note) => `<li>${esc(note)}</li>`).join("");
    const limits = (fresh.limitations || []).map((note) => `<li>${esc(note)}</li>`).join("");
    const features = Object.entries(fresh.features || {})
      .map(([key, value]) => `<li><strong>${esc(key)}</strong>: ${esc(value)}</li>`)
      .join("");

    $("#freshness-panel").innerHTML = `
      <h3>Freshness</h3>
      <div class="gauge-row">
        <div class="gauge">
          ${gaugeSvg(fresh.score, fresh.grade.colour)}
          <div class="gauge-center">
            <span class="gauge-score">${num(fresh.score, 0)}</span>
            <span class="gauge-of">out of 100</span>
          </div>
        </div>
        <div class="gauge-side">
          <div class="grade-line">
            <span class="grade-letter" style="color:${fresh.grade.colour}">${esc(fresh.grade.letter)}</span>
            <span class="verdict">${esc(fresh.grade.label)}</span>
          </div>
          <div class="verdict"><strong>${esc(fresh.verdict)}</strong></div>
          <div class="verdict-detail">${esc(fresh.verdict_detail)}</div>
          <div class="verdict-detail">
            Estimated usable life left: <strong>${esc(fresh.remaining_shelf_life_days)} day(s)</strong>
            &middot; confidence ${pct(fresh.confidence)}
          </div>
        </div>
      </div>

      <p class="muted" style="margin:16px 0 0">Why this score</p>
      <ul class="signals">${signals}</ul>

      <details class="more">
        <summary>How the score was produced</summary>
        <ul>
          <li>Score source: ${esc(fresh.score_source)}</li>
          <li>Perishability class: ${esc(fresh.perish_class_label)}</li>
          <li>Colour reference: ${esc(fresh.drift_basis)}</li>
          <li>Defect levels: ${esc(Object.entries(fresh.defects).map(([k, v]) => `${k} ${v}`).join(", "))}</li>
          <li>Weights applied: ${esc(Object.entries(fresh.weights_used).map(([k, v]) => `${k} ${v}`).join(", "))}</li>
          ${confNotes ? `<li>Confidence reduced because: ${esc((fresh.confidence_notes || []).join("; "))}</li>` : ""}
        </ul>
      </details>

      <details class="more">
        <summary>Raw measurements</summary>
        <ul>${features}</ul>
      </details>

      <details class="more">
        <summary>What this cannot tell you</summary>
        <ul>${limits}</ul>
      </details>
    `;
  }

  function renderNutrition(block, detected) {
    const per = block.per_100g || {};
    const cells = [
      ["kcal", per.calories],
      ["protein g", per.protein_g],
      ["carbs g", per.carbs_g],
      ["fat g", per.fat_g],
      ["fibre g", per.fibre_g],
    ].map(([label, value]) => `
      <div class="nut-cell">
        <div class="nut-val">${value === undefined ? "-" : num(value, 1)}</div>
        <div class="nut-lab">${esc(label)}</div>
      </div>`).join("");

    const readout = block.readout || {};
    const split = readout.split || {};
    const labels = (readout.labels || [])
      .map((item) => `<span class="tag ${item.tone === "good" ? "tag-good" : item.tone === "warn" ? "tag-warn" : ""}">${esc(item.label)}</span>`)
      .join("");

    const bar = (value, colour) => value
      ? `<div style="width:${value}%;background:${colour}"></div>` : "";

    $("#nutrition-panel").innerHTML = `
      <h3>Nutrition</h3>
      <p class="muted" style="margin-top:-6px">Per 100 g of raw ${esc(detected.name.toLowerCase())}, reference values</p>
      <div class="nut-grid">${cells}</div>
      <p class="muted" style="margin:0 0 12px">${esc(block.line || "")}</p>
      ${labels ? `<div class="meta-row">${labels}</div>` : ""}
      ${split.protein_pct !== undefined ? `
        <div class="split">
          ${bar(split.protein_pct, "#1f6f4a")}
          ${bar(split.carbs_pct, "#d99a00")}
          ${bar(split.fat_pct, "#c2743c")}
        </div>
        <div class="split-legend">
          <span><span class="dot" style="background:#1f6f4a"></span>protein ${esc(split.protein_pct)}%</span>
          <span><span class="dot" style="background:#d99a00"></span>carbs ${esc(split.carbs_pct)}%</span>
          <span><span class="dot" style="background:#c2743c"></span>fat ${esc(split.fat_pct)}%</span>
        </div>` : ""}
      <p class="muted" style="margin-top:12px">Share of energy from each macronutrient. Figures are approximate
        reference composition data, not a laboratory measurement of this particular item.</p>
    `;
  }

  function renderPantry(pantry, recipes) {
    const added = (pantry.added || [])
      .map((item) => `<span class="tag tag-good">${esc(item.name)}</span>`).join("");
    const unresolved = (pantry.unresolved || [])
      .map((item) => `<span class="tag tag-warn">${esc(item)} (not recognised)</span>`).join("");

    $("#pantry-panel").innerHTML = `
      <h3>What the matcher knows you have</h3>
      <div class="meta-row">
        <span class="tag">${esc(pantry.detected)}</span>
        ${added}
      </div>
      ${unresolved ? `<p class="muted" style="margin-bottom:0">Not in the ingredient table, so ignored: </p><div class="meta-row">${unresolved}</div>` : ""}
      <p class="muted">${esc(recipes.count)} recipe(s) matched. Ranking prefers dishes where you already
        have every key ingredient, then the ones closest to the selected goal, then the quickest.</p>
      ${recipes.goal_filter_relaxed ? `<p class="muted">No recipe matched the "${esc(recipes.goal_label)}" tag set, so results were relaxed to your other filters.</p>` : ""}
    `;
  }

  function renderRecipes(recipes) {
    $("#recipes-note").textContent = recipes.count
      ? `${recipes.returned} of ${recipes.count} shown, ranked by what you can cook now`
      : "No recipes matched those filters";

    if (!recipes.count) {
      $("#recipes-list").innerHTML = `
        <article class="recipe">
          <h4>Nothing matched</h4>
          <p class="why">Loosen the diet or goal filter, raise the time limit, or add a couple of
            ingredients in the "Also in my kitchen" field.</p>
        </article>`;
      return;
    }

    $("#recipes-list").innerHTML = recipes.recipes.map((recipe) => {
      const badgeClass = { ready: "q-ready", almost: "q-almost", partial: "q-partial" }[recipe.match.quality] || "q-partial";
      const matched = recipe.match.matched_ingredients
        .map((item) => `<span class="chip">${esc(item)}</span>`).join("");
      const missing = recipe.match.missing_ingredients
        .map((item) => `<span class="chip chip-miss">+ ${esc(item)}</span>`).join("");
      const nut = recipe.nutrition_per_serving || {};
      const tags = (recipe.tags || []).map((tag) => `<span class="tag">${esc(tag)}</span>`).join("");
      const allergens = (recipe.allergens || []).length
        ? `<div class="why">Allergens: ${esc(recipe.allergens.join(", "))}</div>` : "";
      const ingredients = (recipe.ingredients || [])
        .map((item) => `<li>${esc(item.qty)} ${esc(item.item.replace(/_/g, " "))}</li>`).join("");
      const steps = (recipe.steps || []).map((step) => `<li>${esc(step)}</li>`).join("");

      return `
        <article class="recipe">
          <div class="recipe-head">
            <div>
              <h4>${esc(recipe.name)}</h4>
              <div class="cuisine">${esc(recipe.cuisine)} &middot; ${esc(recipe.diet)} &middot; ${esc(recipe.servings)} serving(s)</div>
            </div>
            <span class="quality-badge ${badgeClass}">${esc(recipe.match.quality_label)}</span>
          </div>

          <div class="recipe-meta">
            <span class="tag">${esc(recipe.difficulty)}</span>
            <span class="tag">${esc(recipe.time_minutes)} min</span>
            ${tags}
          </div>

          <div class="recipe-nut">
            ${num(nut.calories, 0)} kcal &middot; ${num(nut.protein_g, 1)} g protein &middot;
            ${num(nut.carbs_g, 1)} g carbs &middot; ${num(nut.fat_g, 1)} g fat &middot;
            ${num(nut.fibre_g, 1)} g fibre <span style="color:#8b958f">(per serving)</span>
          </div>

          <div class="why">${esc(recipe.why)}</div>
          <div class="chips">${matched}${missing}</div>
          ${allergens}

          <details>
            <summary>Ingredients and method</summary>
            <ul>${ingredients}</ul>
            <ol>${steps}</ol>
          </details>

          ${recipe.notes ? `<div class="note">${esc(recipe.notes)}</div>` : ""}
        </article>`;
    }).join("");
  }

  loadIngredients();
})();
