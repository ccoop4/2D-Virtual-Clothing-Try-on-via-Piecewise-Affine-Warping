"use strict";

const byId = (id) => document.getElementById(id);
const variantMenu = byId("variant");
const viewMenu = byId("view");
const labels = {
  result: "Affine composite", silhouette_preview: "Silhouette preview",
  warped: "Warped garment", warped_mask: "Warped mask", composite_mask: "Composite mask",
  occlusion_mask: "Occlusion mask", pose: "Body landmarks", target_mesh: "Target mesh",
  source_mesh: "Garment landmarks", source_mask: "Source garment mask",
  mediapipe: "MediaPipe", openpose: "OpenPose", adaptive: "Adaptive", fixed: "Fixed",
  piecewise: "Piecewise affine", global: "Global affine", parsing: "Parsing",
  geometric: "Geometric", none: "No occlusion", feather: "Feathered",
  alpha: "Alpha", hard: "Hard overlay", original: "Original base", agnostic: "Agnostic base",
};
const metricLabels = {
  garment_iou: ["Garment IoU", (n) => n.toFixed(3)],
  garment_ssim: ["Garment SSIM", (n) => n.toFixed(3)],
  old_garment_uncovered_fraction: ["Original garment uncovered", (n) => `${Math.round(n * 100)}%`],
  render_seconds: ["Render time", (n) => `${Math.round(n * 1000)} ms`],
  source_mask_coverage: ["Source mesh coverage", (n) => `${Math.round(n * 100)}%`],
  rejected_triangles: ["Rejected triangles", String],
};
let pairs = [];
let activePair = null;
const featured = new Map([
  ["test_05006_00__05006_00", "Long-sleeve reconstruction"],
  ["test_12562_00__12562_00", "Short-sleeve reconstruction"],
  ["test_12562_00__14651_00", "Short-to-short transfer"],
  ["test_00094_00__00094_00", "Gray long-sleeve reconstruction"],
  ["test_01936_00__01936_00", "Crossed-arm reconstruction"],
  ["test_07342_00__07342_00", "White graphic tee reconstruction"],
  ["test_09691_00__09691_00", "Gray graphic tee reconstruction"],
  ["test_14651_00__14651_00", "Pink tee reconstruction"],
  ["test_12562_00__07342_00", "White graphic tee transfer"],
  ["test_09691_00__14651_00", "Pink tee transfer"],
  ["test_14651_00__09691_00", "Gray graphic tee transfer"],
  ["test_12562_00__08239_00", "Orange tee transfer"],
  ["test_12562_00__03073_00", "Navy top transfer"],
  ["test_07342_00__08239_00", "Orange tee transfer"],
  ["test_07342_00__09691_00", "Gray graphic tee transfer"],
  ["test_09691_00__03073_00", "Navy top transfer"],
  ["test_09691_00__07342_00", "White graphic tee transfer"],
  ["test_14651_00__08239_00", "Orange tee transfer"],
  ["test_14651_00__03073_00", "Navy top transfer"],
]);

function node(tag, value, cssClass) {
  const element = document.createElement(tag);
  if (value) element.textContent = value;
  if (cssClass) element.className = cssClass;
  return element;
}

function figure(caption, url) {
  const panel = node("figure");
  const photo = node("div", "", "photo");
  const label = node("figcaption", caption);
  if (url) {
    const image = node("img");
    image.alt = caption;
    image.src = url;
    image.addEventListener("error", () => photo.replaceChildren(node("span", "Image unavailable")));
    const open = node("a", "Open image");
    open.href = url;
    open.target = "_blank";
    open.rel = "noopener";
    open.setAttribute("aria-label", `Open ${caption.toLowerCase()} at full size`);
    photo.append(image);
    label.append(open);
  } else {
    photo.append(node("span", "Image unavailable"));
  }
  panel.append(photo, label);
  return panel;
}

function display() {
  const variant = activePair.variants.find((item) => item.id === variantMenu.value);
  const previousView = viewMenu.value;
  const diagnostics = Object.fromEntries(
    ["source_mesh", "source_mask"].filter((key) => activePair.inputs[key])
      .map((key) => [key, activePair.inputs[key]])
  );
  const views = { ...variant.images, ...diagnostics };
  viewMenu.replaceChildren(...Object.keys(views).map((key) => new Option(labels[key], key)));
  if (previousView in views) viewMenu.value = previousView;

  const view = viewMenu.value;
  byId("images").replaceChildren(
    figure("Original person", activePair.inputs.person),
    figure("Catalog garment", activePair.inputs.garment),
    figure(labels[view], views[view])
  );
  const note = byId("preview-note");
  note.hidden = view !== "silhouette_preview";
  if (!note.hidden) {
    note.textContent = ["05006_00", "00094_00", "01936_00"].includes(activePair.garment) &&
      activePair.person === activePair.garment
      ? "The reconstruction uses the worn shirt’s outline and fold shading to refine the affine warp. Metrics describe the affine composite."
      : "The preview fits the catalog texture to the worn shirt’s outline. Metrics describe the affine composite.";
  }
  byId("settings").replaceChildren(...variant.settings.map((setting) => node("span", labels[setting])));
  const metrics = Object.entries(metricLabels).flatMap(([key, [label, format]]) => {
    const value = variant.metrics[key];
    if (!value || !Number.isFinite(Number(value))) return [];
    const entry = node("div");
    entry.append(node("dt", label), node("dd", format(Number(value))));
    return [entry];
  });
  byId("metrics").replaceChildren(...metrics);
}

function selectPair(pair, preferredVariant, preferredView) {
  activePair = pair;
  for (const button of byId("pairs").querySelectorAll(".pair")) {
    button.setAttribute("aria-current", String(button.dataset.id === pair.id));
  }
  byId("pair-id").textContent = `${labelsForSplit(pair.split)} · Person ${pair.person} / Garment ${pair.garment}`;
  byId("title").textContent = featured.get(pair.id)
    ?? (pair.person === pair.garment ? "Paired reconstruction" : "Garment transfer");
  variantMenu.replaceChildren(...pair.variants.map((variant) =>
    new Option(variant.settings.map((item) => labels[item]).join(" · "), variant.id)
  ));
  const preferred = pair.variants.find((variant) => variant.id === preferredVariant)
    ?? pair.variants.find((variant) => variant.id === "mediapipe_adaptive_piecewise_parsing_feather_original")
    ?? pair.variants.find((variant) => variant.id === "openpose_adaptive_piecewise_parsing_feather_original");
  if (preferred) variantMenu.value = preferred.id;
  const selected = pair.variants.find((variant) => variant.id === variantMenu.value);
  const defaultView = selected.images.silhouette_preview ? "silhouette_preview" : "result";
  viewMenu.replaceChildren(new Option("", preferredView || defaultView));
  display();
}

function labelsForSplit(split) {
  return split === "train" ? "Train" : "Test";
}

function renderPairs() {
  const showcase = [...featured.keys()]
    .map((id) => pairs.find((pair) => pair.id === id))
    .filter(Boolean);
  const canFilter = showcase.length > 0 && showcase.length < pairs.length;
  byId("all-pairs-toggle").hidden = !canFilter;
  const visible = canFilter && !byId("show-all").checked ? showcase : pairs;
  function pairButton(pair) {
    const button = node("button", "", "pair");
    button.type = "button";
    button.dataset.id = pair.id;
    const description = featured.get(pair.id)
      ?? (pair.person === pair.garment ? "Paired reconstruction" : "Garment transfer");
    button.append(node("strong", description), node("small", `${pair.person} / ${pair.garment}`));
    button.addEventListener("click", () => selectPair(pair));
    return button;
  }

  const transfers = visible.filter((pair) => pair.person !== pair.garment);
  const reconstructions = visible.filter((pair) => pair.person === pair.garment);
  byId("pairs").replaceChildren(...[
    ["Garment transfers", transfers], ["Same-shirt reconstructions", reconstructions],
  ].filter(([, group]) => group.length).map(([title, group]) => {
    const section = node("section", "", "pair-group");
    section.append(node("h3", title), ...group.map(pairButton));
    return section;
  }));
  const current = visible.find((pair) => pair.id === activePair?.id);
  const transfer = transfers.find((pair) => pair.id === "test_12562_00__08239_00") ?? transfers[0];
  if (current) {
    selectPair(current, variantMenu.value, viewMenu.value);
  } else if (visible.length) {
    selectPair(transfer ?? visible[0]);
  }
}

async function load() {
  const status = byId("status");
  byId("refresh").disabled = true;
  try {
    const response = await fetch("/api/results");
    if (!response.ok) throw new Error("The results could not be read.");
    pairs = await response.json();
    byId("content").hidden = !pairs.length;
    status.hidden = Boolean(pairs.length);
    renderPairs();
    if (!pairs.length) {
      status.textContent = "No saved results. Run python3 main.py --compare, then select Refresh.";
    }
  } catch (error) {
    status.textContent = error.message;
    status.hidden = false;
  } finally {
    byId("refresh").disabled = false;
  }
}

variantMenu.addEventListener("change", display);
viewMenu.addEventListener("change", display);
byId("refresh").addEventListener("click", load);
byId("show-all").addEventListener("change", renderPairs);
load();
