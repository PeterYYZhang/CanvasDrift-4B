"use strict";

const cases = {
  fisherman: {
    label: "Fisherman",
    prompt: "Close-up portrait of an elderly fisherman with a weathered face and a white beard, wearing a knitted wool cap, a harbor with boats in the background, soft natural light, 85mm photograph.",
    details: ["Eye", "Beard edge"],
  },
  macaws: {
    label: "Macaws",
    prompt: "A pair of scarlet macaws perched on a branch in the Amazon rainforest, vibrant feathers, dense jungle.",
    details: ["Eye", "Wing feathers"],
  },
};
const methods = [
  ["ours", "CanvasDrift"],
  ["pixel", "1K + bicubic"],
  ["hiflow", "HiFlow"],
  ["imax", "I-Max"],
];
const caseButtons = Array.from(document.querySelectorAll("[data-case]"));
const comparison = document.querySelector("#comparison-results");

function imageLink(path, label, caption = "") {
  const link = document.createElement("a");
  link.href = path;
  const image = document.createElement("img");
  image.src = path;
  image.alt = label;
  image.loading = "lazy";
  link.append(image);
  if (caption) {
    const tag = document.createElement("span");
    tag.classList.add("crop-label");
    tag.textContent = caption;
    link.append(tag);
  }
  return link;
}

function showCase(id) {
  const selected = cases[id];
  for (const button of caseButtons) {
    button.setAttribute("aria-pressed", String(id === button.dataset.case));
  }
  document.querySelector("#case-prompt").textContent = selected.prompt;
  const panels = methods.map(([key, title]) => {
    const card = document.createElement("article");
    card.classList.add("comparison-card");
    if (key === "ours") card.classList.add("ours");
    const heading = document.createElement("h3");
    heading.textContent = title;
    const prefix = `assets/${id}-${key}`;
    const scene = imageLink(`${prefix}-scene.webp`, `${selected.label} generated with ${title}`);
    const crops = document.createElement("div");
    crops.classList.add("crops");
    selected.details.forEach((region, index) => {
      crops.append(imageLink(`${prefix}-detail-${index + 1}.webp`, `${title} — ${region} crop`, region));
    });
    card.append(heading, scene, crops);
    return card;
  });
  comparison.replaceChildren(...panels);
}

caseButtons.forEach((button) => button.addEventListener("click", () => showCase(button.dataset.case)));
showCase("fisherman");

const viewer = document.querySelector("#viewer");
const viewerImage = document.querySelector("#viewer-image");
for (const link of document.querySelectorAll(".inspect")) {
  link.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || typeof viewer.showModal !== "function") return;
    const sample = examples[link.dataset.example];
    if (!sample) return;
    event.preventDefault();
    document.querySelector("#viewer-title").textContent = sample.title;
    document.querySelector("#viewer-meta").textContent = `${sample.model} · ${sample.width} × ${sample.height} · Seed ${sample.seed}`;
    document.querySelector("#viewer-prompt").textContent = sample.prompt;
    document.querySelector("#viewer-original").href = link.href;
    viewerImage.alt = link.querySelector("img").alt;
    viewerImage.src = link.href;
    viewer.showModal();
  });
}

document.querySelector("#close-viewer").addEventListener("click", () => viewer.close());
viewer.addEventListener("click", (event) => {
  if (event.target !== viewer) return;
  const bounds = viewer.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
});
viewer.addEventListener("close", () => viewerImage.removeAttribute("src"));

const copy = document.querySelector("#copy-command");
const status = document.querySelector("#copy-status");
copy.addEventListener("click", async () => {
  const code = document.querySelector("#run-command");
  try {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = "Copied";
    status.textContent = "Commands copied to the clipboard.";
    window.setTimeout(() => { copy.textContent = "Copy commands"; }, 2000);
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(code);
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = "Commands selected. Use your browser’s copy shortcut.";
  }
});
