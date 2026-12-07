import { onRedraw } from "./charts.js";
import { renderExplorer, renderFunnel } from "./explorer.js";
import { renderYears, renderModels, renderSegPlay } from "./greenery.js";
import { renderArchitecture } from "./arch.js";
import { renderViews } from "./views.js";
import { renderPCA } from "./wealth.js";
import { renderToy, renderCurves, renderBarangays, renderRobustness } from "./inequality.js";
import { renderLisa } from "./lisa.js";
import { renderAudits } from "./audit.js";
import { renderScale } from "./scale.js";
import { renderTraining } from "./training.js";

const $ = (id) => document.getElementById(id);

// -- theme ---------------------------------------------------------------------------

const themeBtn = $("theme-toggle");
const systemDark = matchMedia("(prefers-color-scheme: dark)");
export const isDark = () => (document.documentElement.dataset.theme || (systemDark.matches ? "dark" : "light")) === "dark";
function syncThemeButton() {
    themeBtn.classList.toggle("is-dark", isDark());
    themeBtn.setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode");
}
themeBtn.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* storage unavailable: theme lasts this visit */ }
    syncThemeButton();
    document.dispatchEvent(new Event("themechange"));
});
systemDark.addEventListener("change", () => { syncThemeButton(); document.dispatchEvent(new Event("themechange")); });
syncThemeButton();

// -- data -----------------------------------------------------------------------------

async function load(name) {
    try {
        const r = await fetch(`data/${name}.json`);
        return r.ok ? await r.json() : null;
    } catch (e) {
        return null;
    }
}

function guard(name, fn) {
    try { fn(); } catch (e) { console.error(`[${name}]`, e); }
}

const names = ["summary", "cells", "panos", "bounds", "architecture", "scale", "audits"];
const D = Object.fromEntries(await Promise.all(names.map(async (n) => [n, await load(n)])));
const { summary: S, cells: C } = D;

// Rows for the analysis cells (stage 2), used by most charts.
const rows = [];
if (C) for (let i = 0; i < C.n; i++) if (C.stage[i] === 2) rows.push(i);
const ctx = { S, C, rows, bounds: D.bounds, panos: D.panos, isDark };

if (S) guard("funnel", () => renderFunnel(S, $("funnel")));
if (S?.training) guard("training", () => onRedraw(() => renderTraining(S.training, S.segmentation.deeplabv3_mobilenetv3.test.miou,
    { lossEl: $("train-loss"), iouEl: $("train-iou"), legendEl: $("train-legend") })));
if (S) {
    guard("years", () => onRedraw(() => renderYears(S, $("years"))));
    guard("models", () => renderModels(S, $("models-table")));
}
guard("seg", () => renderSegPlay({ svgEl: $("seg-svg"), readEl: $("seg-readouts"), noteEl: $("seg-note") }));
if (S?.robustness?.views && D.panos) guard("views", () => {
    const v = renderViews(ctx, {
        compassEl: $("views-compass"), pickEl: $("views-pick"), panoEl: $("views-pano"), readEl: $("views-readouts"),
        gridEl: $("views-grid"), noteEl: $("views-note"),
    });
    onRedraw(v.redraw);
});
if (D.architecture) guard("arch", () => {
    const a = renderArchitecture(D.architecture, { svgEl: $("arch-svg"), detailEl: $("arch-detail"), tableEl: $("arch-table") });
    onRedraw(a.draw);
});
if (S && C) {
    guard("pca", () => onRedraw(() => renderPCA(ctx, $("pca-chart"))));
    guard("toy", () => {
        const t = renderToy({ presetEl: $("toy-preset"), orderEl: $("toy-order"), readEl: $("toy-readouts"), noteEl: $("toy-note"), chartEl: $("toy-chart"), legendEl: $("toy-legend") });
        onRedraw(t.redraw);
    });
    guard("curves", () => {
        const curves = renderCurves(ctx, { areaEl: $("cc-area"), noteEl: $("cc-note"), chartEl: $("cc-chart"), legendEl: $("cc-legend"), qEl: $("q-chart"), qLegendEl: $("q-legend") });
        guard("barangays", () => renderBarangays(ctx, { chartEl: $("bd-chart"), legendEl: $("bd-legend"), sortEl: $("bd-sort"), onPick: curves.select }));
    });
    guard("robust", () => renderRobustness(S, $("robust-table")));
}
if (D.audits && C) guard("audits", () => renderAudits(ctx, D.audits, { el: $("audits"), maskEl: $("audit-mask") }));

// -- maps: wait for the async map libraries (a slow CDN then delays only the maps) ------

function libReady(id, global) {
    if (window[global]) return Promise.resolve();
    return new Promise((resolve) => {
        const el = $(id);
        if (!el) return resolve();
        el.addEventListener("load", resolve, { once: true });
        el.addEventListener("error", resolve, { once: true });  // the map code shows its own fallback
    });
}
// the Metro Manila map needs only h3-js, so it does not wait for deck.gl or MapLibre
if (D.scale) libReady("lib-h3", "h3").then(() => guard("scale", () => onRedraw(() =>
    renderScale(D.scale, C, { mapEl: $("scale-chart"), sideEl: $("scale-side"), legendEl: $("scale-legend") }))));
await Promise.all([libReady("lib-maplibre", "maplibregl"), libReady("lib-h3", "h3"), libReady("lib-deck", "deck")]);
if (S && C) {
    guard("explorer", () => renderExplorer(ctx, {
        mapEl: $("ex-map"), sideEl: $("ex-side"), legendEl: $("ex-legend"), layerEl: $("ex-layer"),
        rasterEl: $("ex-raster"), panosEl: $("ex-panos"), brgyEl: $("ex-brgy"),
    }));
    guard("lisa", () => renderLisa(ctx, {
        mapEl: $("lisa-map"), sideEl: $("lisa-side"), legendEl: $("lisa-legend"), metricEl: $("lisa-metric"), ruleEl: $("lisa-rule"),
        scatterEl: $("moran-chart"), tableEl: $("lisa-table"), captionEl: $("lisa-caption"),
    }));
}
