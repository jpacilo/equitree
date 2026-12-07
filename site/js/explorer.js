// Section 2: the pipeline funnel and the data explorer map.

import { css, rgb, greenRamp, seqRamp, wealthColors, clusterBy, CLUSTERS, num, pct, fmtInt } from "./charts.js";
import { makeMap, boundaryPaths, inRings } from "./map.js";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function renderFunnel(S, el) {
    // One bar of every hexagon in the city, split by its fate (the map's "Pipeline stage" colours).
    // Brackets above show what is left after each filter; the steps below say why cells went.
    const f = S.filters;
    const segs = [
        { key: "kept", n: f.cells_analysis, label: "Analysed", v: "--hh" },
        { key: "few", n: f.cells_with_gvi_any - f.cells_analysis, label: "1 or 2 panoramas", v: "--hl" },
        { key: "none", n: f.cells_study_grid - f.cells_with_gvi_any, label: "No panorama", v: "--hl", hatch: true },
        { key: "grid", n: f.cells_city - f.cells_study_grid, label: "No building, or isolated", v: "--ns" },
    ];
    const total = f.cells_city;
    const steps = [
        { n: f.cells_city, label: "Hexagons in the city", why: "Every resolution-9 H3 cell, about 0.1 km² with 200 m edges, whose centre falls inside the official city boundary (HDX administrative boundaries)." },
        { n: f.cells_study_grid, label: "Study grid", drop: "grid", why: "Drops water, parkland and the watershed: cells with no building footprint detected at ≥ 90% confidence, then cells left with no neighbour." },
        { n: f.cells_with_gvi_any, label: "With at least one panorama", drop: "none", why: "Street View had no imagery near some cells, mostly off-road land and gated estates." },
        { n: f.cells_analysis, label: "Analysed (≥ 3 panoramas)", drop: "few", why: "Three or more panoramas per cell keep a single image from deciding the cell's street greenery." },
    ];
    const P = (n) => `${(100 * n) / total}%`;
    const seg = Object.fromEntries(segs.map((s) => [s.key, s]));
    const sw = (s) => `<i class="sw${s.hatch ? " hatch" : ""}" style="--c:var(${s.v})"></i>`;

    el.replaceChildren();
    const br = document.createElement("div");
    br.className = "fn-brackets";
    br.innerHTML = steps.map((s, k) => `<div class="fn-br" style="width:${P(s.n)}"><span><b>${fmtInt(s.n)}</b> ${k === 0 ? "in the city" : s.label.replace(/ \(.*\)/, "").toLowerCase()}</span></div>`).join("");
    const bar = document.createElement("div");
    bar.className = "fn-bar";
    bar.setAttribute("role", "img");
    bar.setAttribute("aria-label", segs.map((s) => `${s.label}: ${fmtInt(s.n)}`).join(", "));
    for (const s of segs) {
        const d = document.createElement("div");
        d.className = `fn-seg${s.hatch ? " hatch" : ""}`;
        d.style.width = P(s.n);
        d.style.setProperty("--c", `var(${s.v})`);
        d.title = `${s.label}: ${fmtInt(s.n)} cells (${((100 * s.n) / total).toFixed(0)}% of the city)`;
        bar.appendChild(d);
    }
    const lab = document.createElement("div");
    lab.className = "fn-labels";
    lab.innerHTML = segs.map((s) => `<div style="width:${P(s.n)}"><b>${fmtInt(s.n)}</b><span>${s.label}</span></div>`).join("");
    const list = document.createElement("ol");
    list.className = "fn-steps";
    list.innerHTML = steps.map((s) => {
        const d = s.drop ? seg[s.drop] : null;
        return `<li><b class="fn-title">${s.label}</b>`
            + (d ? `<span class="fn-drop">${sw(d)}removes ${fmtInt(d.n)}</span>` : `<span class="fn-drop">the starting set</span>`)
            + `<p>${s.why}</p></li>`;
    }).join("");
    el.append(br, bar, lab, list);
}

// -- layers -------------------------------------------------------------------------------

function layerDefs(S) {
    const stops = S.ndvi_image.ramp;
    return {
        ndvi: { title: "NDVI, cell mean", field: "ndvi", domain: [0.02, 0.3], ramp: () => greenRamp(stops, [0.02, 0.3]), fmt: (v) => v.toFixed(3) },
        gvi: { title: "GVI, mean of panoramas", field: "gvi", domain: [0, 0.4], ramp: () => greenRamp(stops, [0, 0.4]), fmt: (v) => v.toFixed(3) },
        wealth: { title: "Wealth proxy (PC1)", field: "wealth", domain: [-2.5, 2.5], ramp: () => seqRamp(wealthColors(), [-2.5, 2.5]), fmt: (v) => num(v, 2) },
        pop: { title: "Population per cell", field: "pop", domain: [0, 6000], ramp: () => seqRamp(["--q0", "--q2", "--q5"].map(css), [0, 6000]), fmt: (v) => fmtInt(v) },
        ntl: { title: "Night-time lights, log(1 + nW/cm²/sr)", field: "ntl", domain: [2.2, 4.4], ramp: () => seqRamp(["#20202a", "#5b4a8b", "#d98a3a", "#fbe7a1"], [2.2, 4.4]), fmt: (v) => v.toFixed(2) },
        bd: { title: "Building density, % of area", field: "bd", domain: [0, 80], ramp: () => seqRamp(["--q0", "--q2", "--q5"].map(css), [0, 80]), fmt: (v) => `${v.toFixed(0)}%` },
        c_ndvi: { title: "LISA clusters, wealth × NDVI", field: "c_ndvi_two_sided", cat: "cluster" },
        c_gvi: { title: "LISA clusters, wealth × GVI", field: "c_gvi_two_sided", cat: "cluster" },
        stage: { title: "Pipeline stage", field: "stage", cat: "stage" },
    };
}

const STAGES = [
    { code: 2, label: "Analysed", v: "--hh" },
    { code: 1, label: "Study grid, under 3 panoramas", v: "--hl" },
    { code: 0, label: "Dropped: no building or isolated", v: "--ns" },
];

function legendHTML(def, S) {
    if (def.cat === "cluster") {
        return `<b>${def.title}</b><div class="cats">${CLUSTERS.map((c) => `<i class="sw" style="background:var(${c.v})"></i><span>${c.short}</span>`).join("")}</div>`;
    }
    if (def.cat === "stage") {
        return `<b>${def.title}</b><div class="cats">${STAGES.map((c) => `<i class="sw" style="background:var(${c.v})"></i><span>${c.label}</span>`).join("")}</div>`;
    }
    const r = def.ramp();
    const n = 8;
    const grad = d3.range(n + 1).map((i) => r(def.domain[0] + (i / n) * (def.domain[1] - def.domain[0]))).join(",");
    const mid = (def.domain[0] + def.domain[1]) / 2;
    return `<b>${def.title}</b><div class="ramp" style="background:linear-gradient(90deg,${grad})"></div>
        <div class="ticks"><span>${def.fmt(def.domain[0])}</span><span>${def.fmt(mid)}</span><span>${def.fmt(def.domain[1])}</span></div>`;
}

// The cell opened on load: the analysed cell nearest the centre of a named barangay.
function defaultCellIn(C, bounds, name) {
    const b = bounds ? bounds.barangays.findIndex((x) => x.name === name) : -1;
    const cells = d3.range(C.n).filter((i) => C.brgy[i] === b && C.stage[i] === 2);
    if (!cells.length) return null;
    const ll = cells.map((i) => h3.cellToLatLng(C.h3[i]));
    const c = [d3.mean(ll, (p) => p[0]), d3.mean(ll, (p) => p[1])];
    return cells[d3.minIndex(ll, (p) => (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2)];
}

export function renderExplorer(ctx, els) {
    const { S, C, bounds, panos, isDark } = ctx;
    const defs = layerDefs(S);
    const B = bounds ? boundaryPaths(bounds) : { barangays: [], city: [] };
    const brgyName = (i) => (i >= 0 && bounds ? bounds.barangays[i].name : "outside the barangay layer");
    const idx = d3.range(C.n);
    const defaultCell = (name) => defaultCellIn(C, bounds, name);
    let layer = els.layerEl.value, selected = null, selectedPano = null;
    const m = makeMap(els.mapEl, isDark);
    if (!m) return;

    const hoverTip = d3.select(els.mapEl).append("div").attr("class", "tooltip").attr("hidden", true);

    function colourFn() {
        const def = defs[layer];
        const alpha = isDark() ? 215 : 200;
        if (def.cat === "cluster") {
            const col = Object.fromEntries(CLUSTERS.map((c) => [c.code, rgb(css(c.v), c.code === 0 ? 150 : 230)]));
            return (i) => (C[def.field][i] >= 0 ? col[C[def.field][i]] : [0, 0, 0, 0]);
        }
        if (def.cat === "stage") {
            const col = Object.fromEntries(STAGES.map((c) => [c.code, rgb(css(c.v), c.code === 0 ? 160 : 200)]));
            return (i) => col[C.stage[i]];
        }
        const r = def.ramp();
        const vals = C[def.field];
        return (i) => (vals[i] == null ? [0, 0, 0, 0] : rgb(r(vals[i]), alpha));
    }

    function visible() {
        const def = defs[layer];
        if (def.cat === "stage") return idx;
        // continuous layers: the study grid, or the analysed cells for analysis-only fields
        return idx.filter((i) => C.stage[i] >= 1 && C[def.field][i] != null && (def.cat !== "cluster" || C[def.field][i] >= 0));
    }

    function layers() {
        const out = [];
        const data = visible();
        const fill = colourFn();
        if (els.rasterEl.checked) {
            out.push(new deck.BitmapLayer({ id: "ndvi-img", image: "data/ndvi.png", bounds: S.ndvi_image.bounds, opacity: 0.9 }));
        }
        if (!els.rasterEl.checked || defs[layer].cat) {
            out.push(new deck.H3HexagonLayer({
                id: "cells", data, getHexagon: (i) => C.h3[i], getFillColor: fill, extruded: false, stroked: false,
                pickable: true, autoHighlight: true, highlightColor: [255, 255, 255, 70],
                opacity: els.rasterEl.checked ? 0.75 : 1,
                updateTriggers: { getFillColor: [layer, isDark()] },
                onHover: hover, onClick: (info) => { selected = info.object ?? null; selectedPano = null; side(); m.setLayers(layers()); },
            }));
        }
        if (els.brgyEl.checked) {
            const line = rgb(css("--ink-2"), isDark() ? 110 : 120);
            out.push(new deck.PathLayer({ id: "brgy", data: B.barangays, getPath: (d) => d.path, getColor: line, widthMinPixels: 0.6, widthMaxPixels: 1 }));
            out.push(new deck.PathLayer({ id: "city", data: B.city, getPath: (d) => d.path, getColor: rgb(css("--ink"), 200), widthMinPixels: 1.4 }));
        }
        if (els.panosEl.checked && panos) {
            const r = greenRamp(S.ndvi_image.ramp, [0, 0.4]);
            const edge = rgb(css("--ink"), 140);
            out.push(new deck.ScatterplotLayer({
                id: "panos", data: d3.range(panos.n), getPosition: (i) => [panos.lng[i], panos.lat[i]],
                getFillColor: (i) => rgb(r(panos.gvi[i]), 235), getLineColor: edge, stroked: true, lineWidthMinPixels: 0.5,
                getRadius: 14, radiusMinPixels: 2.5, radiusMaxPixels: 7, pickable: true,
                onHover: hover, onClick: (info) => { selectedPano = info.object ?? null; selected = null; side(); m.setLayers(layers()); },
            }));
        }
        if (selected != null) {
            out.push(new deck.H3HexagonLayer({
                id: "sel", data: [selected], getHexagon: (i) => C.h3[i], filled: false, stroked: true, extruded: false,
                getLineColor: rgb(css("--ink")), lineWidthMinPixels: 2.5,
            }));
        }
        return out;
    }

    function hover(info) {
        if (info.object == null || !info.layer) { hoverTip.attr("hidden", true); return; }
        const i = info.object;
        let html;
        if (info.layer.id === "panos") {
            html = `<div class="title">Panorama</div>GVI ${panos.gvi[i].toFixed(3)} · ${panos.year[i]}-${String(panos.month[i]).padStart(2, "0")}`;
        } else {
            const def = defs[layer];
            const v = C[def.field][i];
            const val = def.cat === "cluster" ? clusterBy[v]?.short : def.cat === "stage" ? STAGES.find((s) => s.code === v).label : v == null ? "–" : def.fmt(v);
            html = `<div class="title">${brgyName(C.brgy[i])}</div>${val}`;
        }
        hoverTip.html(html).attr("hidden", null).style("left", `${info.x + 14}px`).style("top", `${info.y + 10}px`);
    }

    function row(dl, k, v) {
        const dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = k;
        dd.textContent = v;
        dl.append(dt, dd);
    }

    function side() {
        const el = els.sideEl;
        el.replaceChildren();
        if (selectedPano != null && panos) {
            const i = selectedPano;
            const h = document.createElement("h4");
            h.textContent = "Street-view panorama";
            const sub = document.createElement("p");
            sub.className = "sub";
            const bi = bounds ? bounds.barangays.findIndex((b) => inRings(b.rings, panos.lng[i], panos.lat[i])) : -1;
            sub.textContent = `${brgyName(bi)} · captured ${panos.year[i]}-${String(panos.month[i]).padStart(2, "0")}`;
            const dl = document.createElement("dl");
            row(dl, "GVI, all four views", panos.gvi[i].toFixed(3));
            ["0° (north)", "90° (east)", "180° (south)", "270° (west)"].forEach((lab, k) => row(dl, `GVI facing ${lab}`, panos.h[k][i].toFixed(3)));
            const a = document.createElement("a");
            // viewpoint: Google Maps falls back to the current imagery at this spot if the panorama ID has been retired
            a.href = `https://www.google.com/maps/@?api=1&map_action=pano&pano=${encodeURIComponent(panos.id[i])}&viewpoint=${panos.lat[i]},${panos.lng[i]}`;
            a.target = "_blank";
            a.rel = "noopener";
            a.textContent = "Open this panorama in Google Maps ↗";
            const note = document.createElement("p");
            note.className = "hint";
            const when = `${MONTHS[panos.month[i] - 1]} ${panos.year[i]}`;
            note.textContent = `The image scored here was captured in ${when}. If Google has since replaced it, the link opens the current imagery at the same spot, which can differ from what was scored; check the capture date Google shows.`;
            el.append(h, sub, dl, a, note);
            return;
        }
        if (selected == null) {
            el.innerHTML = '<p class="hint">Click a hexagon or a panorama dot.</p>';
            return;
        }
        const i = selected;
        const h = document.createElement("h4");
        h.textContent = brgyName(C.brgy[i]);
        const sub = document.createElement("p");
        sub.className = "sub";
        sub.textContent = `H3 ${C.h3[i]} · ${STAGES.find((s) => s.code === C.stage[i]).label.toLowerCase()}`;
        const dl = document.createElement("dl");
        if (C.pop[i] != null) row(dl, "Residents (WorldPop)", fmtInt(C.pop[i]));
        if (C.ndvi[i] != null) row(dl, "NDVI", C.ndvi[i].toFixed(3));
        if (C.gvi[i] != null) row(dl, "GVI", `${C.gvi[i].toFixed(3)} (${C.gvin[i]} pano${C.gvin[i] === 1 ? "" : "s"})`);
        if (C.ntl[i] != null) row(dl, "Night lights, log", C.ntl[i].toFixed(2));
        if (C.bd[i] != null) row(dl, "Building density", `${C.bd[i].toFixed(1)}%`);
        if (C.wealth[i] != null) row(dl, "Wealth proxy", `${num(C.wealth[i], 2)} (Q${C.wq[i]})`);
        if (C.lisa[i]) {
            row(dl, "LISA, NDVI", clusterBy[C.c_ndvi_two_sided[i]].key);
            row(dl, "LISA, GVI", clusterBy[C.c_gvi_two_sided[i]].key);
        }
        el.append(h, sub, dl);
        if (C.stage[i] === 2) {
            const p = document.createElement("p");
            p.className = "hint";
            p.textContent = `Wealth quintile ${C.wq[i]} of 5. Cluster labels use two-sided p < 0.05; Section 6 also shows a stricter test.`;
            el.appendChild(p);
        }
        const more = document.createElement("p");
        more.className = "hint";
        more.textContent = "Click another hexagon or a panorama dot.";
        el.appendChild(more);
    }

    function refresh() {
        hoverTip.attr("hidden", true);
        els.legendEl.innerHTML = legendHTML(defs[layer], S);
        if (els.rasterEl.checked && !defs[layer].cat) {
            const r = greenRamp(S.ndvi_image.ramp, [0, 0.6]);
            const grad = d3.range(9).map((k) => r(k * 0.075)).join(",");
            els.legendEl.innerHTML = `<b>Sentinel-2 NDVI, 2024 median, 20 m</b><div class="ramp" style="background:linear-gradient(90deg,${grad})"></div><div class="ticks"><span>0</span><span>0.3</span><span>0.6</span></div>`;
        }
        m.setLayers(layers());
    }

    els.layerEl.addEventListener("change", () => { layer = els.layerEl.value; refresh(); });
    for (const e of [els.rasterEl, els.panosEl, els.brgyEl]) e.addEventListener("change", refresh);
    document.addEventListener("themechange", () => setTimeout(refresh, 50));
    selected = defaultCell("U.P. Campus");
    refresh();
    side();
}
