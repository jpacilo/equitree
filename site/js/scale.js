// Section 7: Metro Manila's cities on the same H3 grid as the pilot. Each city ships as
// compacted H3 cells (scripts/18_export_site.py); h3-js expands them to resolution 9 and
// d3 draws every hexagon. Quezon City is green, darker where the study analysed cells.

import { css, fmtInt, legend } from "./charts.js";

const PILOT = "Quezon City";
const LAT0 = (14.6 * Math.PI) / 180;  // scale longitude by cos(latitude): near-true shapes at Manila

export function renderScale(scale, C, { mapEl, sideEl, legendEl }) {
    if (!window.h3) { mapEl.textContent = "The map needs h3-js, which did not load."; return; }
    const P = scale.pilot;
    const analysed = new Set();
    if (C) for (let i = 0; i < C.n; i++) if (C.stage[i] === 2) analysed.add(C.h3[i]);

    const cities = scale.cities.map((c) => {
        const cells = h3.uncompactCells(c.h3, 9);
        return { ...c, cells: cells.length, list: cells, pilot: c.name === PILOT };
    });
    const total = { name: "Metro Manila", cells: scale.total.cells, pop: scale.total.pop, area_km2: scale.total.area_km2, all: true };
    const qc = cities.find((c) => c.pilot);
    const qcAnalysed = [...analysed];  // the pilot grid follows the PSA boundary, so a few cells lie just past GADM's

    // geometry: planar lng·cos(lat0), lat; no spherical winding to get wrong
    const ring = (h) => h3.cellToBoundary(h, true).map(([lng, lat]) => [lng * Math.cos(LAT0), lat]);
    const multi = (cells) => ({ type: "MultiPolygon", coordinates: cells.map((h) => [ring(h)]) });
    const outline = (cells) => ({
        type: "MultiPolygon",
        coordinates: h3.cellsToMultiPolygon(cells, true).map((poly) => poly.map((r) => r.map(([lng, lat]) => [lng * Math.cos(LAT0), lat]))),
    });
    for (const c of cities) {
        c.hex = multi(c.pilot ? c.list.filter((h) => !analysed.has(h)) : c.list);
        c.edge = outline(c.list);
    }
    const qcHexAnalysed = multi(qcAnalysed);

    legend(legendEl, [
        { dot: true, color: css("--g4"), label: `Analysed in the pilot (${fmtInt(qcAnalysed.length)} cells)` },
        { dot: true, color: css("--g2"), label: "Rest of Quezon City" },
        { dot: true, color: css("--axis"), label: "The other 15 cities" },
    ]);

    // -- map --------------------------------------------------------------------------------
    mapEl.replaceChildren();
    const W = mapEl.clientWidth || 420;
    const all = { type: "GeometryCollection", geometries: cities.map((c) => c.edge) };
    const proj0 = d3.geoIdentity().reflectY(true).fitWidth(W, all);
    const bb = d3.geoPath(proj0).bounds(all);
    const H = Math.min(Math.ceil(bb[1][1] - bb[0][1]) + 8, 640);
    const proj = d3.geoIdentity().reflectY(true).fitExtent([[4, 4], [W - 4, H - 4]], all);
    const path = d3.geoPath(proj);

    const svg = d3.select(mapEl).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", W).attr("height", H)
        .attr("role", "img").attr("aria-label", `Map of Metro Manila's ${cities.length} cities on resolution-9 H3 cells; Quezon City, the pilot, in green`);
    const fillOf = (c, hot) => (c.pilot ? css("--g2") : hot ? css("--muted") : css("--axis"));
    const hexG = svg.append("g").attr("stroke", css("--surface")).attr("stroke-width", W < 480 ? 0.3 : 0.5);
    const hexes = hexG.selectAll("path.city").data(cities).join("path").attr("class", "city")
        .attr("d", (c) => path(c.hex)).attr("fill", (c) => fillOf(c, false));
    hexG.append("path").attr("d", path(qcHexAnalysed)).attr("fill", css("--g4")).attr("pointer-events", "none");
    svg.append("g").attr("fill", "none").attr("stroke", css("--surface")).attr("stroke-width", 2).attr("pointer-events", "none")
        .selectAll("path").data(cities).join("path").attr("d", (c) => path(c.edge));
    const hot = svg.append("path").attr("fill", "none").attr("stroke", css("--ink")).attr("stroke-width", 1.5).attr("pointer-events", "none");
    const qb = path.bounds(qc.edge), ly = path.centroid(qc.edge)[1];
    const right = qb[1][0] + 120 < W;  // label beside the city if there is room, else on it
    const lx = right ? qb[1][0] + 10 : path.centroid(qc.edge)[0];
    const lab = svg.append("g").attr("class", "halo").attr("pointer-events", "none").attr("font-size", 12).attr("text-anchor", right ? "start" : "middle");
    lab.append("text").attr("x", lx).attr("y", ly - 2).attr("font-weight", 600).attr("fill", css("--ink")).text(PILOT);
    lab.append("text").attr("x", lx).attr("y", ly + 13).attr("fill", css("--ink-2")).text("the pilot");
    const hoverLab = svg.append("g").attr("class", "halo").attr("pointer-events", "none").append("text")
        .attr("font-size", 12).attr("font-weight", 600).attr("text-anchor", "middle").attr("fill", css("--ink"));

    hexes.style("cursor", "pointer")
        .on("mouseenter", (e, c) => show(c)).on("mouseleave", () => show(null))
        .on("click", (e, c) => show(c));

    // -- side: readout and the ranked list -----------------------------------------------------
    sideEl.replaceChildren();
    const read = document.createElement("div");
    read.className = "scale-read";
    read.setAttribute("aria-live", "polite");
    const list = document.createElement("ol");
    list.className = "scale-list";
    const maxCells = d3.max(cities, (c) => c.cells);
    const rows = new Map();
    for (const c of cities) {
        const li = document.createElement("li");
        const b = document.createElement("button");
        b.type = "button";
        b.innerHTML = `<span class="nm">${c.name}</span><span class="bar"><i style="width:${(100 * c.cells) / maxCells}%"></i></span><span class="v">${fmtInt(c.cells)}</span>`;
        if (c.pilot) b.classList.add("pilot");
        b.addEventListener("mouseenter", () => show(c));
        b.addEventListener("focus", () => show(c));
        b.addEventListener("mouseleave", () => show(null));
        b.addEventListener("blur", () => show(null));
        li.appendChild(b);
        list.appendChild(li);
        rows.set(c, b);
    }
    const head = document.createElement("p");
    head.className = "scale-head";
    head.innerHTML = "<span>City</span><span>H3 cells</span>";
    sideEl.append(read, head, list);

    const images = (cells) => cells * P.views_per_grid_cell;
    const minutes = (cells) => (P.inference_minutes * images(cells)) / P.views;
    const approx = (v, step) => fmtInt(Math.max(step, Math.round(v / step) * step));
    function readout(c) {
        const t = c ?? total;
        const img = images(t.cells), min = minutes(t.cells);
        const rowsHTML = [
            ["H3 cells", fmtInt(t.cells)],
            ["Residents", `${(t.pop / 1e6).toFixed(2)} million`],
            ["Street images, at the pilot's rate", `≈ ${approx(img, img > 20000 ? 1000 : 100)}`],
            ["Inference, Apple M3 Pro", `≈ ${approx(min, min >= 20 ? 5 : 1)} min`],
        ].map(([k, v]) => `<div class="row"><span>${k}</span><b>${v}</b></div>`).join("");
        const note = t.all ? `${cities.length} cities on one grid. Hover a city or a row.`
            : t.pilot ? `The pilot analysed ${fmtInt(qcAnalysed.length)} cells, from ${fmtInt(P.views)} street images.`
            : `${((100 * t.cells) / total.cells).toFixed(1)}% of the region's cells.`;
        read.innerHTML = `<h4>${t.name}${t.pilot ? ' <span class="tag">pilot</span>' : ""}</h4>${rowsHTML}<p class="hint">${note}</p>`;
    }
    function show(c) {
        hexes.attr("fill", (d) => fillOf(d, d === c));
        hot.attr("d", c ? path(c.edge) : null);
        if (c && !c.pilot) { const [x, y] = path.centroid(c.edge); hoverLab.attr("x", x).attr("y", y + 4).text(c.name); } else hoverLab.text("");
        for (const [d, b] of rows) b.classList.toggle("on", d === c);
        readout(c);
    }
    show(null);
}
