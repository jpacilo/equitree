// Section 3: how many views a panorama needs. The compass toggles views of one panorama and the
// readouts give the precomputed city-level result for that choice; the grid crosses views with
// panoramas per cell (summary.robustness.views).

import { css, frame, num, pct, signed, seqRamp } from "./charts.js";

const NAMES = { 0: "North", 90: "East", 180: "South", 270: "West" };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const key = (hs) => [...hs].sort((a, b) => a - b).join(",");
const label = (hs) => (hs.length === 4 ? "all four" : hs.map((h) => NAMES[h]).join(" + "));

export function renderViews(ctx, { compassEl, pickEl, panoEl, readEl, gridEl, noteEl }) {
    const V = ctx.S.robustness.views, P = ctx.panos;
    const H = V.headings;
    const bySubset = Object.fromEntries(V.subsets.map((s) => [key(s.h), s]));
    const state = { on: new Set([0, 180]), i: 0 };  // open on an opposite pair, so every readout compares something

    // example panoramas: by how much the four views disagree
    const spread = Array.from({ length: P.n }, (_, i) => {
        const v = H.map((_, k) => P.h[k][i]);
        return Math.max(...v) - Math.min(...v);
    });
    const order = d3.range(P.n).sort((a, b) => spread[a] - spread[b]);
    const picks = {
        typical: order[Math.floor(P.n / 2)],
        uneven: order[Math.floor(P.n * 0.98)],
    };
    state.i = picks.uneven;

    // -- compass ---------------------------------------------------------------------------
    const S = 280, c = S / 2, R = 118;
    const svg = d3.select(compassEl).attr("viewBox", `0 0 ${S} ${S}`);
    svg.selectAll("*").remove();
    const arc = d3.arc().innerRadius(26).outerRadius(R).padAngle(0.03).cornerRadius(4);
    const g = svg.append("g").attr("transform", `translate(${c},${c})`);
    const wedges = g.selectAll("g.view").data(H).join("g").attr("class", "view")
        .attr("tabindex", 0).attr("role", "button");
    wedges.append("path").attr("d", (h) => arc({ startAngle: ((h - 45) * Math.PI) / 180, endAngle: ((h + 45) * Math.PI) / 180 }));
    const lab = (h) => arc.centroid({ startAngle: ((h - 45) * Math.PI) / 180, endAngle: ((h + 45) * Math.PI) / 180 });
    wedges.append("text").attr("class", "dir").attr("text-anchor", "middle")
        .attr("x", (h) => lab(h)[0]).attr("y", (h) => lab(h)[1] - 9).text((h) => `${NAMES[h]} · ${h}°`);
    wedges.append("text").attr("class", "val").attr("text-anchor", "middle")
        .attr("x", (h) => lab(h)[0]).attr("y", (h) => lab(h)[1] + 12);
    g.append("circle").attr("class", "cam").attr("r", 20);
    const centre = g.append("text").attr("class", "cam-val").attr("text-anchor", "middle").attr("dy", "0.35em");

    const toggle = (h) => {
        if (state.on.has(h)) { if (state.on.size > 1) state.on.delete(h); } else state.on.add(h);
        update();
    };
    wedges.on("click", (e, h) => toggle(h));
    wedges.on("keydown", (e, h) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(h); } });

    // -- panorama picker -------------------------------------------------------------------
    pickEl.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        state.i = b.dataset.pick === "random" ? Math.floor(Math.random() * P.n) : picks[b.dataset.pick];
        pickEl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
        update();
    });

    const isOpposite = (hs) => hs.length === 2 && Math.abs(hs[0] - hs[1]) === 180;

    // -- grid: views per panorama x panoramas per cell ---------------------------------------
    function drawGrid() {
        const cols = [1, 2, 3, null];
        const { g: gg, iw, ih, narrow } = frame(gridEl, { height: 250, m: { t: 40, r: 8, b: 8, l: 64 }, label: "Cell ranking agreement by views per panorama and panoramas per cell" });
        const x = d3.scaleBand().domain(cols.map(String)).range([0, iw]).padding(0.06);
        const y = d3.scaleBand().domain([1, 2, 3, 4]).range([0, ih]).padding(0.08);
        const col = seqRamp(["--g0", "--g1", "--g2", "--g3", "--g4", "--g5"].map(css), [0.5, 1]);
        const pmed = V.panos_per_cell.median;
        gg.selectAll("text.ch").data(cols).join("text").attr("class", "annot").attr("text-anchor", "middle")
            .attr("x", (m) => x(String(m)) + x.bandwidth() / 2).attr("y", -10)
            .text((m) => (m === null ? (narrow ? "all" : `all (median ${pmed})`) : m === 1 ? "1 panorama" : `${m} panoramas`));
        gg.append("text").attr("class", "annot").attr("x", -8).attr("y", -10).attr("text-anchor", "end").text("per cell →");
        gg.selectAll("text.rh").data([1, 2, 3, 4]).join("text").attr("class", "annot").attr("text-anchor", "end")
            .attr("x", -8).attr("y", (n) => y(n) + y.bandwidth() / 2).attr("dy", "0.35em").text((n) => (n === 1 ? "1 view" : `${n} views`));
        const cell = gg.selectAll("g.cell").data(V.grid).join("g").attr("class", "cell")
            .attr("transform", (d) => `translate(${x(String(d.m))},${y(d.n)})`);
        cell.append("rect").attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("rx", 4)
            .attr("fill", (d) => col(d.rho))
            .attr("stroke", (d) => (d.n === state.on.size ? css("--ink") : "none")).attr("stroke-width", 1.5);
        const dark = (d) => d3.lab(col(d.rho)).l < 60;  // white text on the darker greens
        cell.append("text").attr("class", "rho").attr("x", x.bandwidth() / 2).attr("y", y.bandwidth() / 2 - (narrow ? 0 : 4)).attr("text-anchor", "middle").attr("dy", "0.35em")
            .style("fill", (d) => (dark(d) ? "#fff" : "#0b0b0b")).text((d) => `ρ ${d.rho.toFixed(2)}`);
        if (!narrow) cell.append("text").attr("class", "imgs").attr("x", x.bandwidth() / 2).attr("y", y.bandwidth() / 2 + 13).attr("text-anchor", "middle")
            .style("fill", (d) => (dark(d) ? "rgba(255,255,255,0.85)" : "rgba(11,11,11,0.62)"))
            .text((d) => (d.m === null ? `about ${d.n * pmed} images` : `${d.n * d.m} image${d.n * d.m > 1 ? "s" : ""}`) + `, ±${(100 * d.err_med).toFixed(1)} pts`);
    }

    // -- update ----------------------------------------------------------------------------
    function update() {
        const i = state.i;
        const gvi = H.map((_, k) => P.h[k][i]);
        const col = seqRamp(["--g0", "--g1", "--g2", "--g3", "--g4", "--g5"].map(css), [0, 0.5]);
        wedges.classed("off", (h) => !state.on.has(h)).attr("aria-pressed", (h) => String(state.on.has(h)))
            .attr("aria-label", (h, k) => `${NAMES[h]} view, GVI ${pct(gvi[k], 1)}${state.on.has(h) ? "" : ", left out"}`);
        wedges.select("path").attr("fill", (h, k) => (state.on.has(h) ? col(gvi[k]) : "none"));
        wedges.select("text.val").text((h, k) => pct(gvi[k], 1))
            .style("fill", (h, k) => (!state.on.has(h) ? css("--ink") : d3.lab(col(gvi[k])).l < 60 ? "#fff" : "#0b0b0b"));
        wedges.select("text.dir").style("fill", (h, k) => (!state.on.has(h) ? css("--muted") : d3.lab(col(gvi[k])).l < 60 ? "rgba(255,255,255,0.85)" : "rgba(11,11,11,0.6)"));
        const ks = H.map((h, k) => (state.on.has(h) ? k : -1)).filter((k) => k >= 0);
        const mine = d3.mean(ks, (k) => gvi[k]), all = d3.mean(gvi);
        centre.text(pct(mine, 0));

        const id = P.id[i];
        panoEl.innerHTML = "";
        const when = `${MONTHS[P.month[i] - 1]} ${P.year[i]}`;
        const a = document.createElement("a");
        a.href = `https://www.google.com/maps/@?api=1&map_action=pano&pano=${encodeURIComponent(id)}&viewpoint=${P.lat[i]},${P.lng[i]}`;
        a.target = "_blank";
        a.rel = "noopener";
        a.textContent = "Open it in Google Maps";
        panoEl.append(`Panorama captured ${when}. `, a, ". If Google has since replaced it, the link opens newer imagery at the same spot.");

        const s = bySubset[key(state.on)];
        readEl.innerHTML = "";
        const views = state.on.size === 4 ? "all four views" : label([...state.on].sort((p, q) => p - q));
        const rows = [
            ["This panorama", "changes with the example picked on the left"],
            [
                [`GVI from ${views}`, pct(mine, 1)],
                ["GVI from all four views (the study's estimate)", pct(all, 1)],
                ["Difference, GVI points", signed((mine - all) * 100, 1)],
            ],
            ["Whole city", `the same views used for all ${V.n_panos.toLocaleString("en-US")} panoramas`],
            [
                [`Concentration index of GVI (all four views: ${num(bySubset[key(H)].ci, 3)})`, num(s.ci, 3)],
                ["Cells in the same order as with all four views (Spearman ρ; 1 = identical)", s.rho.toFixed(3)],
                ["Typical change in a cell's GVI, points", `±${(100 * s.err_med).toFixed(1)}`],
            ],
        ];
        for (const r of rows) {
            if (typeof r[0] === "string") {
                const h = document.createElement("div");
                h.className = "readout-head";
                h.innerHTML = "<b></b><span></span>";
                h.firstChild.textContent = r[0];
                h.lastChild.textContent = r[1];
                readEl.appendChild(h);
                continue;
            }
            for (const [l, v] of r) {
                const d = document.createElement("div");
                d.className = "readout";
                d.innerHTML = "<b></b>";
                d.firstChild.textContent = v;
                d.append(l);
                readEl.appendChild(d);
            }
        }
        const n = state.on.size;
        noteEl.textContent = n === 4
            ? "All four views: the study's estimate. Click a view in the compass to see what leaving it out does."
            : n === 2 && isOpposite([...state.on])
                ? "Two opposite views see both sides of a street, or both ends of it, and rank cells almost as well as three views."
                : n === 2
                    ? "Two neighbouring views see one side of the street only. They rank cells clearly worse than an opposite pair with the same number of images."
                    : n === 1
                        ? "One view per panorama still gives a city index of the same sign and size, but individual cells move around a lot."
                        : "Three views are close to four: the cell ranking barely changes.";
        drawGrid();
    }
    update();
    return { redraw: update };
}
