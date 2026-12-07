// Section 6: bivariate LISA. Cluster labels and the main-analysis p-values come from Python
// (esda); clicking a cell recomputes its statistic from its neighbours and runs a fresh
// permutation test in the browser, to show the mechanics.

import { css, rgb, frame, axes, tooltip, placeTip, CLUSTERS, clusterBy, num, signed, pct, fmtInt } from "./charts.js";
import { makeMap, boundaryPaths } from "./map.js";

const RULE_TEXT = {
    two_sided: "a two-sided p-value below 0.05 (999 permutations)",
    fdr: "two-sided p-values from 9,999 permutations, keeping the false discovery rate at 5% (Benjamini–Hochberg)",
};

export function renderLisa(ctx, els) {
    const { S, C, bounds, isDark } = ctx;
    const L = [];  // indices of the 875 LISA cells
    for (let i = 0; i < C.n; i++) if (C.lisa[i]) L.push(i);
    const n = L.length;
    let metric = "ndvi", rule = els.ruleEl.value, selected = defaultCell();
    const B = bounds ? boundaryPaths(bounds) : { barangays: [], city: [] };
    const brgyName = (i) => (bounds && C.brgy[i] >= 0 ? bounds.barangays[C.brgy[i]].name : "");
    const m = makeMap(els.mapEl, isDark);

    function defaultCell() {
        // the most populous cell that is clearly significant for NDVI (p < 0.01), so a fresh draw agrees with its label
        let best = null;
        for (let i = 0; i < C.n; i++) if (C.lisa[i] && C.c_ndvi_two_sided[i] > 0 && C.p2_ndvi[i] < 0.01 && (best == null || C.pop[i] > C.pop[best])) best = i;
        return best ?? L[0];
    }
    const field = () => `c_${metric}_${rule}`;

    function layers() {
        if (!m) return [];
        const col = Object.fromEntries(CLUSTERS.map((c) => [c.code, rgb(css(c.v), c.code === 0 ? 140 : 235)]));
        const f = C[field()];
        const nb = new Set(C.nb[selected]);
        return [
            new deck.H3HexagonLayer({
                id: "lisa", data: L, getHexagon: (i) => C.h3[i], getFillColor: (i) => col[f[i]], extruded: false, stroked: false,
                pickable: true, autoHighlight: true, highlightColor: [255, 255, 255, 80],
                updateTriggers: { getFillColor: [metric, rule, isDark()] },
                onClick: (info) => { if (info.object != null) select(info.object); },
                onHover: hover,
            }),
            new deck.PathLayer({ id: "city", data: B.city, getPath: (d) => d.path, getColor: rgb(css("--ink"), 180), widthMinPixels: 1.2 }),
            new deck.H3HexagonLayer({
                id: "nb", data: [...nb], getHexagon: (i) => C.h3[i], filled: false, stroked: true, extruded: false,
                getLineColor: rgb(css("--ink"), 220), lineWidthMinPixels: 1.5, updateTriggers: { getLineColor: [isDark()] },
            }),
            new deck.H3HexagonLayer({
                id: "sel", data: [selected], getHexagon: (i) => C.h3[i], filled: false, stroked: true, extruded: false,
                getLineColor: rgb(css("--ink")), lineWidthMinPixels: 3.5, updateTriggers: { getLineColor: [isDark()] },
            }),
        ];
    }

    const hoverTip = d3.select(els.mapEl).append("div").attr("class", "tooltip").attr("hidden", true);
    function hover(info) {
        if (info.object == null) { hoverTip.attr("hidden", true); return; }
        const i = info.object;
        hoverTip.html(`<div class="title">${brgyName(i)}</div>${clusterBy[C[field()][i]].short}`).attr("hidden", null)
            .style("left", `${info.x + 14}px`).style("top", `${info.y + 10}px`);
    }

    function legendHTML() {
        return `<b>Wealth × ${metric.toUpperCase()}</b><div class="cats">${CLUSTERS.map((c) => `<i class="sw" style="background:var(${c.v})"></i><span>${c.key === "N/S" ? "Not significant" : `${c.key} · ${c.short.toLowerCase()}`}</span>`).join("")}</div>`;
    }

    // -- the selected cell and its permutation test ---------------------------------------------------
    function side() {
        const i = selected;
        const el = els.sideEl;
        el.replaceChildren();
        const zx = C.zx[i], zy = C[`z_${metric}`], nb = C.nb[i];
        const lag = nb.reduce((s, j) => s + zy[j], 0) / nb.length;
        const I = ((n - 1) / n) * zx * lag;
        const cl = clusterBy[C[field()][i]];
        const M = metric.toUpperCase();
        const mk = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
        const sd = (z) => `${Math.abs(z).toFixed(1)} std dev ${z < 0 ? "below" : "above"} average`;

        const h = mk("h4");
        h.textContent = brgyName(i);
        const sub = mk("p", "sub");
        const sw = mk("i", "sw");
        sw.style.background = `var(${cl.v})`;
        sub.append(sw, `${cl.key === "N/S" ? "Not significant" : `${cl.key} · ${cl.short}`} · ${fmtInt(C.pop[i])} residents`);

        // why this label: own wealth against the neighbours' greenery
        const why = mk("p", "side-sec", "Why this label");
        const tiles = mk("div", "tiles");
        for (const [t, z, extra] of [["Own wealth", zx, ""], [`Neighbours' ${M}`, lag, `across ${nb.length} neighbouring cells`]]) {
            const d = mk("div", "tile");
            d.append(mk("span", "t", t), mk("b", "", signed(z, 2)), mk("span", "n", sd(z)));
            if (extra) d.append(mk("span", "n muted", extra));
            tiles.appendChild(d);
        }
        const Ipy = C[`I_${metric}`][i];
        const iline = mk("p", "iline", `<span>Local Moran's <i>I</i><sub>i</sub></span><b>${num(Ipy, 2)}</b>`);
        const imean = mk("p", "hint", Ipy < 0
            ? "Negative: own wealth and neighbours' greenery point opposite ways."
            : "Positive: own wealth and neighbours' greenery point the same way.");

        // could it be chance? a fresh permutation test: neighbours drawn at random from the other cells
        const R = 999;
        const others = L.filter((j) => j !== i).map((j) => zy[j]);
        const sims = new Float64Array(R);
        const k = nb.length;
        const pick = new Float64Array(others.length);
        pick.set(others);
        for (let r = 0; r < R; r++) {
            let s = 0;
            for (let t = 0; t < k; t++) {  // partial Fisher–Yates: k draws without replacement
                const u = t + Math.floor(Math.random() * (pick.length - t));
                const tmp = pick[t]; pick[t] = pick[u]; pick[u] = tmp;
                s += pick[t];
            }
            sims[r] = ((n - 1) / n) * zx * (s / k);
        }
        // p-values exactly as esda.significance defines them
        const larger = sims.filter((v) => v >= I).length;
        const extreme = Math.min(larger, R - larger);
        const pctl = sims.filter((v) => v <= I).length / R;
        const pLow = Math.min(pctl, 1 - pctl);
        const lo = d3.quantile(sims, pLow), hi = d3.quantile(sims, 1 - pLow);  // linear interpolation, as numpy
        const pTwo = (sims.filter((v) => v <= lo).length + sims.filter((v) => v >= hi).length + 1) / (R + 1);

        const chance = mk("p", "side-sec", "Could it be chance?");
        const histWrap = mk("div");
        const cap = mk("p", "hint");
        cap.textContent = `Grey: ${fmtInt(R)} random sets of ${k} neighbours. Line: the real value. ${extreme === 0 ? "None" : fmtInt(extreme)} came out as extreme.`;
        const pt = mk("p", "iline", `<span>Two-sided p, this run</span><b>${pTwo.toFixed(3)}</b>`);
        const foot = mk("p", "hint", "The draw is random, so the p-value changes slightly each time a cell is opened.");
        el.append(h, sub, why, tiles, iline, imean, chance, histWrap, cap, pt, foot);
        miniHist(histWrap, sims, I);
    }

    function miniHist(el, sims, I) {
        const W = el.clientWidth || 260, H = 90;
        const lo = Math.min(d3.min(sims), I), hi = Math.max(d3.max(sims), I);
        const x = d3.scaleLinear().domain([lo, hi]).nice().range([14, W - 14]);
        const bins = d3.bin().domain(x.domain()).thresholds(30)(sims);
        const y = d3.scaleLinear().domain([0, d3.max(bins, (b) => b.length)]).range([H - 16, 4]);
        const svg = d3.select(el).append("svg").attr("class", "mini-hist").attr("viewBox", `0 0 ${W} ${H}`).attr("height", H);
        svg.selectAll("rect").data(bins).join("rect").attr("x", (b) => x(b.x0) + 0.5).attr("width", (b) => Math.max(0, x(b.x1) - x(b.x0) - 1))
            .attr("y", (b) => y(b.length)).attr("height", (b) => H - 16 - y(b.length)).attr("fill", css("--axis"));
        svg.append("line").attr("x1", x(I)).attr("x2", x(I)).attr("y1", 2).attr("y2", H - 16).attr("stroke", css("--ink")).attr("stroke-width", 2);
        svg.append("g").attr("transform", `translate(0,${H - 16})`).call(d3.axisBottom(x).ticks(4).tickSize(3).tickFormat((v) => num(v, 1))).call((a) => a.select(".domain").attr("stroke", css("--axis")));
    }

    // -- Moran scatter -----------------------------------------------------------------------
    function scatter() {
        const el = els.scatterEl;
        const { g, iw, ih } = frame(el, { height: 320, label: "Moran scatter" });
        const lagF = C[`lag_${metric}`], f = C[field()];
        const x = d3.scaleLinear().domain([-4, 3]).range([0, iw]);
        const y = d3.scaleLinear().domain([-2.5, 3.5]).range([ih, 0]);
        axes(g, x, y, iw, ih, { xTitle: "Own wealth (z)", yTitle: `Neighbours' ${metric.toUpperCase()} (z)`, yTicks: [-2, -1, 0, 1, 2, 3], xTicks: [-4, -3, -2, -1, 0, 1, 2, 3], xFormat: (v) => num(v, 0) });
        g.append("line").attr("class", "ref").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", ih);
        g.append("line").attr("class", "ref").attr("x1", 0).attr("x2", iw).attr("y1", y(0)).attr("y2", y(0));
        for (const [qx, qy, t] of [[2.6, 3.2, "HH"], [-3.6, 3.2, "LH"], [-3.6, -2.2, "LL"], [2.6, -2.2, "HL"]]) {
            g.append("text").attr("class", "quad").attr("x", x(qx)).attr("y", y(qy)).attr("text-anchor", "middle").text(t);
        }
        const col = Object.fromEntries(CLUSTERS.map((c) => [c.code, css(c.v)]));
        const order = [...L].sort((a, b) => (f[a] === 0) - (f[b] === 0)).reverse();  // significant on top
        g.append("g").selectAll("circle").data(order).join("circle").attr("class", "pt")
            .attr("cx", (i) => x(C.zx[i])).attr("cy", (i) => y(lagF[i])).attr("r", 2.6).attr("fill", (i) => col[f[i]]).attr("opacity", (i) => (f[i] === 0 ? 0.55 : 0.95));
        const slope = S.rq2[metric].moran_bv_i;  // global I_BV = slope of lag on own z
        g.append("line").attr("x1", x(-4)).attr("x2", x(3)).attr("y1", y(-4 * slope)).attr("y2", y(3 * slope)).attr("stroke", css("--ink")).attr("stroke-width", 2);
        const sl = g.append("text").attr("class", "label").attr("x", iw - 4).attr("y", y(2.7)).attr("text-anchor", "end").text("line: slope = global I");
        sl.append("tspan").attr("baseline-shift", "sub").attr("font-size", "0.75em").text("BV");
        sl.append("tspan").text(` = ${num(slope, 3)}`);
        const ring = g.append("circle").attr("r", 6).attr("fill", "none").attr("stroke", css("--ink")).attr("stroke-width", 2)
            .attr("cx", x(C.zx[selected])).attr("cy", y(lagF[selected]));
        const tip = tooltip(el);
        const del = d3.Delaunay.from(L, (i) => x(C.zx[i]), (i) => y(lagF[i]));
        g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent").style("cursor", "pointer")
            .on("mousemove", (e) => {
                const [mx, my] = d3.pointer(e);
                const i = L[del.find(mx, my)];
                tip.html(`<div class="title">${brgyName(i)}</div><div class="row">Own wealth (z)<b>${num(C.zx[i], 2)}</b></div><div class="row">Neighbours (z)<b>${num(lagF[i], 2)}</b></div><div class="extra">${clusterBy[f[i]].short}</div>`).attr("hidden", null);
                const [px, py] = d3.pointer(e, el);
                placeTip(tip, el, px, py);
            })
            .on("mouseleave", () => tip.attr("hidden", true))
            .on("click", (e) => { const [mx, my] = d3.pointer(e); select(L[del.find(mx, my)]); });
        return ring;
    }

    function table() {
        const f = C[field()];
        const tot = d3.sum(L, (i) => C.pop[i]);
        const t = els.tableEl;
        t.querySelectorAll("thead, tbody").forEach((x) => x.remove());
        const h = t.createTHead().insertRow();
        for (const [s, c] of [["Cluster", ""], ["Cells", "r"], ["Residents", "r"], ["Share", "r"]]) {
            const th = document.createElement("th"); th.scope = "col"; th.textContent = s; th.className = c; h.appendChild(th);
        }
        const tb = t.createTBody();
        for (const c of CLUSTERS) {
            const ids = L.filter((i) => f[i] === c.code);
            const pop = d3.sum(ids, (i) => C.pop[i]);
            const tr = tb.insertRow();
            const td = tr.insertCell();
            td.className = "name";
            td.innerHTML = `<span class="swatch" style="background:var(${c.v})"></span>`;
            td.append(c.key === "N/S" ? "Not significant" : `${c.key} · ${c.short.toLowerCase()}`);
            for (const v of [fmtInt(ids.length), fmtInt(pop), pct(pop / tot, 1)]) { const x = tr.insertCell(); x.className = "r"; x.textContent = v; }
        }
        const sig = L.filter((i) => f[i] !== 0).length;
        els.captionEl.innerHTML = `${sig} of ${n} cells are significant under ${RULE_TEXT[rule]}. Global I<sub>BV</sub> = ${num(S.rq2[metric].moran_bv_i, 3)} (p = ${S.rq2[metric].moran_bv_p_sim.toFixed(3)}).`;
    }

    let ring = null;
    function select(i) {
        selected = i;
        side();
        if (ring) ring.attr("cx", null);
        ring = scatter();
        if (m) m.setLayers(layers());
    }
    function refresh() {
        els.legendEl.innerHTML = legendHTML();
        if (m) m.setLayers(layers());
        side();
        ring = scatter();
        table();
    }
    els.metricEl.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        metric = b.dataset.m;
        els.metricEl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
        refresh();
    });
    els.ruleEl.addEventListener("change", () => { rule = els.ruleEl.value; refresh(); });
    document.addEventListener("themechange", () => setTimeout(refresh, 50));
    let w = window.innerWidth;
    window.addEventListener("resize", () => { if (window.innerWidth !== w) { w = window.innerWidth; ring = scatter(); } });
    refresh();
}
