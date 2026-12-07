// Section 5: concentration curves. The toy explainer computes everything live; the real
// curves are drawn in the browser from the cells, but every index quoted comes from Python.

import { css, frame, axes, tooltip, placeTip, legend, concentration, giniOf, signed, num, pct, fmtInt } from "./charts.js";

const COLORS = () => ({ ndvi: css("--ndvi"), gvi: css("--gvi") });

// -- the five-neighbourhood toy --------------------------------------------------------------

const PRESETS = {
    equal: [0.2, 0.2, 0.2, 0.2, 0.2],
    prorich: [0.08, 0.12, 0.16, 0.24, 0.32],
    propoor: [0.32, 0.24, 0.16, 0.12, 0.08],  // mirror of pro-rich: same Gini, opposite CI
};
const NAMES = ["Poorest", "Second", "Middle", "Fourth", "Richest"];

export function renderToy({ presetEl, orderEl, readEl, noteEl, chartEl, legendEl }) {
    // One picture on one x-axis: the five neighbourhoods as bars (drag a bar to set its greenery),
    // and below them their running total, the curve. Ordered by wealth it is the concentration
    // curve; ordered by greenery the same bars give the Lorenz curve, so the Gini and the CI
    // differ only in the ordering. Area above the diagonal is pro-poor, below is pro-rich.
    let g = [...PRESETS.propoor], order = "wealth", hover = -1, frozen = null;  // frozen: slot order held during a drag
    const MAX = 0.5, N = NAMES.length;
    const slotsOf = () => {
        if (frozen) return frozen;
        const idx = d3.range(N);
        return order === "wealth" ? idx : idx.sort((a, b) => g[a] - g[b] || a - b);
    };
    function setPreset(name) {
        presetEl.querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.preset === name)));
    }
    presetEl.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        // "Random" draws a new city on every click; the others are fixed
        g = b.dataset.preset === "random" ? d3.range(N).map(() => Math.round((0.02 + Math.random() * 0.43) * 100) / 100) : [...PRESETS[b.dataset.preset]];
        setPreset(b.dataset.preset);
        update(true);
    });
    orderEl.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        order = b.dataset.order;
        orderEl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
        update(true);
    });

    let S;  // the built scene, rebuilt on resize
    function build() {
        const narrow = (chartEl.clientWidth || 600) < 520;
        const barH = narrow ? 130 : 150, gap = 54, curveH = narrow ? 230 : 270;
        const { svg, g: root, iw } = frame(chartEl, { height: barH + gap + curveH + 58, m: { t: 18, r: 16, b: 58, l: 52 }, label: "Five neighbourhoods as bars, and their running total as a curve" });
        const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
        const yb = d3.scaleLinear().domain([0, MAX]).range([barH, 0]);
        const yc = d3.scaleLinear().domain([0, 1]).range([curveH, 0]);
        const top = root.append("g"), bot = root.append("g").attr("transform", `translate(0,${barH + gap})`);
        // bars panel
        top.append("g").attr("class", "grid").selectAll("line").data([0.25, 0.5]).join("line").attr("x1", 0).attr("x2", iw).attr("y1", (d) => yb(d) + 0.5).attr("y2", (d) => yb(d) + 0.5);
        top.append("g").call(d3.axisLeft(yb).tickValues([0, 0.25, 0.5]).tickFormat(d3.format(".2f")).tickSize(0).tickPadding(8)).call((a) => a.select(".domain").remove());
        top.append("line").attr("class", "toy-base").attr("x1", 0).attr("x2", iw).attr("y1", barH).attr("y2", barH);
        top.append("text").attr("class", "axis-title").attr("transform", `translate(-40,${barH / 2}) rotate(-90)`).attr("text-anchor", "middle").text("Greenery");
        // curve panel
        axesCurve(bot, x, yc, iw, curveH);
        const defs = svg.append("defs");
        const uid = Math.random().toString(36).slice(2, 8);
        defs.append("clipPath").attr("id", `above-${uid}`).append("path").attr("d", `M${x(0)},${yc(0)} L${x(1)},${yc(1)} L${x(0)},${yc(1)} Z`);
        defs.append("clipPath").attr("id", `below-${uid}`).append("path").attr("d", `M${x(0)},${yc(0)} L${x(1)},${yc(1)} L${x(1)},${yc(0)} Z`);
        const areaAbove = bot.append("path").attr("class", "toy-area pro-poor").attr("clip-path", `url(#above-${uid})`);
        const areaBelow = bot.append("path").attr("class", "toy-area pro-rich").attr("clip-path", `url(#below-${uid})`);
        bot.append("line").attr("class", "toy-equal").attr("x1", x(0)).attr("y1", yc(0)).attr("x2", x(1)).attr("y2", yc(1));
        const ghost = bot.append("path").attr("class", "toy-ghost");
        // key for the dashed curve, parked in the empty bottom-right corner
        const ghostKey = bot.append("g").attr("class", "halo").attr("transform", `translate(${x(1) - 8},${curveH - 10})`);
        const ghostLab = ghostKey.append("text").attr("class", "annot toy-ghost-lab").attr("text-anchor", "end");
        const ghostSw = ghostKey.append("line").attr("class", "toy-ghost").attr("y1", -4).attr("y2", -4);
        const segs = bot.append("g"), dots = bot.append("g"), shares = bot.append("g");
        const ciText = bot.append("g").attr("class", "halo").append("text").attr("class", "label").attr("x", 6).attr("y", 14);
        // bars: one group per neighbourhood; it slides to its slot
        const bars = top.append("g").selectAll("g.nb").data(d3.range(N)).join("g").attr("class", "nb").attr("tabindex", 0).attr("role", "slider")
            .attr("aria-valuemin", 0).attr("aria-valuemax", MAX).attr("aria-label", (k) => `Greenery of the ${NAMES[k].toLowerCase()} neighbourhood`);
        const bw = x(0.2) - 6;
        bars.append("rect").attr("class", "bar").attr("x", 3).attr("width", bw).attr("rx", 4);
        bars.append("rect").attr("class", "grip").attr("x", 3).attr("width", bw).attr("height", 10).attr("rx", 3);
        bars.append("text").attr("class", "val").attr("x", 3 + bw / 2).attr("text-anchor", "middle");
        bars.append("text").attr("class", "name").attr("x", 3 + bw / 2).attr("y", barH + 16).attr("text-anchor", "middle").text((k) => (narrow ? NAMES[k].slice(0, 4) : NAMES[k]));
        bars.append("rect").attr("class", "hit").attr("x", 0).attr("width", x(0.2)).attr("y", -12).attr("height", barH + 24).attr("fill", "transparent");
        const setVal = (k, v, animate = false) => { g[k] = Math.round(Math.max(0, Math.min(MAX, v)) * 100) / 100; setPreset(null); update(animate); };
        // Ordered by greenery, a drag would re-sort the bars under the cursor; hold the order
        // while dragging and let the bars slide into place on release.
        bars.call(d3.drag()
            .on("start", (e, k) => { frozen = slotsOf(); setVal(k, yb.invert(e.y)); })
            .on("drag", (e, k) => setVal(k, yb.invert(e.y)))
            .on("end", () => { frozen = null; update(true); }))
            .on("keydown", (e, k) => {
                const step = e.shiftKey ? 0.05 : 0.01;
                if (e.key === "ArrowUp" || e.key === "ArrowRight") { setVal(k, g[k] + step, true); e.preventDefault(); }
                if (e.key === "ArrowDown" || e.key === "ArrowLeft") { setVal(k, g[k] - step, true); e.preventDefault(); }
            })
            .on("pointerenter focus", (e, k) => { hover = k; update(false); })
            .on("pointerleave blur", () => { hover = -1; update(false); });
        S = { x, yb, yc, barH, curveH, bars, areaAbove, areaBelow, ghost, ghostLab, ghostSw, segs, dots, shares, ciText, bot };
    }

    function axesCurve(g0, x, y, iw, ih) {
        const t = [0, 0.2, 0.4, 0.6, 0.8, 1];
        g0.append("g").attr("class", "grid").selectAll("line").data(t).join("line").attr("x1", 0).attr("x2", iw).attr("y1", (d) => y(d) + 0.5).attr("y2", (d) => y(d) + 0.5);
        g0.append("g").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues(t).tickFormat(d3.format(".0%")).tickSizeOuter(0).tickPadding(8));
        g0.append("g").call(d3.axisLeft(y).tickValues(t).tickFormat(d3.format(".0%")).tickSize(0).tickPadding(8)).call((a) => a.select(".domain").remove());
        g0.append("text").attr("class", "axis-title toy-xtitle").attr("x", iw / 2).attr("y", ih + 40).attr("text-anchor", "middle");
        g0.append("text").attr("class", "axis-title").attr("transform", `translate(-40,${ih / 2}) rotate(-90)`).attr("text-anchor", "middle").text("Running share of greenery");
    }

    function curveFor(slots) {
        const tot = d3.sum(g) || 1;
        let c = 0;
        return [[0, 0], ...slots.map((k, j) => { c += g[k]; return [(j + 1) / N, c / tot]; })];
    }

    function update(animate) {
        const { x, yb, yc, bars, areaAbove, areaBelow, ghost, ghostLab, ghostSw, segs, dots, shares, ciText, bot } = S;
        const T = (sel) => (animate ? sel.transition().duration(450).ease(d3.easeCubicInOut) : sel);
        const slots = slotsOf(), slotOf = Object.fromEntries(slots.map((k, j) => [k, j]));
        const tot = d3.sum(g) || 1;
        // bars
        T(bars).attr("transform", (k) => `translate(${x(slotOf[k] / N)},0)`);
        bars.attr("aria-valuenow", (k) => g[k]).attr("aria-valuetext", (k) => `${g[k].toFixed(2)}, ${pct(g[k] / tot, 0)} of all greenery`)
            .classed("on", (k) => k === hover);
        bars.select(".bar").attr("y", (k) => yb(g[k])).attr("height", (k) => Math.max(0, S.barH - yb(g[k])));
        bars.select(".grip").attr("y", (k) => yb(g[k]) - 5);
        bars.select(".val").attr("y", (k) => yb(g[k]) - 10).text((k) => g[k].toFixed(2));
        // curve: segment j rises by the share of the bar in slot j
        const pts = curveFor(slots);
        const other = curveFor(order === "wealth" ? d3.range(N).sort((a, b) => g[a] - g[b] || a - b) : d3.range(N));
        const area = d3.area().x((d) => x(d[0])).y0((d) => yc(d[0])).y1((d) => yc(d[1]));
        T(areaAbove).attr("d", area(pts));
        T(areaBelow).attr("d", area(pts));
        T(ghost).attr("d", d3.line().x((d) => x(d[0])).y((d) => yc(d[1]))(other));
        ghostLab.text(order === "wealth" ? "Lorenz curve (sorted by greenery)" : "Concentration curve (sorted by wealth)");
        const tw = ghostLab.node().getComputedTextLength();
        ghostSw.attr("x1", -tw - 30).attr("x2", -tw - 8);
        const segData = slots.map((k, j) => ({ k, a: pts[j], b: pts[j + 1] }));
        T(segs.selectAll("line").data(segData, (d) => d.k).join("line").attr("class", "toy-seg").classed("on", (d) => d.k === hover))
            .attr("x1", (d) => x(d.a[0])).attr("y1", (d) => yc(d.a[1])).attr("x2", (d) => x(d.b[0])).attr("y2", (d) => yc(d.b[1]));
        T(dots.selectAll("circle").data(pts).join("circle").attr("class", "toy-dot").attr("r", 3.5)).attr("cx", (d) => x(d[0])).attr("cy", (d) => yc(d[1]));
        T(shares.selectAll("text").data(segData, (d) => d.k).join("text").attr("class", "annot toy-share").attr("text-anchor", "end").classed("on", (d) => d.k === hover))
            .attr("x", (d) => x((d.a[0] + d.b[0]) / 2) - 6).attr("y", (d) => yc((d.a[1] + d.b[1]) / 2) - 6)
            .text((d) => `+${Math.round((100 * g[d.k]) / tot)}%`);
        // indices
        const cells = g.map((v, k) => ({ g: Math.max(v, 1e-9), w: 1, rank: k }));
        const ci = concentration(cells).ci, G = giniOf(cells);
        ciText.text(order === "wealth" ? `Concentration index = ${signed(ci, 3)}` : `Gini = ${G.toFixed(3)}`);
        bot.select(".toy-xtitle").text(order === "wealth" ? "Share of people, poorest neighbourhood first" : "Share of people, least green neighbourhood first");
        legend(legendEl, [
            { color: css("--ndvi"), label: order === "wealth" ? "Concentration curve (ordered by wealth)" : "Lorenz curve (ordered by greenery)" },
            { color: css("--muted"), label: order === "wealth" ? "Lorenz curve, for comparison" : "Concentration curve, for comparison", dash: true },
            ...(order === "wealth"
                ? [{ color: css("--g3"), label: "Above the line: pro-poor", dot: true }, { color: css("--hl"), label: "Below: pro-rich", dot: true }]
                : [{ color: css("--muted"), label: "Shaded: all inequality (Gini = 2 × area)", dot: true }]),
        ]);
        areaAbove.classed("neutral", order !== "wealth");
        areaBelow.classed("neutral", order !== "wealth");
        readEl.innerHTML = "";
        for (const [lab, v, cls] of [
            ["Concentration index, by wealth", signed(ci, 3), order === "wealth" ? "active" : "dim"],
            ["Gini, by greenery", G.toFixed(3), order !== "wealth" ? "active" : "dim"],
            ["Inequality along wealth, |CI| / Gini", G > 1e-9 ? (Math.abs(ci) / G).toFixed(2) : "–", ""],
            ["Greenery held by the poorest 40%", pct((g[0] + g[1]) / tot, 0), ""],
        ]) {
            const d = document.createElement("div");
            d.className = `readout ${cls}`;
            d.innerHTML = "<b></b>";
            d.firstChild.textContent = v;
            d.append(lab);
            readEl.appendChild(d);
        }
        const same = Math.abs(Math.abs(ci) - G) < 0.005;
        const share = G > 1e-9 ? Math.abs(ci) / G : 0;
        let head, body;
        if (G < 0.005) {
            [head, body] = ["Equal.", "Every neighbourhood is equally green: both curves lie on the diagonal and both indices are 0."];
        } else if (order !== "wealth") {
            [head, body] = ["All of the inequality.", "Sorted by greenery, the curve can only sag below the line, so it measures how unequal greenery is, not who has it."];
        } else if (same) {
            [head, body] = ci < 0
                ? ["Steadily pro-poor.", "Greenery falls steadily from the poorest neighbourhood to the richest, so ranking by wealth is ranking by greenery in reverse. The concentration curve is the Lorenz curve reversed, bowing above the line by the same amount, and all of greenery's inequality runs along wealth (ratio 1.00)."]
                : ["Steadily pro-rich.", "Greenery rises steadily from the poorest neighbourhood to the richest, so ranking by wealth is ranking by greenery. The two curves coincide, and all of greenery's inequality runs along wealth (ratio 1.00)."];
        } else {
            const side = ci < 0 ? "pro-poor" : "pro-rich";
            head = Math.abs(ci) < 0.01 ? "No wealth gradient." : Math.abs(ci) < 0.05 ? `Slightly ${side}.` : `${side[0].toUpperCase()}${side.slice(1)}.`;
            body = `|CI| is below the Gini: greenery does not change steadily with wealth, so at some steps a richer neighbourhood is greener than a poorer one, or the reverse. Those reversals cancel out in the CI, leaving ${Math.round(100 * share)}% of greenery's inequality running along wealth.`;
        }
        noteEl.innerHTML = "<b></b> ";
        noteEl.firstChild.textContent = head;
        noteEl.append(body);
    }

    build();
    update(false);
    return { redraw: () => { build(); update(false); } };
}

// -- real curves -----------------------------------------------------------------------------

export function renderCurves(ctx, { areaEl, noteEl, chartEl, legendEl, qEl, qLegendEl }) {
    const { S, C, rows } = ctx;
    const brgys = [...S.rq1_barangays].sort((a, b) => a.name.localeCompare(b.name));
    const byCode = Object.fromEntries(S.rq1_barangays.map((b) => [b.code, b]));
    areaEl.replaceChildren();
    const o0 = document.createElement("option");
    o0.value = "city";
    o0.textContent = `${S.city.name} (all ${S.n_cells} cells)`;
    areaEl.appendChild(o0);
    for (const b of brgys) {
        const o = document.createElement("option");
        o.value = b.code;
        o.textContent = `${b.name} (${b.n_cells} cells)`;
        areaEl.appendChild(o);
    }
    let area = "city";

    function draw() {
        const sel = area === "city" ? rows : byCode[area].cells;  // a barangay's cells as in the reported CI
        const pub = area === "city" ? S.rq1.city : byCode[area];
        const Cc = COLORS();
        const curves = ["ndvi", "gvi"].map((m) => ({ m, ...concentration(sel.map((i) => ({ g: C[m][i], w: C.pop[i], rank: C.wealth[i] }))) }));
        legend(legendEl, [{ color: Cc.ndvi, label: `NDVI · CI ${signed(pub.ci_ndvi)}` }, { color: Cc.gvi, label: `GVI · CI ${signed(pub.ci_gvi)}` }, { color: css("--axis"), label: "Equality" }]);
        noteEl.textContent = area === "city" ? `${fmtInt(S.population)} residents` : `${fmtInt(pub.population)} residents in ${pub.n_cells} analysed cells`;
        const { g, iw, ih } = frame(chartEl, { height: 300, label: "Concentration curves" });
        const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
        const y = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
        axes(g, x, y, iw, ih, { xTitle: "Cumulative share of residents, poorest first", yTitle: "Cumulative share of exposure", xTicks: [0, 0.2, 0.4, 0.6, 0.8, 1], yTicks: [0, 0.2, 0.4, 0.6, 0.8, 1], xFormat: d3.format(".0%"), yFormat: d3.format(".0%") });
        g.append("line").attr("x1", x(0)).attr("y1", y(0)).attr("x2", x(1)).attr("y2", y(1)).attr("stroke", css("--axis")).attr("stroke-width", 1.5);
        for (const cv of curves) {
            const pts = cv.p.map((p, k) => [p, cv.c[k]]);
            g.append("path").datum(pts).attr("fill", Cc[cv.m]).attr("opacity", 0.1).attr("d", d3.area().x((d) => x(d[0])).y0((d) => y(d[0])).y1((d) => y(d[1])));
            g.append("path").datum(pts).attr("fill", "none").attr("stroke", Cc[cv.m]).attr("stroke-width", 2).attr("d", d3.line().x((d) => x(d[0])).y((d) => y(d[1])));
        }
        // read-off at 20 / 40 / 80 %
        const tip = tooltip(chartEl);
        const cross = g.append("line").attr("y1", 0).attr("y2", ih).attr("stroke", css("--axis")).attr("opacity", 0);
        g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
            .on("mousemove", (e) => {
                const [mx] = d3.pointer(e);
                const p = Math.max(0, Math.min(1, x.invert(mx)));
                cross.attr("x1", x(p)).attr("x2", x(p)).attr("opacity", 1);
                const at = (cv) => d3.scaleLinear().domain(cv.p).range(cv.c)(p);
                tip.html(`<div class="title">Poorest ${pct(p, 0)} of residents</div>` + curves.map((cv) => `<div class="row"><span><i class="key" style="background:${Cc[cv.m]}"></i>${cv.m.toUpperCase()} share</span><b>${pct(at(cv), 1)}</b></div>`).join("")).attr("hidden", null);
                const [px, py] = d3.pointer(e, chartEl);
                placeTip(tip, chartEl, px, py);
            })
            .on("mouseleave", () => { tip.attr("hidden", true); cross.attr("opacity", 0); });
    }

    // Cell values in each city-wide wealth quintile, for the selected area (city or one barangay).
    function quintileData() {
        const sel = area === "city" ? rows : byCode[area].cells;  // a barangay's cells as in the reported CI
        return [1, 2, 3, 4, 5].map((q) => {
            const r = sel.filter((i) => C.wq[i] === q);
            const w = d3.sum(r, (i) => C.pop[i]);
            const stats = (m) => {
                if (!r.length) return null;
                const v = r.map((i) => C[m][i]).sort(d3.ascending);
                const q1 = d3.quantileSorted(v, 0.25), med = d3.quantileSorted(v, 0.5), q3 = d3.quantileSorted(v, 0.75);
                const lo = q1 - 1.5 * (q3 - q1), hi = q3 + 1.5 * (q3 - q1);  // whiskers: furthest cell within 1.5 IQR
                return {
                    v, q1, med, q3,
                    wlo: d3.min(v.filter((x) => x >= lo)), whi: d3.max(v.filter((x) => x <= hi)),
                    out: v.filter((x) => x < lo || x > hi),
                    popw: d3.sum(r, (i) => C[m][i] * C.pop[i]) / w,
                };
            };
            return { q, n: r.length, ndvi: stats("ndvi"), gvi: stats("gvi") };
        });
    }

    function drawQuintiles() {
        const Cc = COLORS();
        legend(qLegendEl, [{ color: Cc.ndvi, label: "NDVI", dot: true }, { color: Cc.gvi, label: "GVI", dot: true }, { color: css("--ink"), label: "population-weighted mean", dot: true }]);
        const q = quintileData();
        const { g, iw, ih } = frame(qEl, { height: 300, label: "Greenery of cells by wealth quintile, box plots" });
        const x0 = d3.scaleBand().domain(q.map((d) => `Q${d.q}`)).range([0, iw]).padding(0.16);
        const x1 = d3.scaleBand().domain(["ndvi", "gvi"]).range([0, x0.bandwidth()]).padding(0.14);
        const all = q.flatMap((d) => (d.n ? [...d.ndvi.v, ...d.gvi.v] : []));
        const y = d3.scaleLinear().domain([Math.min(0, d3.min(all) ?? 0), Math.max(0.2, d3.max(all) ?? 0.2)]).nice().range([ih, 0]);
        axes(g, x0, y, iw, ih, { xTitle: "City-wide wealth quintile of cells (Q1 poorest)", yTitle: "Cell value", yTicks: 5 });
        const has = q.filter((d) => d.n > 0);
        const bw = x1.bandwidth();
        for (const m of ["ndvi", "gvi"]) {
            const box = g.selectAll(`g.box-${m}`).data(has).join("g").attr("class", `box-${m}`)
                .attr("transform", (d) => `translate(${x0(`Q${d.q}`) + x1(m)},0)`);
            const few = (d) => d.n < 5;  // too few cells for a box: show the cells themselves
            const bx = box.filter((d) => !few(d));
            bx.append("line").attr("x1", bw / 2).attr("x2", bw / 2).attr("y1", (d) => y(d[m].wlo)).attr("y2", (d) => y(d[m].whi)).attr("stroke", Cc[m]).attr("stroke-width", 1.2);
            for (const k of ["wlo", "whi"]) bx.append("line").attr("x1", bw * 0.25).attr("x2", bw * 0.75).attr("y1", (d) => y(d[m][k])).attr("y2", (d) => y(d[m][k])).attr("stroke", Cc[m]).attr("stroke-width", 1.2);
            bx.append("rect").attr("width", bw).attr("y", (d) => y(d[m].q3)).attr("height", (d) => Math.max(1, y(d[m].q1) - y(d[m].q3)))
                .attr("rx", 2).attr("fill", Cc[m]).attr("fill-opacity", 0.35).attr("stroke", Cc[m]).attr("stroke-width", 1.2);
            bx.append("line").attr("x1", 0).attr("x2", bw).attr("y1", (d) => y(d[m].med)).attr("y2", (d) => y(d[m].med)).attr("stroke", Cc[m]).attr("stroke-width", 2.5);
            bx.selectAll("circle.out").data((d) => d[m].out).join("circle").attr("class", "out").attr("cx", bw / 2).attr("cy", (v) => y(v)).attr("r", 1.8)
                .attr("fill", "none").attr("stroke", Cc[m]).attr("stroke-opacity", 0.6);
            box.filter(few).selectAll("circle.pt").data((d) => d[m].v).join("circle").attr("class", "pt").attr("cx", bw / 2).attr("cy", (v) => y(v)).attr("r", 2.6)
                .attr("fill", Cc[m]).attr("fill-opacity", 0.7);
            box.append("circle").attr("cx", bw / 2).attr("cy", (d) => y(d[m].popw)).attr("r", 3).attr("fill", css("--surface")).attr("stroke", css("--ink")).attr("stroke-width", 1.4);
            box.selectAll("circle.pt").raise();  // a lone cell sits on its own mean: keep the cell visible
        }
        g.selectAll("text.none").data(q.filter((d) => d.n === 0)).join("text").attr("class", "none").attr("text-anchor", "middle")
            .attr("x", (d) => x0(`Q${d.q}`) + x0.bandwidth() / 2).attr("y", ih - 8).text("no cells");
        const tip = tooltip(qEl);
        const f3 = (v) => v.toFixed(3);
        g.selectAll("rect.hit").data(q).join("rect").attr("class", "hit").attr("x", (d) => x0(`Q${d.q}`)).attr("width", x0.bandwidth())
            .attr("y", 0).attr("height", ih).attr("fill", "transparent")
            .on("mousemove", (e, d) => {
                tip.html(`<div class="title">Q${d.q} · ${d.n} cell${d.n === 1 ? "" : "s"}</div>` + (d.n
                    ? ["ndvi", "gvi"].map((m) => `<div class="row"><span><i class="key" style="background:${Cc[m]}"></i>${m.toUpperCase()} median</span><b>${f3(d[m].med)}</b></div>`
                        + `<div class="row"><span>middle half</span><b>${f3(d[m].q1)}–${f3(d[m].q3)}</b></div>`
                        + `<div class="row"><span>population-weighted mean</span><b>${f3(d[m].popw)}</b></div>`).join("")
                    : `<div class="extra">None of this area's analysed cells fall in this fifth.</div>`)).attr("hidden", null);
                const [px, py] = d3.pointer(e, qEl);
                placeTip(tip, qEl, px, py);
            })
            .on("mouseleave", () => tip.attr("hidden", true));
    }

    areaEl.addEventListener("change", () => { area = areaEl.value; draw(); drawQuintiles(); });
    const redraw = () => { draw(); drawQuintiles(); };
    redraw();
    window.addEventListener("resize", debounce(redraw));
    document.addEventListener("themechange", redraw);
    return {
        select(code) {
            area = code;
            areaEl.value = code;
            draw();
            drawQuintiles();
            areaEl.closest(".panel").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
        },
    };
}

// -- barangay strip ----------------------------------------------------------------------------

export function renderBarangays(ctx, { chartEl, legendEl, sortEl, onPick }) {
    const { S } = ctx;
    let sortBy = "gvi";
    function draw() {
        const Cc = COLORS();
        legend(legendEl, [{ color: Cc.ndvi, label: "NDVI index", dot: true }, { color: Cc.gvi, label: "GVI index", dot: true }]);
        const data = [...S.rq1_barangays].sort((a, b) => (sortBy === "pop" ? b.population - a.population : a[`ci_${sortBy}`] - b[`ci_${sortBy}`]));
        const { g, iw, ih } = frame(chartEl, { height: 300, m: { t: 14, r: 12, b: 34, l: 52 }, label: "Concentration index by barangay" });
        const x = d3.scaleBand().domain(data.map((d) => d.code)).range([0, iw]).padding(0.2);
        const y = d3.scaleLinear().domain([-0.3, 0.25]).range([ih, 0]);
        g.append("g").attr("class", "grid").selectAll("line").data([-0.3, -0.2, -0.1, 0.1, 0.2]).join("line")
            .attr("x1", 0).attr("x2", iw).attr("y1", (d) => y(d) + 0.5).attr("y2", (d) => y(d) + 0.5);
        g.append("g").call(d3.axisLeft(y).tickValues([-0.3, -0.2, -0.1, 0, 0.1, 0.2]).tickFormat((v) => signed(v, 1).replace("+0.0", "0").replace("−0.0", "0")).tickSize(0).tickPadding(8)).call((a) => a.select(".domain").remove());
        g.append("text").attr("class", "axis-title").attr("transform", `translate(-40,${ih / 2}) rotate(-90)`).attr("text-anchor", "middle").text("Concentration index");
        g.append("line").attr("x1", 0).attr("x2", iw).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", css("--ink-2"));
        g.append("text").attr("class", "ref-label").attr("x", 6).attr("y", y(0.22)).text("↑ pro-rich: greener in the richer part");
        g.append("text").attr("class", "ref-label").attr("x", iw - 6).attr("y", y(-0.27)).attr("text-anchor", "end").text("↓ pro-poor: greener in the poorer part");
        g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 24).attr("text-anchor", "middle")
            .text(`${data.length} barangays, sorted by ${sortBy === "pop" ? "population" : `${sortBy.toUpperCase()} index`} · click for its curve`);
        const cols = g.selectAll("g.c").data(data).join("g").attr("class", "c").attr("transform", (d) => `translate(${x(d.code) + x.bandwidth() / 2},0)`);
        cols.append("line").attr("y1", (d) => y(d.ci_ndvi)).attr("y2", (d) => y(d.ci_gvi)).attr("stroke", css("--axis"));
        cols.append("circle").attr("cy", (d) => y(d.ci_ndvi)).attr("r", 3).attr("fill", Cc.ndvi);
        cols.append("circle").attr("cy", (d) => y(d.ci_gvi)).attr("r", 3).attr("fill", Cc.gvi);
        const tip = tooltip(chartEl);
        cols.append("rect").attr("x", -x.step() / 2).attr("width", x.step()).attr("y", 0).attr("height", ih).attr("fill", "transparent").style("cursor", "pointer")
            .attr("tabindex", 0).attr("role", "button").attr("aria-label", (d) => `${d.name}: NDVI index ${signed(d.ci_ndvi)}, GVI index ${signed(d.ci_gvi)}`)
            .on("mousemove", (e, d) => {
                tip.html(`<div class="title">${d.name}</div><div class="row">NDVI index<b>${signed(d.ci_ndvi)}</b></div><div class="row">GVI index<b>${signed(d.ci_gvi)}</b></div><div class="extra">${d.n_cells} cells · ${fmtInt(d.population)} residents</div>`).attr("hidden", null);
                const [px, py] = d3.pointer(e, chartEl);
                placeTip(tip, chartEl, px, py);
            })
            .on("mouseleave", () => tip.attr("hidden", true))
            .on("click", (_, d) => onPick(d.code))
            .on("keydown", (e, d) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(d.code); } });
    }
    sortEl.addEventListener("click", (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        sortBy = b.dataset.sort;
        sortEl.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
        draw();
    });
    draw();
    window.addEventListener("resize", debounce(draw));
    document.addEventListener("themechange", draw);
}

// -- robustness table ---------------------------------------------------------------------------

export function renderRobustness(S, table) {
    const r = S.robustness, c = S.rq1.city;
    const rs = Object.fromEntries(r.rank_sensitivity.map((x) => [x.rank_by, x]));
    const iv = (b) => `${num(b.lo)} to ${num(b.hi)}`;
    const rowsT = [
        ["Main analysis: trapezoid rule, wealth proxy ranking", num(c.ci_ndvi, 4), num(c.ci_gvi, 4)],
        ["Covariance form (should match exactly)", num(r.ci_covariance.ndvi, 4), num(r.ci_covariance.gvi, 4)],
        ["95% interval, resampling cells (2,000 draws)", iv(r.bootstrap_cells.ndvi), iv(r.bootstrap_cells.gvi)],
        ["95% interval, resampling barangays (2,000 draws)", iv(r.bootstrap_barangays.ndvi), iv(r.bootstrap_barangays.gvi)],
        ["Ranked by night-time lights only", num(rs.ntl_log.ndvi), num(rs.ntl_log.gvi)],
        ["Ranked by building density only", num(rs.building_density.ndvi), num(rs.building_density.gvi)],
        ["Erreygers corrected index (bounds −1…1 and 0…1)", num(r.erreygers.ndvi), num(r.erreygers.gvi)],
        ["Gini of greenery across residents (ceiling on |CI|)", r.gini.ndvi.toFixed(3), r.gini.gvi.toFixed(3)],
    ];
    table.querySelectorAll("thead, tbody").forEach((n) => n.remove());
    const h = table.createTHead().insertRow();
    for (const [t, cl] of [["", ""], ["NDVI", "r"], ["GVI", "r"]]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = t;
        th.className = cl;
        h.appendChild(th);
    }
    const tb = table.createTBody();
    for (const [lab, a, b] of rowsT) {
        const tr = tb.insertRow();
        tr.insertCell().textContent = lab;
        for (const v of [a, b]) { const td = tr.insertCell(); td.className = "r"; td.textContent = v; }
    }
}

function debounce(fn, ms = 140) {
    let t = null, w = window.innerWidth;
    return () => {
        if (window.innerWidth === w) return;
        w = window.innerWidth;
        clearTimeout(t);
        t = setTimeout(fn, ms);
    };
}
