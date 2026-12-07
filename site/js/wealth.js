// Section 4: the two wealth inputs, standardised, with the first principal component.

import { css, frame, axes, tooltip, placeTip, seqRamp, wealthColors, num } from "./charts.js";

export function renderPCA(ctx, el) {
    const { C, rows, bounds } = ctx;
    const zs = (arr) => {
        const v = rows.map((i) => arr[i]);
        const m = d3.mean(v), sd = Math.sqrt(d3.mean(v, (x) => (x - m) ** 2));  // population sd, as scipy
        return v.map((x) => (x - m) / sd);
    };
    const zx = zs(C.ntl), zy = zs(C.bd);
    const pts = rows.map((i, k) => ({ i, x: zx[k], y: zy[k], w: C.wealth[i] }));
    const { g, iw, ih, narrow } = frame(el, { height: narrow0(el) ? 300 : 360, m: { t: 12, r: 16, b: 46, l: 52 }, label: "Standardised night lights against building density" });
    const lim = 3.8;
    const x = d3.scaleLinear().domain([-lim, lim]).range([0, iw]);
    const y = d3.scaleLinear().domain([-lim, lim]).range([ih, 0]);
    axes(g, x, y, iw, ih, { xTitle: "Night-time lights (z)", yTitle: "Building density (z)", xTicks: narrow ? 5 : 8, yTicks: [-3, -2, -1, 0, 1, 2, 3] });
    const col = seqRamp(wealthColors(), [-2.5, 2.5]);
    g.append("line").attr("class", "ref faint").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", ih);
    g.append("line").attr("class", "ref faint").attr("x1", 0).attr("x2", iw).attr("y1", y(0)).attr("y2", y(0));
    g.append("g").selectAll("circle").data(pts).join("circle").attr("class", "pt")
        .attr("cx", (d) => x(d.x)).attr("cy", (d) => y(d.y)).attr("r", 2.6).attr("fill", (d) => col(d.w)).attr("opacity", 0.9)
        .style("stroke", "#000").style("stroke-opacity", 0.6).style("stroke-width", 0.6);  // thin black ring keeps the palest yellows visible (inline: beats the shared .pt rule)
    // PC1 along (1, 1), PC2 along (1, -1)
    g.append("line").attr("x1", x(-lim)).attr("y1", y(-lim)).attr("x2", x(lim)).attr("y2", y(lim)).attr("stroke", css("--ink")).attr("stroke-width", 2);
    g.append("line").attr("x1", x(-lim)).attr("y1", y(lim)).attr("x2", x(lim)).attr("y2", y(-lim)).attr("stroke", css("--muted")).attr("stroke-dasharray", "4 4");
    // labels go on top of everything (SVG draws in document order) with a page-coloured halo
    const labels = g.append("g").attr("class", "halo");
    labels.append("text").attr("class", "label").attr("x", x(2.4) + 6).attr("y", y(2.4)).attr("dy", "0.3em").text("PC1: wealth proxy");
    labels.append("text").attr("class", "annot").attr("x", x(2.4) + 6).attr("y", y(-2.4)).attr("dy", "0.3em").text("PC2");
    labels.append("text").attr("class", "annot").attr("x", x(-lim) + 4).attr("y", y(lim) + 12).text("denser, dimmer");
    labels.append("text").attr("class", "annot").attr("x", x(lim) - 4).attr("y", y(-lim) - 6).attr("text-anchor", "end").text("brighter, less built-up");

    const tip = tooltip(el);
    const ring = g.append("circle").attr("r", 6).attr("fill", "none").attr("stroke", css("--ink")).attr("stroke-width", 1.5).attr("opacity", 0);
    const delaunay = d3.Delaunay.from(pts, (d) => x(d.x), (d) => y(d.y));
    g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
        .on("mousemove", (e) => {
            const [mx, my] = d3.pointer(e);
            const d = pts[delaunay.find(mx, my)];
            ring.attr("cx", x(d.x)).attr("cy", y(d.y)).attr("opacity", 1);
            const name = bounds && C.brgy[d.i] >= 0 ? bounds.barangays[C.brgy[d.i]].name : "";
            tip.html(`<div class="title">${name}</div><div class="row">Night lights (z)<b>${num(d.x, 2)}</b></div><div class="row">Building density (z)<b>${num(d.y, 2)}</b></div><div class="row">Wealth proxy<b>${num(d.w, 2)}</b></div><div class="extra">= (${num(d.x, 2)} + ${num(d.y, 2)}) / √2</div>`)
                .attr("hidden", null);
            const [px, py] = d3.pointer(e, el);
            placeTip(tip, el, px, py);
        })
        .on("mouseleave", () => { tip.attr("hidden", true); ring.attr("opacity", 0); });
    labels.raise();  // above the hover ring too
    labels.attr("pointer-events", "none");
}

const narrow0 = (el) => (el.clientWidth || 600) < 520;
