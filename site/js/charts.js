// Shared helpers. The browser only draws: every value comes from data/*.json,
// written by scripts/18_export_site.py. Same anatomy as the other showcase pages:
// hairline grid, 2px lines, ringed markers, one tooltip per chart.

export const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
export const MINUS = "−";
export const signed = (v, d = 3) => (v < 0 ? MINUS : v > 0 ? "+" : "") + Math.abs(v).toFixed(d);
export const num = (v, d = 3) => (v < 0 ? MINUS : "") + Math.abs(v).toFixed(d);
export const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
export const fmtInt = (v) => Math.round(v).toLocaleString("en-US");

// Redraw on resize and theme change (colours are read from CSS at draw time).
const redraws = [];
export function onRedraw(fn) {
    if (typeof fn !== "function") return;
    redraws.push(fn);
    fn();
}
let pending = null;
let lastW = window.innerWidth;
window.addEventListener("resize", () => {
    if (window.innerWidth === lastW) return;  // mobile URL-bar height changes: no redraw
    lastW = window.innerWidth;
    clearTimeout(pending);
    pending = setTimeout(() => redraws.forEach((f) => f()), 120);
});
document.addEventListener("themechange", () => redraws.forEach((f) => f()));

let measurer = null;
export function textWidth(t, size = 12) {
    measurer = measurer || document.createElement("canvas").getContext("2d");
    measurer.font = `${size}px ${css("--sans") || "system-ui"}`;
    return measurer.measureText(t).width;
}

export function tooltip(el) {
    return d3.select(el).selectAll(":scope > .tooltip").data([0]).join("div").attr("class", "tooltip").attr("hidden", true);
}

export function placeTip(tip, el, x, y) {
    const node = tip.node();
    const W = el.clientWidth;
    const w = node.offsetWidth || 160;
    const left = x + 14 + w > W ? Math.max(0, x - 14 - w) : x + 14;
    tip.style("left", `${left}px`).style("top", `${Math.max(0, y - 10)}px`);
}

// -- colours -----------------------------------------------------------------------------

export function rgb(c, a = 255) {
    const k = d3.color(c).rgb();
    return [Math.round(k.r), Math.round(k.g), Math.round(k.b), a];
}

// Greenery ramp: the same stops as the 20 m NDVI image (summary.ndvi_image.ramp)
export function greenRamp(stops, domain) {
    const [lo, hi] = domain;
    const xs = stops.map(([s]) => s), cs = stops.map(([, c]) => c);
    const s0 = xs[0], s1 = xs.at(-1);
    const inner = d3.scaleLinear().domain(xs).range(cs).interpolate(d3.interpolateRgb).clamp(true);
    return (v) => inner(s0 + ((v - lo) / (hi - lo)) * (s1 - s0));
}

export function seqRamp(colors, domain) {
    const xs = colors.map((_, i) => domain[0] + (i / (colors.length - 1)) * (domain[1] - domain[0]));
    return d3.scaleLinear().domain(xs).range(colors).interpolate(d3.interpolateRgb).clamp(true);
}

export const wealthColors = () => ["--w0", "--w1", "--w2", "--w3", "--w4", "--w5"].map(css);  // night-lights yellows

export const CLUSTERS = [
    { code: 1, key: "HH", label: "HH · high wealth, high neighbour greenery", short: "Wealthier, green surroundings", v: "--hh" },
    { code: 3, key: "LL", label: "LL · low wealth, low neighbour greenery", short: "Poorer, little greenery around", v: "--ll" },
    { code: 2, key: "LH", label: "LH · low wealth, high neighbour greenery", short: "Poorer, green surroundings", v: "--lh" },
    { code: 4, key: "HL", label: "HL · high wealth, low neighbour greenery", short: "Wealthier, little greenery around", v: "--hl" },
    { code: 0, key: "N/S", label: "Not significant", short: "Not significant", v: "--ns" },
];
export const clusterBy = Object.fromEntries(CLUSTERS.map((c) => [c.code, c]));

// -- a legend row of swatches -------------------------------------------------------------

export function legend(el, items) {
    el.replaceChildren();
    for (const it of items) {
        const s = document.createElement("span");
        const k = document.createElement("i");
        k.className = it.dot ? "dot" : "line";
        k.style.background = it.color;
        if (it.dash) { k.style.width = "22px"; k.style.background = `repeating-linear-gradient(90deg, ${it.color} 0 5px, transparent 5px 8px)`; }
        s.append(k, it.label);
        el.appendChild(s);
    }
}

// -- axes boilerplate ----------------------------------------------------------------------

export function frame(el, { height = 300, m = { t: 14, r: 16, b: 46, l: 52 }, label = "" } = {}) {
    const W = el.clientWidth || 600;
    const svg = d3.select(el).selectAll("svg").data([0]).join("svg").attr("viewBox", `0 0 ${W} ${height}`).attr("height", height);
    svg.selectAll("*").remove();
    if (label) svg.attr("role", "img").attr("aria-label", label);
    const iw = W - m.l - m.r, ih = height - m.t - m.b;
    const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
    return { svg, g, W, iw, ih, m, narrow: W < 520 };
}

export function axes(g, x, y, iw, ih, { xTitle, yTitle, xTicks, yTicks = 5, xFormat, yFormat, ml = 52, grid = true } = {}) {
    const yt = Array.isArray(yTicks) ? yTicks : y.ticks(yTicks);
    if (grid) g.append("g").attr("class", "grid").selectAll("line").data(yt).join("line")
        .attr("x1", 0).attr("x2", iw).attr("y1", (d) => y(d) + 0.5).attr("y2", (d) => y(d) + 0.5);
    const xa = d3.axisBottom(x).tickSizeOuter(0).tickPadding(8);
    if (Array.isArray(xTicks)) xa.tickValues(xTicks); else if (xTicks) xa.ticks(xTicks);
    if (xFormat) xa.tickFormat(xFormat);
    g.append("g").attr("transform", `translate(0,${ih})`).call(xa);
    g.append("g").call(d3.axisLeft(y).tickValues(yt).tickFormat(yFormat || d3.format("~g")).tickSize(0).tickPadding(8))
        .call((a) => a.select(".domain").remove());
    if (xTitle) g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 40).attr("text-anchor", "middle").text(xTitle);
    if (yTitle) g.append("text").attr("class", "axis-title").attr("transform", `translate(${-ml + 12},${ih / 2}) rotate(-90)`)
        .attr("text-anchor", "middle").text(yTitle);
}

// -- concentration curve maths (display only: the reported values come from Python) -----------

// cells: [{g, w, rank}] -> {p: [...], c: [...], ci}
export function concentration(cells) {
    const d = [...cells].sort((a, b) => a.rank - b.rank);
    const W = d3.sum(d, (x) => x.w), E = d3.sum(d, (x) => x.g * x.w);
    const p = [0], c = [0];
    let cw = 0, ce = 0;
    for (const x of d) { cw += x.w; ce += x.g * x.w; p.push(cw / W); c.push(ce / E); }
    let auc = 0;
    for (let i = 1; i < p.length; i++) auc += (p[i] - p[i - 1]) * (c[i] + c[i - 1]) / 2;
    return { p, c, ci: 1 - 2 * auc };
}

export function giniOf(cells) {
    return concentration(cells.map((x) => ({ ...x, rank: x.g }))).ci;
}
