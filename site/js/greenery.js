// Section 3: capture years, the model comparison, and the IoU / Dice playground.

import { css, frame, axes, fmtInt, pct, signed } from "./charts.js";

export function renderYears(S, el) {
    const by = S.svi.views_by_capture_year;
    const data = Object.entries(by).map(([y, n]) => ({ y: +y, n }));
    const { g, iw, ih } = frame(el, { height: 220, m: { t: 18, r: 12, b: 34, l: 52 }, label: "Street-level images by capture year" });
    const x = d3.scaleBand().domain(data.map((d) => d.y)).range([0, iw]).padding(0.25);
    const y = d3.scaleLinear().domain([0, d3.max(data, (d) => d.n)]).nice().range([ih, 0]);
    axes(g, x, y, iw, ih, { yTicks: 4, yFormat: d3.format("~s") });
    g.selectAll("rect.b").data(data).join("rect").attr("class", "b")
        .attr("x", (d) => x(d.y)).attr("width", x.bandwidth()).attr("y", (d) => y(d.n)).attr("height", (d) => ih - y(d.n))
        .attr("rx", 2).attr("fill", (d) => (d.y === S.config.ndvi_year ? css("--gvi") : css("--axis")));
    g.selectAll("text.v").data(data).join("text").attr("class", "annot").attr("text-anchor", "middle")
        .attr("x", (d) => x(d.y) + x.bandwidth() / 2).attr("y", (d) => y(d.n) - 5).text((d) => (d.n >= 500 ? fmtInt(d.n) : ""));
}

const MODEL_LABEL = {
    deeplabv3_mobilenetv3: ["DeepLabV3 + MobileNetV3", "deep network", "#ref-7"],
    fcn_resnet50: ["FCN + ResNet-50", "deep network", null],
    linear_svm: ["Linear SVM", "pixel colours (RGB, HSV, excess green)", null],
    otsu: ["Otsu threshold", "saturation channel", null],
};

export function renderModels(S, table) {
    const models = Object.entries(S.segmentation);
    const best = (k) => d3.max(models, ([, m]) => k(m));
    const cols = [
        ["mIoU", (m) => m.test.miou],
        ["Dice", (m) => m.test.dice],
        ["IoU, vegetation", (m) => m.test.iou_per_class[1]],
        ["Precision", (m) => m.test.precision],
        ["Recall", (m) => m.test.recall],
    ];
    table.querySelectorAll("thead, tbody").forEach((n) => n.remove());
    const head = table.createTHead().insertRow();
    for (const [t, r] of [["Method", 0], ["Uses", 0], ...cols.map(([t]) => [t, 1])]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = t;
        if (r) th.className = "r";
        head.appendChild(th);
    }
    const tb = table.createTBody();
    for (const [name, m] of models) {
        const [label, uses, ref] = MODEL_LABEL[name] ?? [name, m.family, null];
        const tr = tb.insertRow();
        const td = tr.insertCell();
        td.className = "name";
        td.textContent = label;
        if (ref) {
            const a = document.createElement("a");
            a.className = "cite";
            a.href = ref;
            a.textContent = ` [${ref.split("-")[1]}]`;
            td.appendChild(a);
        }
        tr.insertCell().textContent = uses;
        for (const [t, f] of cols) {
            const c = tr.insertCell();
            c.className = "r";
            const v = f(m);
            if (t === "IoU, vegetation") {
                const bar = document.createElement("span");
                bar.className = "bar";
                bar.style.width = `${Math.round(v * 60)}px`;
                bar.style.background = css("--gvi");
                bar.style.opacity = "0.8";
                c.append(bar);
            }
            const s = document.createElement(v === best(f) ? "b" : "span");
            s.textContent = (100 * v).toFixed(2);
            c.append(s);
        }
    }
}

// -- IoU / Dice playground ---------------------------------------------------------------

export function renderSegPlay({ svgEl, readEl, noteEl }) {
    const W = 320, H = 240, step = 2;
    // "label": a tree crown made of three discs
    const crown = [{ x: 150, y: 110, r: 52 }, { x: 196, y: 128, r: 40 }, { x: 118, y: 142, r: 34 }];
    const inCrown = (x, y) => crown.some((c) => (x - c.x) ** 2 + (y - c.y) ** 2 <= c.r * c.r);
    const pred = { x: 182, y: 104, r: 62 };
    const svg = d3.select(svgEl);
    svg.selectAll("*").remove();
    svg.append("g").selectAll("circle").data(crown).join("circle").attr("class", "truth").attr("cx", (d) => d.x).attr("cy", (d) => d.y).attr("r", (d) => d.r);
    const pf = svg.append("circle").attr("class", "pred-fill");
    const pc = svg.append("circle").attr("class", "pred");
    const hd = svg.append("circle").attr("class", "handle").attr("r", 6).attr("tabindex", 0).attr("aria-label", "Resize the prediction");
    svg.append("text").attr("x", 8).attr("y", H - 8).attr("fill", "var(--muted)").attr("font-size", 11).text("Image: 320 × 240 pixels");

    function draw() {
        pf.attr("cx", pred.x).attr("cy", pred.y).attr("r", pred.r);
        pc.attr("cx", pred.x).attr("cy", pred.y).attr("r", pred.r);
        hd.attr("cx", pred.x + pred.r).attr("cy", pred.y);
        let tp = 0, fp = 0, fn = 0, tn = 0;
        for (let x = 0; x < W; x += step) for (let y = 0; y < H; y += step) {
            const t = inCrown(x + 1, y + 1), p = (x + 1 - pred.x) ** 2 + (y + 1 - pred.y) ** 2 <= pred.r ** 2;
            if (t && p) tp++; else if (p) fp++; else if (t) fn++; else tn++;
        }
        const iouV = tp / (tp + fp + fn), iouB = tn / (tn + fp + fn);
        const dice = (2 * tp) / (2 * tp + fp + fn);
        const n = tp + fp + fn + tn;
        const gviT = (tp + fn) / n, gviP = (tp + fp) / n;
        readEl.innerHTML = "";
        for (const [lab, v] of [["IoU, vegetation", pct(iouV, 1)], ["Dice, vegetation", pct(dice, 1)], ["mIoU (two classes)", pct((iouV + iouB) / 2, 1)],
            ["GVI from the label", pct(gviT, 1)], ["GVI from the prediction", pct(gviP, 1)], ["GVI error", `${signed((gviP - gviT) * 100, 1)} pts`]]) {
            const d = document.createElement("div");
            d.className = "readout";
            d.innerHTML = `<b></b>`;
            d.firstChild.textContent = v;
            d.append(lab);
            readEl.appendChild(d);
        }
        noteEl.textContent = Math.abs(gviP - gviT) < 0.02 && iouV < 0.7
            ? "The overlap is poor, yet the GVI is almost right: the index only counts green pixels, not where they are. Overlap scores are the stricter test."
            : "mIoU stays high even for a poor vegetation mask, because the background class is large and easy. The vegetation IoU is the honest number.";
    }

    const clampP = () => {
        pred.r = Math.max(10, Math.min(110, pred.r));
        pred.x = Math.max(0, Math.min(W, pred.x));
        pred.y = Math.max(0, Math.min(H, pred.y));
    };
    const pt = (e) => {
        const r = svgEl.getBoundingClientRect();
        return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
    };
    let mode = null, off = [0, 0];
    svgEl.addEventListener("pointerdown", (e) => {
        const [x, y] = pt(e);
        const dh = Math.hypot(x - (pred.x + pred.r), y - pred.y);
        if (dh < 12) mode = "resize";
        else if (Math.hypot(x - pred.x, y - pred.y) <= pred.r) { mode = "move"; off = [x - pred.x, y - pred.y]; }
        else return;
        svgEl.setPointerCapture(e.pointerId);
        e.preventDefault();
    });
    svgEl.addEventListener("pointermove", (e) => {
        if (!mode) return;
        const [x, y] = pt(e);
        if (mode === "move") { pred.x = x - off[0]; pred.y = y - off[1]; } else pred.r = Math.hypot(x - pred.x, y - pred.y);
        clampP();
        draw();
    });
    const end = () => { mode = null; };
    svgEl.addEventListener("pointerup", end);
    svgEl.addEventListener("pointercancel", end);
    hd.on("keydown", (e) => {
        const k = { ArrowRight: [4, 0, 0], ArrowLeft: [-4, 0, 0], ArrowUp: [0, 0, 4], ArrowDown: [0, 0, -4] }[e.key];
        if (!k) return;
        e.preventDefault();
        pred.r += k[2] + k[0];
        clampP();
        draw();
    });
    draw();
}
