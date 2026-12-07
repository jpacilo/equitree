// DeepLabV3 + MobileNetV3-Large as a strip of blocks, traced by a real forward pass at
// 640 x 640 (data/architecture.json). Block height follows the feature map's side (square
// root scale), width the channel count; the bar underneath is the block's share of parameters.

const fmt = (v) => v.toLocaleString("en-US");
const shape = (s) => `${s[0]}×${s[1]}×${s[2]}`;
const ACT = { RE: "ReLU", HS: "hard-swish" };

export function renderArchitecture(arch, { svgEl, detailEl, tableEl }) {
    const aspp = arch.aspp;
    const blocks = [
        { name: "input", short: "in", label: "Input view", type: "input", out: arch.input, params: 0 },
        ...arch.backbone.map((b) => ({ ...b, short: b.name === "stem" ? "stem" : b.name === "last" ? "1×1" : b.name.replace("b", "") })),
        { name: "aspp", short: "ASPP", label: "Atrous spatial pyramid pooling", type: "aspp", in: arch.backbone.at(-1).out,
            out: [aspp[0].out[0], aspp[0].out[1], aspp.reduce((s, b) => s + b.filters, 0)], params: aspp.reduce((s, b) => s + b.params, 0) + 0 },
        { name: "project", short: "proj", label: "Project 1×1 + dropout", type: "project", in: arch.project.in, out: arch.project.out, params: arch.project.params },
        { name: "head_conv", short: "3×3", label: "Head 3×3 convolution", type: "headconv", in: arch.project.out, out: arch.head_conv.out, params: arch.head_conv.params },
        { name: "classifier", short: "cls", label: "Classifier 1×1", type: "cls", in: arch.head_conv.out, out: arch.classifier.out, params: arch.classifier.params },
        { name: "output", short: "out", label: "Upsampled mask", type: "output", in: arch.classifier.out, out: arch.output, params: 0 },
    ];
    let selected = "aspp";

    function draw() {
        const avail = Math.max(0, (svgEl.parentElement.clientWidth || 800) - 8);
        const narrow = avail < 640;
        const hOf = (side) => 8 + 82 * Math.sqrt(side / 640);
        const cw0 = (c) => 8 + Math.sqrt(c) * (narrow ? 0.9 : 1.05);
        const gap0 = narrow ? 5 : 7, left = 6;
        const natural = left + d3.sum(blocks, (b) => cw0(b.out[2]) + gap0) - gap0 + 2;
        const k = Math.max(1, (avail - left - 2) / (natural - left - 2));
        const cw = (c) => cw0(c) * k, gap = gap0 * k;
        const top = 26, maxH = hOf(640), barH = 34;
        const xs = [];
        let x = left;
        for (const b of blocks) { xs.push(x); x += cw(b.out[2]) + gap; }
        const W = Math.max(x - gap + 2, avail);
        svgEl.parentElement.style.overflowX = x - gap + 2 > avail + 1 ? "auto" : "hidden";
        const H = top + maxH + 60 + barH;
        const maxP = d3.max(blocks, (b) => b.params);
        const svg = d3.select(svgEl).attr("viewBox", `0 0 ${W} ${H}`).attr("width", W).attr("height", H);
        svg.selectAll("*").remove();

        // brackets: backbone / head, and output stride by side
        const iA = blocks.findIndex((b) => b.name === "aspp");
        const bracket = (a, z, text) => {
            const xa = xs[a], xz = xs[z] + cw(blocks[z].out[2]);
            svg.append("line").attr("x1", xa).attr("x2", xz).attr("y1", 8).attr("y2", 8).attr("stroke", "var(--axis)");
            svg.append("text").attr("class", "stage").attr("x", xa).attr("y", 20).text(text);
        };
        bracket(1, iA - 1, `MobileNetV3-Large backbone · ${fmt(arch.params_backbone)} parameters`);
        bracket(iA, blocks.length - 2, narrow ? "DeepLabV3 head" : `DeepLabV3 head · ${fmt(arch.params_head)}`);

        const g = svg.selectAll("g.blk").data(blocks).join("g").attr("class", (b) => `blk${b.type === "aspp" || b.type === "project" || b.type === "headconv" || b.type === "cls" ? " head" : ""}`)
            .classed("sel", (b) => b.name === selected)
            .attr("transform", (_, i) => `translate(${xs[i]},0)`)
            .attr("tabindex", 0).attr("role", "button")
            .attr("aria-label", (b) => `${b.label}: output ${shape(b.out)}, ${fmt(b.params)} parameters`)
            .on("click", (_, b) => select(b.name))
            .on("keydown", (e, b) => {
                if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(b.name); }
                if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                    e.preventDefault();
                    const i = blocks.indexOf(b) + (e.key === "ArrowRight" ? 1 : -1);
                    if (blocks[i]) { select(blocks[i].name); svgEl.querySelectorAll("g.blk")[i]?.focus(); }
                }
            });
        g.append("rect").attr("class", "body").attr("rx", 3)
            .attr("y", (b) => top + (maxH - hOf(b.out[0])) / 2)
            .attr("width", (b) => cw(b.out[2])).attr("height", (b) => hOf(b.out[0]));
        g.append("text").attr("class", "name").attr("x", (b) => cw(b.out[2]) / 2).attr("y", top + maxH + 15)
            .attr("text-anchor", "middle").attr("font-size", narrow ? 9 : 11).text((b) => b.short);
        g.append("text").attr("x", (b) => cw(b.out[2]) / 2).attr("y", top + maxH + 28).attr("text-anchor", "middle")
            .attr("font-size", narrow ? 9 : 10).text((b) => (narrow && b.type === "bneck" ? "" : b.out[2]));
        const by = top + maxH + 36;
        g.append("rect").attr("class", "pbar").attr("rx", 1.5).attr("width", (b) => cw(b.out[2]))
            .attr("y", (b) => by + barH - Math.max(1, (b.params / maxP) * barH))
            .attr("height", (b) => (b.params ? Math.max(1, (b.params / maxP) * barH) : 0));
        svg.append("text").attr("class", "stage").attr("x", 0).attr("y", H - 1)
            .text("Height: feature-map side (640 → 40) · width: channels · bar: share of parameters");
    }

    function select(name) {
        selected = name;
        d3.select(svgEl).selectAll("g.blk").classed("sel", (b) => b.name === selected);
        renderDetail(blocks.find((b) => b.name === name));
    }

    function line(parent, bold, rest, formula) {
        const d = document.createElement("div");
        d.className = "branch";
        const t = document.createElement("b");
        t.textContent = bold;
        d.append(t, rest);
        if (formula) {
            const f = document.createElement("span");
            f.className = "f";
            f.textContent = formula;
            d.appendChild(f);
        }
        parent.appendChild(d);
    }

    function renderDetail(b) {
        detailEl.replaceChildren();
        const left = document.createElement("div");
        const right = document.createElement("div");
        const h = document.createElement("h4");
        h.textContent = b.label;
        const p = document.createElement("p");
        p.textContent = b.type === "input"
            ? "One 640×640 street view with three colour channels, normalised with the ImageNet mean and spread."
            : `${shape(b.in)} in, ${shape(b.out)} out. ${fmt(b.params)} parameters (${((100 * b.params) / arch.params).toFixed(1)}% of the network).`;
        left.append(h, p);
        const note = document.createElement("p");
        note.className = "note";
        let wide = null;

        if (b.type === "bneck") {
            note.textContent = b.dil > 1
                ? "This stage would normally shrink the map again. DeepLab keeps stride 1 and dilates the depthwise filter instead, so the map stays at 40×40 (output stride 16) while the filter still sees a wide area."
                : b.s === 2 ? "Stride 2 halves the feature map." : b.res ? "Input and output have the same shape, so the block's input is added back to its output (a residual connection)." : "Changes the channel count, so there is no residual connection.";
            const pad = (b.dil * (b.k - 1)) / 2;
            line(right, "Expand", ` 1×1 convolution, ${b.in[2]} → ${b.exp} channels, ${ACT[b.act]}`);
            line(right, "Depthwise", ` ${b.k}×${b.k}, stride ${b.s}${b.dil > 1 ? `, dilation ${b.dil}` : ""}, padding ${pad}`,
                `⌊(${b.in[0]} + 2·${pad} − ${b.dil}·(${b.k} − 1) − 1) / ${b.s}⌋ + 1 = ${b.out[0]}`);
            if (b.se) line(right, "Squeeze-and-excitation", " average each channel, two small 1×1 layers, rescale the channels");
            line(right, "Project", ` 1×1 convolution, ${b.exp} → ${b.out[2]} channels, no activation${b.res ? ", then add the input" : ""}`);
        } else if (b.type === "conv") {
            note.textContent = b.name === "stem" ? "A plain 3×3 convolution at stride 2: the only full convolution before the bottlenecks." : "Widens the 160 channels to 960 before the head.";
            line(right, `${b.k}×${b.k} convolution`, `, stride ${b.s}, ${b.out[2]} filters, ${ACT[b.act]}`);
        } else if (b.type === "aspp") {
            note.textContent = `Five branches see the same 40×40×960 map at different scales; their outputs are stacked into ${b.out[2]} channels. On a 40×40 map, wide rates mostly sample padding. The squares below show the nine taps for a position at the centre of the map: at rates 24 and 36 every outer tap falls outside it (dashed).`;
            for (const br of aspp) {
                const kind = br.kind === "atrous" ? `3×3 atrous, rate ${br.rate}` : br.kind === "1x1" ? "1×1 convolution" : "Image pooling + 1×1";
                line(right, kind, `, ${br.filters} filters, ${fmt(br.params)} parameters`);
            }
            wide = document.createElement("div");
            wide.className = "aspp";
            wide.style.gridColumn = "1 / -1";
            for (const br of aspp) wide.appendChild(asppFigure(br, b.in[0]));
        } else if (b.type === "project") {
            note.textContent = "Mixes the 1,280 stacked channels back down to 256. Dropout (p = 0.5) is active only during training.";
            line(right, "1×1 convolution", ` 1,280 → 256 channels, batch norm, ReLU, dropout ${arch.project.dropout}`);
        } else if (b.type === "headconv") {
            note.textContent = "One more 3×3 convolution to refine the features.";
            line(right, "3×3 convolution", " 256 → 256 channels, batch norm, ReLU");
        } else if (b.type === "cls") {
            note.textContent = "Two scores per position: vegetation and background.";
            line(right, "1×1 convolution", ` 256 → 2 channels: 256 × 2 weights + 2 biases = ${fmt(b.params)}`);
        } else if (b.type === "output") {
            note.textContent = `Bilinear upsampling by ${arch.output_stride}× back to 640×640, then the larger score wins at each pixel. GVI is the share of pixels labelled vegetation. During training an extra head on an earlier block (${fmt(arch.params_aux_training)} parameters) added a second loss; it is dropped for inference.`;
            line(right, "Upsample", ` ${shape(b.in)} → ${shape(b.out)}`);
        } else {
            note.textContent = "Each pixel's three values are what the backbone starts from.";
        }
        left.appendChild(note);
        detailEl.append(left, right);
        if (wide) detailEl.appendChild(wide);
    }

    // full table
    tableEl.replaceChildren();
    const thead = tableEl.createTHead().insertRow();
    for (const [t, r] of [["Block", 0], ["Layers", 0], ["Input", 1], ["Output", 1], ["Parameters", 1]]) {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = t;
        if (r) th.className = "r";
        thead.appendChild(th);
    }
    const tb = tableEl.createTBody();
    for (const b of blocks.slice(1)) {
        const tr = tb.insertRow();
        tr.insertCell().textContent = b.label;
        tr.insertCell().textContent = b.type === "bneck"
            ? `1×1 ↑${b.exp} · ${b.k}×${b.k} dw /${b.s}${b.dil > 1 ? ` d${b.dil}` : ""}${b.se ? " · SE" : ""} · 1×1 · ${ACT[b.act]}`
            : b.type === "aspp" ? aspp.map((x) => (x.kind === "atrous" ? `3×3 r${x.rate}` : x.kind === "pool" ? "pool" : "1×1")).join(" ‖ ") : b.type === "output" ? "bilinear ×16" : "–";
        for (const v of [shape(b.in), shape(b.out), fmt(b.params)]) {
            const td = tr.insertCell();
            td.className = "r";
            td.textContent = v;
        }
    }
    const tf = tableEl.createTFoot().insertRow();
    tf.insertCell().textContent = "Total (inference)";
    tf.insertCell();
    tf.insertCell();
    tf.insertCell();
    const td = tf.insertCell();
    td.className = "r";
    td.textContent = fmt(arch.params);

    return { draw: () => { draw(); select(selected); } };
}

// One ASPP branch: a 40x40 map and the nine taps of its filter for a cell in the middle.
function asppFigure(br, side) {
    const fig = document.createElement("figure");
    const S = 100, pad = 10, cell = S / side;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `${-pad} ${-pad} ${S + 2 * pad} ${S + 2 * pad}`);
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("class", "map-rect");
    rect.setAttribute("width", S);
    rect.setAttribute("height", S);
    svg.appendChild(rect);
    const c = side / 2;
    const taps = br.kind === "atrous" ? [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => [c + dx * br.rate, c + dy * br.rate])) : br.kind === "1x1" ? [[c, c]] : null;
    if (taps) {
        for (const [tx, ty] of taps) {
            const inside = tx >= 0 && tx < side && ty >= 0 && ty < side;
            const el = document.createElementNS(ns, "circle");
            el.setAttribute("cx", Math.max(-pad + 3, Math.min(S + pad - 3, tx * cell)));
            el.setAttribute("cy", Math.max(-pad + 3, Math.min(S + pad - 3, ty * cell)));
            el.setAttribute("r", 3);
            el.setAttribute("class", inside ? "tap" : "tap out");
            svg.appendChild(el);
        }
    } else {
        const all = document.createElementNS(ns, "rect");
        all.setAttribute("width", S);
        all.setAttribute("height", S);
        all.setAttribute("fill", "var(--accent-wash)");
        svg.appendChild(all);
    }
    const cap = document.createElement("figcaption");
    const b = document.createElement("b");
    b.textContent = br.kind === "atrous" ? `3×3, rate ${br.rate}` : br.kind === "1x1" ? "1×1" : "Image pooling";
    cap.appendChild(b);
    cap.append(br.kind === "atrous" ? `spans ${br.span}×${br.span}; ${Math.round(br.valid * 100)}% of taps inside on average`
        : br.kind === "1x1" ? "one tap, always inside" : "averages the whole map, then broadcasts it back");
    fig.append(svg, cap);
    return fig;
}
