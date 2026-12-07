// Section 3: learning curves of the champion (DeepLabV3-MobileNetV3), from its training run.
// Two small multiples on the same epoch axis: loss, and mIoU with the kept epoch and the test score.

import { css, frame, axes, tooltip, placeTip, legend } from "./charts.js";

export function renderTraining(T, test, { lossEl, iouEl, legendEl }) {
    const E = T.epochs;
    const n = E.length;
    const best = E.reduce((a, b) => (b.val_mIoU > a.val_mIoU ? b : a));
    const col = { train: css("--s1"), val: css("--s2") };
    legend(legendEl, [
        { color: col.train, label: "Training" },
        { color: col.val, label: "Validation" },
        { dot: true, color: css("--ink"), label: "Test, kept model" },
    ]);
    const xDomain = [0.5, n + 0.5];
    const xTicks = d3.range(1, n + 1);

    // -- loss ---------------------------------------------------------------------------------
    {
        const { g, iw, ih } = frame(lossEl, { height: 260, m: { t: 14, r: 12, b: 46, l: 52 }, label: "Cross-entropy loss per epoch, training and validation" });
        const x = d3.scaleLinear().domain(xDomain).range([0, iw]);
        const y = d3.scaleLinear().domain([0, 0.25]).range([ih, 0]);
        axes(g, x, y, iw, ih, { xTitle: "Epoch", yTitle: "Loss (cross-entropy)", xTicks, yTicks: [0, 0.05, 0.1, 0.15, 0.2, 0.25] });
        const clip = `clip-loss-${Math.random().toString(36).slice(2, 8)}`;
        g.append("clipPath").attr("id", clip).append("rect").attr("width", iw).attr("height", ih);
        // every training batch, faint: batch k of epoch e sits at e - 1/2 + k / steps
        const S = T.train_loss_step, k = T.steps_per_epoch;
        g.append("path").attr("clip-path", `url(#${clip})`).attr("fill", "none").attr("stroke", col.train).attr("stroke-opacity", 0.25).attr("stroke-width", 1)
            .attr("d", d3.line().x((v, j) => x(Math.floor(j / k) + 0.5 + ((j % k) + 1) / k)).y((v) => y(v))(S));
        for (const [key, c] of [["train_loss", col.train], ["val_loss", col.val]]) {
            g.append("path").attr("fill", "none").attr("stroke", c).attr("stroke-width", 2).attr("d", d3.line().x((e) => x(e.epoch)).y((e) => y(e[key]))(E));
            g.append("g").selectAll("circle").data(E).join("circle").attr("cx", (e) => x(e.epoch)).attr("cy", (e) => y(e[key])).attr("r", 3)
                .attr("fill", c).attr("stroke", css("--surface")).attr("stroke-width", 1.5);
        }
        g.append("text").attr("class", "annot").attr("x", x(1.4)).attr("y", y(0.235)).text("faint: every batch of 16 views");
        hover(lossEl, g, x, iw, ih, (e) => [["Training", e.train_loss.toFixed(4)], ["Validation", e.val_loss.toFixed(4)]]);
    }

    // -- mIoU ---------------------------------------------------------------------------------
    {
        const { g, iw, ih } = frame(iouEl, { height: 260, m: { t: 14, r: 12, b: 46, l: 52 }, label: "mIoU per epoch, training and validation, with the kept epoch and its test score" });
        const x = d3.scaleLinear().domain(xDomain).range([0, iw]);
        const y = d3.scaleLinear().domain([0.7, 1]).range([ih, 0]);
        axes(g, x, y, iw, ih, { xTitle: "Epoch", yTitle: "mIoU", xTicks, yTicks: [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1], yFormat: d3.format(".2f") });
        g.append("line").attr("class", "ref").attr("x1", x(best.epoch)).attr("x2", x(best.epoch)).attr("y1", 0).attr("y2", ih).attr("stroke-dasharray", "4 3");
        g.append("text").attr("class", "annot").attr("x", x(best.epoch) - 6).attr("y", y(0.985)).attr("text-anchor", "end").text(`kept: epoch ${best.epoch}`);
        for (const [key, c] of [["train_mIoU", col.train], ["val_mIoU", col.val]]) {
            g.append("path").attr("fill", "none").attr("stroke", c).attr("stroke-width", 2).attr("d", d3.line().x((e) => x(e.epoch)).y((e) => y(e[key]))(E));
            g.append("g").selectAll("circle").data(E).join("circle").attr("cx", (e) => x(e.epoch)).attr("cy", (e) => y(e[key])).attr("r", 3)
                .attr("fill", c).attr("stroke", css("--surface")).attr("stroke-width", 1.5);
        }
        g.append("circle").attr("cx", x(best.epoch)).attr("cy", y(test)).attr("r", 5).attr("fill", css("--ink")).attr("stroke", css("--surface")).attr("stroke-width", 2);
        g.append("text").attr("class", "annot").attr("x", x(best.epoch) + 8).attr("y", y(test) + 4).text(`test ${test.toFixed(3)}`);
        hover(iouEl, g, x, iw, ih, (e) => [["Training", e.train_mIoU.toFixed(3)], ["Validation", e.val_mIoU.toFixed(3)]]
            .concat(e.epoch === best.epoch ? [["Test (kept model)", test.toFixed(3)]] : []));
    }

    function hover(el, g, x, iw, ih, rows) {
        const tip = tooltip(el);
        const rule = g.append("line").attr("class", "ref").attr("y1", 0).attr("y2", ih).attr("visibility", "hidden");
        g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
            .on("mousemove", (ev) => {
                const [mx] = d3.pointer(ev);
                const e = E[Math.max(0, Math.min(n - 1, Math.round(x.invert(mx)) - 1))];
                rule.attr("x1", x(e.epoch)).attr("x2", x(e.epoch)).attr("visibility", "visible");
                tip.html(`<div class="title">Epoch ${e.epoch}${e.epoch === best.epoch ? " · kept" : ""}</div>` + rows(e).map(([k, v]) => `<div class="row">${k}<b>${v}</b></div>`).join("")).attr("hidden", null);
                const [px, py] = d3.pointer(ev, el);
                placeTip(tip, el, px, py);
            })
            .on("mouseleave", () => { tip.attr("hidden", true); rule.attr("visibility", "hidden"); });
    }
}

