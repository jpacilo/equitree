// Section 6: street audits. A few Street View panoramas from HH and LL cells (GVI clusters under
// the default rule), each with the champion model's vegetation mask. Data: audits.json and data/streets/.

import { num, fmtInt, clusterBy } from "./charts.js";

const CODE = { HH: 1, LL: 3 };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DIRS = ["N", "E", "S", "W"];

export function renderAudits(ctx, A, { el, maskEl }) {
    const { C, bounds } = ctx;
    const brgyName = (i) => (C.brgy[i] >= 0 && bounds ? bounds.barangays[C.brgy[i]].name : "");
    el.replaceChildren();
    for (const key of ["HH", "LL"]) {
        const G = A.groups[key];
        if (!G || !G.examples.length) continue;
        const cl = clusterBy[CODE[key]];
        const row = document.createElement("div");
        row.className = "audit-row";
        row.innerHTML = `<div class="audit-head"><i class="sw" style="background:var(${cl.v})"></i><b>${key}</b><span>${cl.short}</span></div>`;
        for (const ex of G.examples) {
            const i = ex.i;
            const fig = document.createElement("figure");
            fig.className = "street";
            // photo (muted while the mask is on), the same photo in colour cut to the mask, then the green tint
            fig.innerHTML = `<div class="street-img"><img class="photo" loading="lazy"><img class="veg" alt="" loading="lazy"><img class="mask" alt="" loading="lazy"><div class="dirs"></div><span class="credit">© Google</span></div><figcaption></figcaption>`;
            const photo = fig.querySelector(".photo"), veg = fig.querySelector(".veg");
            photo.src = veg.src = ex.jpg;
            veg.style.maskImage = veg.style.webkitMaskImage = `url("${ex.mask}")`;
            photo.alt = `Street View panorama in ${brgyName(i)}: four views facing north, east, south and west`;
            fig.querySelector(".mask").src = ex.mask;
            fig.querySelector(".dirs").innerHTML = ex.gvi_views.map((v, d) => `<span>${DIRS[d]} · ${(100 * v).toFixed(0)}%</span>`).join("");
            const cap = fig.querySelector("figcaption");
            const a = document.createElement("a");
            a.href = `https://www.google.com/maps/@?api=1&map_action=pano&pano=${encodeURIComponent(ex.pano)}&viewpoint=${ex.lat},${ex.lng}`;
            a.target = "_blank";
            a.rel = "noopener";
            a.textContent = "Open in Google Maps";
            const b = document.createElement("b");
            b.textContent = brgyName(i);
            const nb = C.nb[i];
            const lag = nb.length ? nb.reduce((t, j) => t + C.gvi[j], 0) / nb.length : null;
            cap.append(b, ` · wealth ${num(C.wealth[i], 2)} (Q${C.wq[i]}) · ${fmtInt(C.pop[i])} residents · captured ${MONTHS[ex.month - 1]} ${ex.year}. `
                + `GVI: this panorama ${ex.gvi.toFixed(3)}, the cell ${C.gvi[i].toFixed(3)} (${ex.n_panos_cell} panoramas), `
                + `its ${nb.length} neighbours ${lag == null ? "–" : lag.toFixed(3)} on average. `, a, ".");
            row.appendChild(fig);
        }
        el.appendChild(row);
    }
    if (maskEl) {
        const sync = () => {
            el.classList.toggle("masked", maskEl.checked);
            el.querySelectorAll(".street .mask, .street .veg").forEach((im) => { im.hidden = !maskEl.checked; });
        };
        maskEl.addEventListener("change", sync);
        sync();
    }
}
