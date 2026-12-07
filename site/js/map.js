// MapLibre basemap + a deck.gl overlay: the stack lonboard uses. Hexagons are passed
// to deck.gl as H3 indices and drawn on the GPU, so no cell geometry is downloaded.

const STYLES = {
    light: "https://tiles.openfreemap.org/styles/positron",
    dark: "https://tiles.openfreemap.org/styles/dark",
};
export const QC_VIEW = { center: [121.055, 14.665], zoom: 10.9 };

export function makeMap(el, isDark, { onReady } = {}) {
    if (!window.maplibregl || !window.deck) {
        el.insertAdjacentHTML("beforeend", '<p class="note" style="padding:16px">The map libraries did not load. The charts below still work.</p>');
        return null;
    }
    const map = new maplibregl.Map({
        container: el,
        style: STYLES[isDark() ? "dark" : "light"],
        center: QC_VIEW.center,
        zoom: QC_VIEW.zoom,
        minZoom: 9,
        maxZoom: 17,
        cooperativeGestures: true,  // a long page should scroll, not zoom, under the wheel
        attributionControl: { compact: true },
        dragRotate: false,
        pitchWithRotate: false,
    });
    map.touchZoomRotate.disableRotation();
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    const overlay = new deck.MapboxOverlay({ interleaved: false, layers: [] });
    map.addControl(overlay);
    document.addEventListener("themechange", () => map.setStyle(STYLES[isDark() ? "dark" : "light"]));
    if (onReady) map.once("load", onReady);
    return { map, overlay, setLayers: (layers) => overlay.setProps({ layers }) };
}

// Barangay outlines as deck.gl paths (rings are [[lng, lat], ...]).
export function boundaryPaths(bounds) {
    const out = [];
    for (const b of bounds.barangays) for (const poly of b.rings) for (const ring of poly) out.push({ path: ring, name: b.name });
    const city = [];
    for (const poly of bounds.city) for (const ring of poly) city.push({ path: ring });
    return { barangays: out, city };
}

// Ring-based point-in-polygon, to name the barangay under a panorama.
export function inRings(rings, lng, lat) {
    for (const poly of rings) {
        const ring = poly[0];
        let inside = false;
        for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
            const [xi, yi] = ring[i], [xj, yj] = ring[j];
            if ((yi > lat) !== (yj > lat) && lng < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
        }
        if (inside) return true;
    }
    return false;
}
