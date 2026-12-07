import h3

from equitree.geo.h3grid import drop_isolates, h3_weights

ORIGIN = h3.latlng_to_cell(14.65, 121.05, 9)


def test_weights_drop_isolates_and_row_standardise():
    ring = list(h3.grid_disk(ORIGIN, 1))
    far = h3.latlng_to_cell(14.75, 121.15, 9)
    kept, w, n_iso = h3_weights(ring + [far])
    assert n_iso == 1 and far not in kept
    assert w.n == 7
    assert w.cardinalities[kept.index(ORIGIN)] == 6
    for i in range(w.n):
        assert abs(sum(w.weights[i]) - 1) < 1e-12


def test_drop_isolates():
    a, b = ORIGIN, next(iter(h3.grid_ring(ORIGIN, 1)))
    lone = h3.latlng_to_cell(14.9, 121.3, 9)
    assert drop_isolates([a, b, lone]) == [a, b]
