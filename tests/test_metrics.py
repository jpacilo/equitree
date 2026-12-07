import numpy as np
import pytest

from equitree.segmentation.metrics import ConfusionMatrix


def test_perfect_prediction():
    y = np.random.default_rng(0).integers(0, 2, (4, 32, 32))
    cm = ConfusionMatrix(2)
    cm.update(y, y)
    m = cm.compute()
    assert m.miou == m.dice == m.precision == m.recall == 1.0


def test_known_confusion():
    t = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    cm = ConfusionMatrix(2)
    cm.update(p, t)
    m = cm.compute()
    # class 0: tp1 fp0 fn1 -> iou .5 ; class 1: tp2 fp1 fn0 -> iou 2/3
    assert m.iou_per_class == pytest.approx([0.5, 2 / 3])
    assert m.miou == pytest.approx((0.5 + 2 / 3) / 2)
    assert m.dice_per_class == pytest.approx([2 / 3, 0.8])


def test_ignore_index():
    cm = ConfusionMatrix(2)
    cm.update(np.array([1, 1]), np.array([255, 1]))
    assert cm.cm.sum() == 1
