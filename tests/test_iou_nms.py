import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.iou_nms import iou, nms


def test_iou_identiques():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0

def test_iou_disjointes():
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

def test_iou_moitie():
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9

def test_iou_contenue():
    assert abs(iou([0, 0, 10, 10], [0, 0, 5, 5]) - 0.25) < 1e-9

def test_iou_symetrique():
    a, b = [0, 0, 10, 10], [3, 4, 12, 9]
    assert abs(iou(a, b) - iou(b, a)) < 1e-12

def test_nms_supprime_doublon():
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]]
    assert nms(boxes, [0.9, 0.8, 0.7], 0.5) == [0, 2]

def test_nms_garde_meilleur_score():
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10]]
    assert nms(boxes, [0.5, 0.9], 0.5) == [1]

def test_nms_boites_disjointes():
    boxes = [[0, 0, 5, 5], [10, 10, 15, 15]]
    assert sorted(nms(boxes, [0.6, 0.7], 0.5)) == [0, 1]
