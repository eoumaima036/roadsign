"""IoU et NMS écrits à la main (validés contre torchvision, voir tests/)."""
import numpy as np


def iou(a, b):
    """IoU entre deux boîtes [x1, y1, x2, y2]."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aire_a = (a[2] - a[0]) * (a[3] - a[1])
    aire_b = (b[2] - b[0]) * (b[3] - b[1])
    union = aire_a + aire_b - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, seuil_iou=0.5):
    """Non-Maximum Suppression. Renvoie les indices gardés, du meilleur score au pire."""
    ordre = list(np.argsort(-np.asarray(scores)))
    gardes = []
    while ordre:
        i = ordre.pop(0)
        gardes.append(int(i))
        ordre = [j for j in ordre if iou(boxes[i], boxes[j]) <= seuil_iou]
    return gardes
