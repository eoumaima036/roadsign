import os, sys, json, types, tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src import pipeline as P


def test_43_noms_et_vitesses():
    assert len(P.NOMS) == 43
    assert P.NOMS[13] == "Cédez le passage" and P.NOMS[14] == "Stop"
    assert P.NOMS[33] == "Tourner à droite" and P.NOMS[3] == "Limite 60"
    assert P.VITESSES[3] == 60


def test_nms_par_classe_ne_compare_que_meme_classe():
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]]
    # 0 et 1 sont de la classe 3 (doublon) ; 2 est de la classe 4 au même endroit
    k = P.nms_par_classe(boxes, [0.9, 0.8, 0.7], [3, 3, 4], 0.5)
    assert sorted(k) == [0, 2]


def test_sortie_json_format_et_indicateur():
    boxes = [[100, 100, 140, 140], [300, 50, 330, 80]]
    s = P.sortie_json("x.jpg", 1360, 800, boxes, [0.9, 0.6], [3, 14])
    assert set(s) == {"image", "width", "height", "detections", "indicateur_metier"}
    d = s["detections"][0]
    assert d["class_name"] == "Limite 60" and d["box_xyxy"] == [100.0, 100.0, 140.0, 140.0]
    assert abs(d["box_yolo"][0] - 120 / 1360) < 1e-5 and abs(d["box_yolo"][3] - 40 / 800) < 1e-5
    assert s["indicateur_metier"] == {"nb_panneaux": 2, "limite_vitesse_kmh": 60,
                                      "alerte_stop_ou_cedez": True}
    json.dumps(s, ensure_ascii=False)       # sérialisable


def test_indicateur_sans_panneau():
    s = P.sortie_json("vide.jpg", 100, 100, [], [], [])
    assert s["indicateur_metier"] == {"nb_panneaux": 0, "limite_vitesse_kmh": None,
                                      "alerte_stop_ou_cedez": False}


def test_limite_retenue_meilleur_score():
    boxes = [[0, 0, 20, 20], [50, 0, 70, 20]]
    s = P.sortie_json("y.jpg", 200, 100, boxes, [0.4, 0.8], [2, 4])   # 50 (0.4) et 70 (0.8)
    assert s["indicateur_metier"]["limite_vitesse_kmh"] == 70


class _T:                                   # imite un tenseur torch : .cpu().numpy()
    def __init__(self, a): self.a = np.array(a)
    def cpu(self): return self
    def numpy(self): return self.a


class FauxYolo:
    """Imite ultralytics.YOLO.predict, avec un doublon que le NMS doit supprimer."""
    def predict(self, path, imgsz, conf, iou, device, verbose):
        assert iou == 1.0                   # NMS interne désactivé : c'est le nôtre qui travaille
        b = types.SimpleNamespace(
            xyxy=_T([[100, 100, 140, 140], [101, 101, 140, 140], [500, 300, 530, 330]]),
            conf=_T([0.9, 0.8, 0.7]), cls=_T([3, 3, 14]))
        return [types.SimpleNamespace(boxes=b, orig_shape=(800, 1360))]


def test_detecter_applique_le_nms_maison():
    s = P.detecter(FauxYolo(), "/chemin/00650.jpg", conf=0.25, nms_iou=0.5)
    assert s["image"] == "00650.jpg" and s["width"] == 1360 and s["height"] == 800
    assert [d["class_name"] for d in s["detections"]] == ["Limite 60", "Stop"]
    assert s["indicateur_metier"]["alerte_stop_ou_cedez"] is True


def test_demo_de_bout_en_bout(tmp_path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("matplotlib")
    import matplotlib; matplotlib.use('Agg')
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'demo'))
    import demo
    img = np.full((800, 1360, 3), 120, np.uint8)
    chemin = tmp_path / "00650.jpg"; cv2.imwrite(str(chemin), img)
    args = types.SimpleNamespace(conf=0.25, nms_iou=0.5, out=tmp_path / "out", show=False)
    s = demo.traiter(FauxYolo(), None, chemin, args, {})
    for f in ("00650_annotee.jpg", "00650.json", "00650_demo.png"):
        assert (tmp_path / "out" / f).stat().st_size > 0
    assert json.loads((tmp_path / "out" / "00650.json").read_text(encoding="utf-8")) == s
    annot = cv2.imread(str(tmp_path / "out" / "00650_annotee.jpg"))
    assert annot.shape == img.shape and (annot != img).any()      # des boîtes ont été dessinées


def _sortie(dets):
    return {"image": "x.jpg", "width": 1360, "height": 800, "detections": dets,
            "indicateur_metier": {}}

def _det(cid, score, box):
    return {"class_id": cid, "class_name": P.NOMS[cid], "score": score, "box_xyxy": box}


def test_dedoublonner_apres_reclassification():
    # même panneau vu deux fois, le classifieur a donné la même classe (30) aux deux boîtes
    s = _sortie([_det(30, 0.38, [366.6, 478.1, 437.2, 545.5]),
                 _det(30, 0.14, [365.4, 480.7, 439.1, 546.1])])
    s = P.dedoublonner(s, 0.5)
    assert len(s["detections"]) == 1 and s["detections"][0]["score"] == 0.38
    assert s["indicateur_metier"]["nb_panneaux"] == 1


def test_dedoublonner_garde_les_classes_differentes_et_les_panneaux_distincts():
    s = _sortie([_det(3, 0.4, [0, 0, 20, 20]), _det(4, 0.3, [0, 0, 20, 20]),
                 _det(3, 0.2, [300, 300, 320, 320])])
    s = P.dedoublonner(s, 0.5)
    assert len(s["detections"]) == 3
