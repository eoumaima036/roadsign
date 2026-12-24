"""Pipeline de détection : NMS par classe, sortie JSON, indicateur métier, annotation.

Ce module n'importe PAS torch : seuls `charger_detecteur` (ultralytics) et
`src/classifier.py` en ont besoin. Les tests peuvent donc tourner sans GPU.
"""
import os
import unicodedata

import numpy as np

from src.iou_nms import nms

# --- Paramètres figés (choisis sur la VALIDATION, voir configs/config_detection.json) ---
CONF, NMS_IOU, IMGSZ = 0.25, 0.5, 1280

# --- Noms des classes (numérotation GTSRB) ---
NOMS = ["Limite 20", "Limite 30", "Limite 50", "Limite 60", "Limite 70", "Limite 80",
        "Fin limite 80", "Limite 100", "Limite 120", "Interdit de dépasser",
        "Interdit de dépasser (>3.5t)", "Priorité à la prochaine intersection",
        "Route prioritaire", "Cédez le passage", "Stop", "Circulation interdite",
        "Interdit aux >3.5t", "Sens interdit", "Danger général", "Virage gauche",
        "Virage droite", "Double virage", "Route bosselée", "Route glissante",
        "Rétrécissement à droite", "Travaux", "Feux tricolores", "Piétons",
        "Enfants", "Cyclistes", "Verglas/neige", "Animaux sauvages",
        "Fin de toutes limitations", "Tout droit interdit sauf à droite",
        "Tourner à gauche", "Tout droit", "Tout droit ou à droite",
        "Tout droit ou à gauche", "Garder la droite", "Garder la gauche",
        "Rond-point", "Fin interdiction de dépasser", "Fin interdiction de dépasser (>3.5t)"]
NOMS[33] = "Tourner à droite"

# classes "limite de vitesse" -> km/h
VITESSES = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}
# classes qui déclenchent l'alerte : Cédez le passage (13) et Stop (14)
IDS_ALERTE = (13, 14)


def nms_par_classe(boxes, scores, labels, seuil):
    """NMS appliqué séparément à chaque classe. Renvoie les indices gardés (score décroissant)."""
    garde = []
    for c in set(labels):
        idx = [i for i, l in enumerate(labels) if l == c]
        k = nms([boxes[i] for i in idx], [scores[i] for i in idx], seuil)
        garde += [idx[j] for j in k]
    return sorted(garde, key=lambda i: -scores[i])


def indicateur_metier(dets):
    """Sortie métier : nombre de panneaux, limite de vitesse retenue, alerte Stop/Cédez."""
    vit = [d for d in dets if d["class_id"] in VITESSES]
    limite = VITESSES[max(vit, key=lambda d: d["score"])["class_id"]] if vit else None
    return {"nb_panneaux": len(dets),
            "limite_vitesse_kmh": limite,
            "alerte_stop_ou_cedez": any(d["class_id"] in IDS_ALERTE for d in dets)}


def sortie_json(nom_image, largeur, hauteur, boxes, scores, labels, nms_iou=NMS_IOU):
    """Construit le JSON d'une image (boîtes xyxy en pixels + format YOLO normalisé)."""
    keep = nms_par_classe(boxes, scores, labels, nms_iou)
    dets = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        dets.append({"class_id": int(labels[i]), "class_name": NOMS[labels[i]],
                     "score": round(float(scores[i]), 4),
                     "box_xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                     "box_yolo": [round(float(v), 6) for v in (
                         (x1 + x2) / 2 / largeur, (y1 + y2) / 2 / hauteur,
                         (x2 - x1) / largeur, (y2 - y1) / hauteur)]})
    return {"image": nom_image, "width": largeur, "height": hauteur,
            "detections": dets, "indicateur_metier": indicateur_metier(dets)}


def recalculer_indicateur(sortie):
    """À appeler si les classes ont été modifiées (ex. après reclassification)."""
    sortie["indicateur_metier"] = indicateur_metier(sortie["detections"])
    return sortie


def dedoublonner(sortie, nms_iou=NMS_IOU):
    """Second NMS par classe, à appliquer APRÈS une reclassification.

    Le NMS du détecteur ne compare que des boîtes de même classe prédite. Deux boîtes presque
    identiques mais de classes différentes (ex. 23 et 30) survivent donc, puis le classifieur
    peut leur donner la même classe : on retire alors le doublon (le meilleur score gagne).
    """
    dets = sortie["detections"]
    keep = nms_par_classe([d["box_xyxy"] for d in dets], [d["score"] for d in dets],
                          [d["class_id"] for d in dets], nms_iou)
    sortie["detections"] = [dets[i] for i in keep]
    return recalculer_indicateur(sortie)


def charger_detecteur(weights):
    from ultralytics import YOLO  # import tardif : seulement si on détecte vraiment
    return YOLO(weights)


def detecter(model, path, conf=CONF, nms_iou=NMS_IOU, imgsz=IMGSZ, device=None):
    """YOLO sans NMS interne (iou=1.0), puis NMS par classe écrit à la main."""
    r = model.predict(path, imgsz=imgsz, conf=conf, iou=1.0, device=device, verbose=False)[0]
    b = r.boxes
    boxes = b.xyxy.cpu().numpy().tolist()
    scores = b.conf.cpu().numpy().tolist()
    labels = b.cls.cpu().numpy().astype(int).tolist()
    h, w = r.orig_shape
    return sortie_json(os.path.basename(str(path)), w, h, boxes, scores, labels, nms_iou)


def sans_accents(texte):
    """cv2.putText ne sait pas écrire les accents : on les retire pour l'image annotée."""
    return unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()


def annoter(img_bgr, dets):
    """Renvoie une copie de l'image avec les boîtes et les étiquettes."""
    import cv2
    out = img_bgr.copy()
    h, w = out.shape[:2]
    ep = max(2, w // 450)
    echelle = max(0.6, w / 1400)
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box_xyxy"]]
        if d["class_id"] in IDS_ALERTE:
            couleur = (0, 0, 255)          # rouge : Stop / Cédez
        elif d["class_id"] in VITESSES:
            couleur = (0, 140, 255)        # orange : limitation de vitesse
        else:
            couleur = (0, 200, 0)          # vert : autres panneaux
        cv2.rectangle(out, (x1, y1), (x2, y2), couleur, ep)
        txt = f"{sans_accents(d['class_name'])} {d['score']:.2f}"
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, echelle, max(1, ep - 1))
        y0 = max(th + base, y1)
        cv2.rectangle(out, (x1, y0 - th - base), (x1 + tw, y0), couleur, -1)
        cv2.putText(out, txt, (x1, y0 - base), cv2.FONT_HERSHEY_SIMPLEX, echelle,
                    (255, 255, 255), max(1, ep - 1), cv2.LINE_AA)
    return out
