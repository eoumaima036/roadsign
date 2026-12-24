"""Démonstration RoadSign (EF5) : image d'entrée, image annotée et sortie métier.

Exemples :
  python demo/demo.py --image data/exemples/00650.jpg
  python demo/demo.py --image dossier_d_images/ --out demo_out
  python demo/demo.py --image 00650.jpg --classifier weights/resnet18_ft.pt   # reclassification GTSRB
  python demo/demo.py --image 00650.jpg --show                                 # ouvre une fenêtre
"""
import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import cv2
import matplotlib

from src import pipeline as P

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.ppm', '.bmp'}


def lire_config():
    chemin = RACINE / 'configs' / 'config_detection.json'
    if chemin.exists():
        return json.loads(chemin.read_text(encoding='utf-8'))
    return {}


def resume_texte(sortie):
    ind = sortie['indicateur_metier']
    lignes = [f"Image : {sortie['image']}  ({sortie['width']}x{sortie['height']})",
              f"Panneaux détectés : {ind['nb_panneaux']}"]
    for d in sortie['detections']:
        lignes.append(f"   - {d['class_name']}  (score {d['score']:.2f})")
    lim = ind['limite_vitesse_kmh']
    lignes.append("Limite de vitesse retenue : " + (f"{lim} km/h" if lim else "aucune"))
    lignes.append("ALERTE Stop / Cédez le passage : " + ("OUI" if ind['alerte_stop_ou_cedez'] else "non"))
    return "\n".join(lignes)


def figure_demo(img_bgr, annot_bgr, sortie, chemin, afficher=False):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.2])
    for col, (img, titre) in enumerate([(img_bgr, "Image d'entrée"), (annot_bgr, "Image annotée")]):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(titre)
        ax.axis('off')
    ax = fig.add_subplot(gs[1, :])
    ax.axis('off')
    ax.set_title("Sortie métier", loc='left')
    ax.text(0.01, 0.95, resume_texte(sortie), va='top', ha='left', family='monospace', fontsize=11)
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    if afficher:
        plt.show()
    plt.close(fig)


def traiter(model, reclasseur, chemin, args, cfg):
    sortie = P.detecter(model, str(chemin), conf=args.conf, nms_iou=args.nms_iou,
                        imgsz=cfg.get('imgsz', P.IMGSZ))
    img = cv2.imread(str(chemin))
    if reclasseur is not None:
        sortie = reclasseur(img, sortie)
        sortie = P.dedoublonner(sortie, args.nms_iou)
    annot = P.annoter(img, sortie['detections'])
    base = Path(chemin).stem
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / f'{base}_annotee.jpg'), annot)
    (args.out / f'{base}.json').write_text(
        json.dumps(sortie, indent=2, ensure_ascii=False), encoding='utf-8')
    figure_demo(img, annot, sortie, args.out / f'{base}_demo.png', afficher=args.show)
    return sortie


def main():
    cfg = lire_config()
    ap = argparse.ArgumentParser(description="Démo RoadSign : détection de panneaux + sortie métier")
    ap.add_argument('--image', required=True, type=Path, help="fichier image ou dossier d'images")
    ap.add_argument('--weights', type=Path, default=RACINE / 'weights' / 'yolov8n_gtsdb.pt')
    ap.add_argument('--classifier', type=Path, default=None,
                    help="optionnel : ResNet18 GTSRB pour reclassifier les boîtes (weights/resnet18_ft.pt)")
    ap.add_argument('--conf', type=float, default=cfg.get('conf', P.CONF))
    ap.add_argument('--nms-iou', type=float, default=cfg.get('nms_iou', P.NMS_IOU))
    ap.add_argument('--out', type=Path, default=RACINE / 'demo_out')
    ap.add_argument('--show', action='store_true', help="afficher la figure à l'écran")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use('Agg')
    if not args.image.exists():
        sys.exit(f"Introuvable : {args.image}")
    if not args.weights.exists():
        sys.exit(f"Poids introuvables : {args.weights}")

    images = ([args.image] if args.image.is_file() else
              sorted(p for p in args.image.iterdir() if p.suffix.lower() in EXTENSIONS))
    if not images:
        sys.exit("Aucune image trouvée.")

    model = P.charger_detecteur(str(args.weights))
    reclasseur = None
    if args.classifier:
        from src.classifier import Reclasseur
        reclasseur = Reclasseur(str(args.classifier))

    for chemin in images:
        sortie = traiter(model, reclasseur, chemin, args, cfg)
        print("=" * 60)
        print(resume_texte(sortie))
    print("=" * 60)
    print(f"Résultats écrits dans : {args.out}  (*_annotee.jpg, *.json, *_demo.png)")


if __name__ == '__main__':
    main()
