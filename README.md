# RoadSign — détection et classification de panneaux routiers (ADAS)

Mini-projet « Vision par ordinateur avancée » (Pr. N. Boulajoul), sujet **C : RoadSign**.
Travail individuel : Oumayma Jebrane.

Système de vision par CNN pour l'aide à la conduite : on **localise** les panneaux dans une
image (GTSDB), on les **classe** en 43 classes (GTSRB), et on produit une **sortie métier**
(nombre de panneaux, limite de vitesse retenue, alerte Stop / Cédez le passage).

## Résultats principaux

| Module | Modèle | Jeu | Mesure | Valeur |
|---|---|---|---|---|
| Classification | HOG + SVM (référence) | validation | F1 macro | 0.668 |
| Classification | CNN from scratch (628 843 paramètres, 2.5 Mo) | validation | F1 macro | 0.953 |
| Classification | ResNet18 fine-tuné (11.2 M paramètres, 44.9 Mo) | validation | F1 macro | 0.979 |
| Classification | CNN from scratch | **test officiel (12 630)** | F1 macro / accuracy | 0.919 / 0.951 |
| Classification | ResNet18 fine-tuné | **test officiel (12 630)** | F1 macro / accuracy | 0.954 / 0.975 |
| Détection | YOLOv8n (retenu, 6.6 Mo, 18.3 ms/image sur T4) | validation, avec classes | mAP@0.5 / mAP@0.5:0.95 | 0.320 / 0.274 |
| Détection | Faster R-CNN MobileNetV3-FPN (76.9 Mo, 34.5 ms/image) | validation, avec classes | mAP@0.5 / mAP@0.5:0.95 | 0.307 / 0.193 |
| Détection | YOLOv8n / Faster R-CNN | **test (300 images), « panneau » sans classe** | mAP@0.5 | 0.856 / 0.680 |

Seuils figés sur la validation : confiance **0.25**, NMS **IoU 0.5** (`configs/config_detection.json`).
Les deux détecteurs sont évalués avec le même évaluateur (`torchmetrics`).

**Limite importante sur le jeu GTSDB utilisé** (détaillée dans le rapport) : les étiquettes du
dossier *test* utilisent une numérotation de classes différente de celle du dossier *train*
(l'identifiant 100, par exemple, n'existe pas côté GTSRB). La mesure avec classes sur le test
n'est donc pas valide ; on rapporte sur le test la détection « panneau » sans classe, et les
métriques avec classes sur la validation uniquement. Recommandation : détecteur (localisation)
puis classifieur GTSRB (classe).

## Structure

```
roadsign/
├── configs/config_detection.json   # modèle, seuils, taille d'image, graine
├── data/                           # splits (le texte des splits est dans les notebooks)
├── demo/demo.py                    # EF5 : image d'entrée, image annotée, sortie métier
├── notebooks/                      # 01 EDA + baseline, 02 classification, 03 détection
├── results/                        # métriques (JSON/CSV), prédictions, matrices de confusion
├── src/iou_nms.py                  # IoU et NMS écrits à la main
├── src/pipeline.py                 # NMS par classe, JSON, indicateur métier, annotation
├── src/classifier.py               # reclassification optionnelle (ResNet18 GTSRB)
├── tests/                          # tests unitaires (IoU, NMS, pipeline)
└── weights/                        # poids entraînés (4 fichiers .pt)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

Versions utilisées pour l'entraînement (Kaggle) : Python 3.13, PyTorch 2.11.0 (CUDA 13),
Ultralytics 8.4.254, GPU Tesla T4. Les tests unitaires n'ont pas besoin de GPU ni de PyTorch :

```bash
python -m pytest tests/ -v
```

## Démonstration (EF5)

```bash
# une image
python demo/demo.py --image chemin/vers/00650.jpg

# un dossier d'images, avec reclassification GTSRB des boîtes
python demo/demo.py --image chemin/vers/dossier --classifier weights/resnet18_ft.pt

# ouvrir la figure à l'écran
python demo/demo.py --image chemin/vers/00650.jpg --show
```

Pour chaque image, le dossier `demo_out/` reçoit : `<nom>_annotee.jpg` (image annotée),
`<nom>.json` (détections et indicateur métier) et `<nom>_demo.png` (entrée, annotée et sortie
métier côte à côte). Format du JSON :

```json
{
  "image": "00650.jpg", "width": 1360, "height": 800,
  "detections": [{"class_id": 3, "class_name": "Limite 60", "score": 0.82,
                  "box_xyxy": [930.5, 489.0, 953.5, 513.2],
                  "box_yolo": [0.692673, 0.62637, 0.016896, 0.030198]}],
  "indicateur_metier": {"nb_panneaux": 1, "limite_vitesse_kmh": 60, "alerte_stop_ou_cedez": false}
}
```

Utiliser pour la démonstration des images **non vues à l'entraînement** (images 00600 à 00899 du
dossier *test* de GTSDB). Les données ne sont pas dans le dépôt (voir ci-dessous). Sans GPU, la
détection à 1280 px prend environ une seconde par image.

## Données et reproductibilité (ENF6)

| Jeu | Source | Usage |
|---|---|---|
| GTSRB (43 classes) | Kaggle, *meowmeowmeowmeowmeow/gtsrb-german-traffic-sign* | classification |
| GTSDB (étiquettes YOLO) | Kaggle, *icebearogo/german-traffic-sign-detection-gtsdb-dataset* | détection |

- **Graine** : 42 partout (NumPy, PyTorch, Ultralytics `seed=42, deterministic=True`). Les GPU
  restent non déterministes à environ ±1 point près.
- **Split GTSRB** : train / validation séparés **par séquence** (une même séquence de 30 images
  d'un panneau n'est jamais des deux côtés), stratifié par classe : 31 350 / 7 859. Le test
  officiel (12 630) n'est utilisé **qu'une fois**, à la fin.
- **Split GTSDB** : 600 images d'entraînement → 480 train / 120 val (`train_test_split` sur les
  noms triés, `test_size=0.2`, `random_state=42`) ; test de 300 images gelé.
- Standardisation : moyenne et écart-type calculés sur le train GTSRB uniquement
  (moyenne [0.3547, 0.3145, 0.3316], écart-type [0.2726, 0.2564, 0.2662]).
- Le code de chaque étape est dans `notebooks/` ; les hyperparamètres de détection sont dans
  `configs/`. Les poids de la démo (`weights/yolov8n_gtsdb.pt`) proviennent d'un réentraînement
  identique (mêmes réglages, même graine) des poids évalués dans le rapport.

## Limites

- Le jeu GTSDB utilisé n'annote qu'un panneau par image côté train et utilise une numérotation
  de classes différente côté test : voir le rapport.
- Les petits panneaux (< 32 px) sont les plus difficiles (rappel de localisation plus faible).
- Les résultats sont mesurés sur un jeu de validation de 120 images : écart de l'ordre de
  ±0.03 à 0.04 mAP d'une exécution à l'autre.
