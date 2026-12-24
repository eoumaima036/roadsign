"""Reclassification optionnelle des boîtes détectées avec le ResNet18 fine-tuné sur GTSRB.

Recommandation du rapport : le détecteur localise le panneau, le classifieur GTSRB
(F1 macro validation 0.979) donne la classe. Nécessite torch + torchvision.
"""
import cv2
import numpy as np

from src.pipeline import NOMS, recalculer_indicateur

# statistiques du train GTSRB (le checkpoint contient aussi les valeurs exactes, en buffers)
MEAN = (0.3547, 0.3145, 0.3316)
STD = (0.2726, 0.2564, 0.2662)


def _construire():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import resnet18

    class PretrainedNet(nn.Module):
        def __init__(self, mean, std, n_classes=43, size=64):
            super().__init__()
            self.register_buffer('m_own', mean.view(1, 3, 1, 1))
            self.register_buffer('s_own', std.view(1, 3, 1, 1))
            self.register_buffer('m_in', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer('s_in', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.size = size
            self.net = resnet18(weights=None)      # les poids viennent du checkpoint
            self.net.fc = nn.Linear(512, n_classes)

        def forward(self, x):
            x = x * self.s_own + self.m_own
            x = (x - self.m_in) / self.s_in
            x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
            return self.net(x)

    return PretrainedNet(torch.tensor(MEAN), torch.tensor(STD))


class Reclasseur:
    def __init__(self, weights, device=None):
        import torch
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        etat = torch.load(weights, map_location=self.device, weights_only=False)
        if isinstance(etat, dict):
            self.model = _construire()
            self.model.load_state_dict(etat)
        else:
            self.model = etat
        self.model.to(self.device).eval()
        self.mean = np.array(MEAN, dtype=np.float32)
        self.std = np.array(STD, dtype=np.float32)

    def __call__(self, img_bgr, sortie):
        """Remplace class_id/class_name de chaque détection ; garde l'ancienne classe."""
        h, w = img_bgr.shape[:2]
        crops, ids = [], []
        for i, d in enumerate(sortie["detections"]):
            x1, y1, x2, y2 = [int(round(v)) for v in d["box_xyxy"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            c = cv2.cvtColor(cv2.resize(img_bgr[y1:y2, x1:x2], (32, 32)), cv2.COLOR_BGR2RGB)
            crops.append((c.astype(np.float32) / 255.0 - self.mean) / self.std)
            ids.append(i)
        if not crops:
            return sortie
        x = self.torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(self.device)
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(x), dim=1).cpu().numpy()
        for k, i in enumerate(ids):
            d = sortie["detections"][i]
            d["class_id_detecteur"] = d["class_id"]
            d["class_id"] = int(p[k].argmax())
            d["class_name"] = NOMS[d["class_id"]]
            d["score_classif"] = round(float(p[k].max()), 4)
        return recalculer_indicateur(sortie)
