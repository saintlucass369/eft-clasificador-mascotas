"""Prototipo de clasificación de razas · EFT TLY1102

Uso:
    python predict.py ruta/a/foto.jpg [otra_foto.jpg ...]

Carga el modelo final que eligió el notebook (models/config_modelo_final.json)
y entrega la raza predicha, el top-3 y la decisión: ficha automática o revisión humana.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from PIL import Image
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent
CFG = json.load(open(ROOT / "models" / "config_modelo_final.json", encoding="utf-8"))


class PetCNN(nn.Module):
    """Misma arquitectura que en el notebook (sección 5.2)."""
    def __init__(self, n_cls=6, p1=0.0, p2=0.0):
        super().__init__()
        def bloque(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), pool)
        self.features = nn.Sequential(bloque(3, 32, nn.MaxPool2d(2)), bloque(32, 64, nn.MaxPool2d(2)),
                                      bloque(64, 128, nn.MaxPool2d(2)), bloque(128, 256, nn.AdaptiveAvgPool2d(2)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(p1), nn.Linear(256 * 4, 128), nn.BatchNorm1d(128),
                                        nn.ReLU(), nn.Dropout(p2), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.classifier(self.features(x))


def cargar_modelo():
    n = len(CFG["clases"])
    if CFG["tipo"] == "tl":
        m = resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n)
    else:
        m = PetCNN(n)
    m.load_state_dict(torch.load(ROOT / "models" / CFG["archivo_pesos"], map_location="cpu"))
    return m.eval()


def preprocesar(ruta):
    size = CFG["img_size_carga"]
    img = Image.open(ruta).convert("RGB").resize((size, size), Image.BILINEAR)
    x = T.functional.pil_to_tensor(img).unsqueeze(0)
    pasos = [T.CenterCrop(CFG["recorte"])] if CFG["recorte"] else []
    pasos += [T.ToDtype(torch.float32, scale=True), T.Normalize(CFG["mean"], CFG["std"])]
    return T.Compose(pasos)(x)


@torch.no_grad()
def predecir_raza(ruta, modelo):
    p = F.softmax(modelo(preprocesar(ruta)), 1)[0]
    top = torch.argsort(p, descending=True)[:3].tolist()
    conf = float(p[top[0]])
    return {
        "raza": CFG["clases"][top[0]],
        "confianza": round(conf, 3),
        "top3": [(CFG["clases"][i], round(float(p[i]), 3)) for i in top],
        "decision": "ficha automática" if conf >= CFG["umbral_revision_humana"] else "revisión humana",
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    modelo = cargar_modelo()
    print(f"Modelo: {CFG['modelo']} | umbral de revisión humana: {CFG['umbral_revision_humana']:.2f}")
    for ruta in sys.argv[1:]:
        r = predecir_raza(ruta, modelo)
        top3 = ", ".join(f"{c} {p:.0%}" for c, p in r["top3"])
        print(f"{ruta}: {r['raza']} ({r['confianza']:.0%}) -> {r['decision']}  [top-3: {top3}]")
