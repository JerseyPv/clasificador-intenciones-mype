# -*- coding: utf-8 -*-
"""Entrena y valida las tres configuraciones del clasificador de intenciones.

E1: TF-IDF de palabras + Naïve Bayes multinomial (línea base)
E2: TF-IDF de palabras y n-gramas de caracteres + SVM lineal
E3: ajuste fino de BETO (dccuchile/bert-base-spanish-wwm-cased)

Uso: python entrenar.py <dataset.csv> <carpeta_resultados>
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

SEMILLA = 42
CLASES = ["precio", "disponibilidad", "pedido", "pago", "envio", "soporte", "reclamo", "otros"]
BETO = "dccuchile/bert-base-spanish-wwm-cased"
# El modelo afinado (~420 MB) se guarda fuera de OneDrive para no sincronizarlo
MODELO_DIR = Path.home() / "IA2_modelos" / "beto_intenciones"

torch.manual_seed(SEMILLA)
np.random.seed(SEMILLA)


# ------------------------------------------------------------------ datos
def cargar_y_particionar(ruta):
    """Partición estratificada por intención y agrupada por plantilla (≈70/15/15 %).

    Todas las variantes de una misma plantilla quedan en un solo subconjunto, de
    modo que la validación y la prueba contienen formas de expresar la intención
    que el modelo no vio durante el entrenamiento.
    """
    df = pd.read_csv(ruta)
    rng = np.random.default_rng(SEMILLA)
    destino = {}
    for _, grupo in df.groupby("intencion"):
        conteo = grupo.plantilla.value_counts()
        plantillas = list(conteo.index)
        rng.shuffle(plantillas)
        total, acumulado = conteo.sum(), 0
        for pl in plantillas:
            frac = acumulado / total
            destino[pl] = "entren" if frac < 0.70 else ("valid" if frac < 0.85 else "prueba")
            acumulado += conteo[pl]
    parte = df.plantilla.map(destino)
    return df[parte == "entren"], df[parte == "valid"], df[parte == "prueba"]


# ------------------------------------------------------------------ E1 y E2
def crear_e1(alpha):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)),
        ("nb", MultinomialNB(alpha=alpha)),
    ])


def crear_e2(c):
    caracteristicas = FeatureUnion([
        ("palabras", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(lowercase=True, strip_accents="unicode", analyzer="char_wb",
                                       ngram_range=(2, 5), sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", caracteristicas),
                     ("svm", LinearSVC(C=c, class_weight="balanced", random_state=SEMILLA))])


def elegir_hiperparametro(crear, valores, entren, valid):
    """Elige el valor que maximiza el F1 macro en el conjunto de validación."""
    mejor = None
    for v in valores:
        modelo = crear(v).fit(entren.texto, entren.intencion)
        f1 = precision_recall_fscore_support(valid.intencion, modelo.predict(valid.texto), average="macro")[2]
        print(f"  valor={v}: F1 macro en validación = {f1:.4f}")
        if mejor is None or f1 > mejor[1]:
            mejor = (v, f1)
    return mejor


def validacion_cruzada(crear, valor, datos):
    """Validación cruzada estratificada y agrupada por plantilla (5 particiones) sobre entrenamiento + validación."""
    kf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    f1 = cross_val_score(crear(valor), datos.texto, datos.intencion, groups=datos.plantilla, cv=kf,
                         scoring="f1_macro")
    return float(f1.mean()), float(f1.std())


def latencia_sklearn(modelo, textos, repeticiones=300):
    """Tiempo promedio de inferencia por mensaje, de uno en uno (ms)."""
    muestra = list(textos[:repeticiones])
    inicio = time.perf_counter()
    for t in muestra:
        modelo.predict([t])
    return (time.perf_counter() - inicio) / len(muestra) * 1000


# ------------------------------------------------------------------ E3: BETO
def tensores(tok, textos, etiquetas=None, largo=64):
    enc = tok(list(textos), padding="max_length", truncation=True, max_length=largo, return_tensors="pt")
    partes = [enc["input_ids"], enc["attention_mask"]]
    if etiquetas is not None:
        partes.append(torch.tensor([CLASES.index(e) for e in etiquetas]))
    return TensorDataset(*partes)


@torch.no_grad()
def predecir_beto(modelo, cargador, disp):
    modelo.eval()
    pred = []
    for lote in cargador:
        ids, mask = lote[0].to(disp), lote[1].to(disp)
        pred.extend(modelo(input_ids=ids, attention_mask=mask).logits.argmax(-1).cpu().tolist())
    return [CLASES[i] for i in pred]


def entrenar_beto(entren, valid, salida, epocas=4, lote=32, lr=3e-5):
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(BETO)
    modelo = AutoModelForSequenceClassification.from_pretrained(BETO, num_labels=len(CLASES)).to(disp)

    dl_entren = DataLoader(tensores(tok, entren.texto, entren.intencion), batch_size=lote, shuffle=True,
                           generator=torch.Generator().manual_seed(SEMILLA))
    dl_valid = DataLoader(tensores(tok, valid.texto), batch_size=64)

    optim = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.01)
    pasos = epocas * len(dl_entren)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * pasos), pasos)

    historia, mejor_f1 = [], -1
    for ep in range(1, epocas + 1):
        modelo.train()
        perdida_total, inicio = 0.0, time.perf_counter()
        for ids, mask, y in dl_entren:
            ids, mask, y = ids.to(disp), mask.to(disp), y.to(disp)
            perdida = modelo(input_ids=ids, attention_mask=mask, labels=y).loss
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            perdida_total += perdida.item()
        pred = predecir_beto(modelo, dl_valid, disp)
        acc = accuracy_score(valid.intencion, pred)
        f1 = precision_recall_fscore_support(valid.intencion, pred, average="macro")[2]
        historia.append({"epoca": ep, "perdida": perdida_total / len(dl_entren), "exactitud_val": acc,
                         "f1_macro_val": f1, "segundos": time.perf_counter() - inicio})
        print(f"  época {ep}: pérdida={historia[-1]['perdida']:.4f}  exactitud_val={acc:.4f}  F1_val={f1:.4f}")
        if f1 > mejor_f1:  # se conserva el modelo de la mejor época
            mejor_f1 = f1
            modelo.save_pretrained(MODELO_DIR)
            tok.save_pretrained(MODELO_DIR)

    modelo = AutoModelForSequenceClassification.from_pretrained(MODELO_DIR).to(disp)
    return modelo, tok, disp, historia


@torch.no_grad()
def latencia_beto(modelo, tok, textos, disp, repeticiones=200):
    modelo.eval()
    muestra = list(textos[:repeticiones])
    for t in muestra[:10]:  # calentamiento
        modelo(**tok(t, return_tensors="pt").to(disp))
    if disp.type == "cuda":
        torch.cuda.synchronize()
    inicio = time.perf_counter()
    for t in muestra:
        modelo(**tok(t, return_tensors="pt").to(disp))
    if disp.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - inicio) / len(muestra) * 1000


# ------------------------------------------------------------------ evaluación
def evaluar(nombre, y_real, y_pred, salida):
    p, r, f1, _ = precision_recall_fscore_support(y_real, y_pred, average="macro", zero_division=0)
    reporte = classification_report(y_real, y_pred, labels=CLASES, output_dict=True, zero_division=0)
    mc = confusion_matrix(y_real, y_pred, labels=CLASES)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ConfusionMatrixDisplay(mc, display_labels=CLASES).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_xlabel("Intención predicha")
    ax.set_ylabel("Intención real")
    fig.tight_layout()
    fig.savefig(salida / f"matriz_confusion_{nombre}.png", dpi=200)
    plt.close(fig)
    return {"exactitud": accuracy_score(y_real, y_pred), "precision_macro": p, "exhaustividad_macro": r,
            "f1_macro": f1, "por_clase": {c: reporte[c] for c in CLASES}, "matriz_confusion": mc.tolist()}


def main(ruta_dataset, carpeta):
    salida = Path(carpeta)
    salida.mkdir(parents=True, exist_ok=True)
    entren, valid, prueba = cargar_y_particionar(ruta_dataset)
    print(f"Entrenamiento={len(entren)}  Validación={len(valid)}  Prueba={len(prueba)}")
    res = {"particion": {"entrenamiento": len(entren), "validacion": len(valid), "prueba": len(prueba)},
           "distribucion": {n: d.intencion.value_counts().to_dict()
                            for n, d in [("entrenamiento", entren), ("validacion", valid), ("prueba", prueba)]},
           "plantillas": {n: int(d.plantilla.nunique())
                          for n, d in [("entrenamiento", entren), ("validacion", valid), ("prueba", prueba)]}}

    for nombre, crear, valores in [("E1", crear_e1, [0.01, 0.05, 0.1, 0.5, 1.0]),
                                   ("E2", crear_e2, [0.1, 0.5, 1.0, 2.0])]:
        print(f"{nombre}: selección del hiperparámetro")
        valor, f1_val = elegir_hiperparametro(crear, valores, entren, valid)
        cv_media, cv_desv = validacion_cruzada(crear, valor, pd.concat([entren, valid]))
        inicio = time.perf_counter()
        modelo = crear(valor).fit(entren.texto, entren.intencion)
        t_entren = time.perf_counter() - inicio
        r = evaluar(nombre, prueba.intencion, modelo.predict(prueba.texto), salida)
        r.update({"hiperparametro": valor, "f1_macro_val": f1_val, "cv_f1_media": cv_media, "cv_f1_desv": cv_desv,
                  "segundos_entrenamiento": t_entren, "latencia_ms_cpu": latencia_sklearn(modelo, prueba.texto.values)})
        res[nombre] = r
        print(f"{nombre}: prueba F1 macro={r['f1_macro']:.4f}  exactitud={r['exactitud']:.4f}")

    print("E3: ajuste fino de BETO")
    inicio = time.perf_counter()
    modelo, tok, disp, historia = entrenar_beto(entren, valid, salida)
    t_entren = time.perf_counter() - inicio
    pred = predecir_beto(modelo, DataLoader(tensores(tok, prueba.texto), batch_size=64), disp)
    r = evaluar("E3", prueba.intencion, pred, salida)
    r.update({"historia": historia, "segundos_entrenamiento": t_entren,
              "latencia_ms_gpu": latencia_beto(modelo, tok, prueba.texto.values, disp),
              "latencia_ms_cpu": latencia_beto(modelo.cpu(), tok, prueba.texto.values, torch.device("cpu"), 100),
              "parametros": sum(p.numel() for p in modelo.parameters()),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    res["E3"] = r
    print(f"E3: prueba F1 macro={r['f1_macro']:.4f}  exactitud={r['exactitud']:.4f}")

    # Curvas de entrenamiento de BETO
    ep = [h["epoca"] for h in historia]
    fig, ax1 = plt.subplots(figsize=(6, 3.6))
    ax1.plot(ep, [h["perdida"] for h in historia], "o-", label="Pérdida de entrenamiento")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida (entropía cruzada)")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["f1_macro_val"] for h in historia], "s--", color="tab:orange", label="F1 macro en validación")
    ax2.set_ylabel("F1 macro")
    fig.legend(loc="center right", bbox_to_anchor=(0.88, 0.5))
    ax1.set_xticks(ep)
    fig.tight_layout()
    fig.savefig(salida / "curvas_beto.png", dpi=200)
    plt.close(fig)

    with open(salida / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    pd.DataFrame({"texto": prueba.texto, "real": prueba.intencion, "E3": pred}).to_csv(
        salida / "predicciones_prueba_E3.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
