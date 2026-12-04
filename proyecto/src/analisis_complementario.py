# Análisis complementarios de la sección de Resultados.
# Uso: python analisis_complementario.py <carpeta proyecto> <carpeta del modelo BETO> <carpeta de salida>
# 1) IC 95 % bootstrap del F1 macro (E1, E2, E3) y de la diferencia E3 - E2.
# 2) Prueba de McNemar exacta E2 vs E3.
# 3) Umbral de confianza de BETO: cobertura y exactitud (umbral elegido en validación, aplicado en prueba).
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROY = Path(sys.argv[1])
MODELO = Path(sys.argv[2])
SALIDA = Path(sys.argv[3])
SALIDA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROY / "src"))
import entrenar as E

entren, valid, prueba = E.cargar_y_particionar(PROY / "data" / "dataset_intenciones.csv")
y = prueba.intencion.to_numpy()
pred = {
    "E1": E.crear_e1(0.01).fit(entren.texto, entren.intencion).predict(prueba.texto),
    "E2": E.crear_e2(1.0).fit(entren.texto, entren.intencion).predict(prueba.texto),
}

disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODELO, local_files_only=True)
modelo = AutoModelForSequenceClassification.from_pretrained(MODELO, local_files_only=True).to(disp).eval()


@torch.no_grad()
def probabilidades(textos):
    salida = []
    for ids, mask in DataLoader(E.tensores(tok, textos), batch_size=64):
        salida.append(modelo(input_ids=ids.to(disp), attention_mask=mask.to(disp)).logits.softmax(-1).cpu())
    return torch.cat(salida).numpy()


p_val, p_test = probabilidades(valid.texto), probabilidades(prueba.texto)
clases = np.array(E.CLASES)
pred["E3"] = clases[p_test.argmax(1)]
res = {k: {"f1_macro": f1_score(y, v, average="macro"), "exactitud": accuracy_score(y, v)} for k, v in pred.items()}

# 1) Bootstrap pareado
rng = np.random.default_rng(42)
B, n = 2000, len(y)
boot = {k: [] for k in pred}
dif = []
for _ in range(B):
    i = rng.integers(0, n, n)
    f = {k: f1_score(y[i], v[i], average="macro", zero_division=0) for k, v in pred.items()}
    for k in pred:
        boot[k].append(f[k])
    dif.append(f["E3"] - f["E2"])
for k in pred:
    res[k]["f1_ic95"] = [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]
res["dif_E3_E2"] = {"media": float(np.mean(dif)), "ic95": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
                    "prob_E3_mayor": float(np.mean(np.array(dif) > 0))}

# 2) McNemar exacta sobre aciertos
a2, a3 = pred["E2"] == y, pred["E3"] == y
b, c = int(np.sum(a2 & ~a3)), int(np.sum(~a2 & a3))
res["mcnemar_E2_E3"] = {"solo_E2_acierta": b, "solo_E3_acierta": c,
                        "p_valor": float(binomtest(min(b, c), b + c, 0.5).pvalue)}
res["reclamo_recall"] = {k: float(np.mean(v[y == "reclamo"] == "reclamo")) for k, v in pred.items()}


# 3) Umbral de confianza
def curva(p, real):
    conf, pr = p.max(1), clases[p.argmax(1)]
    filas = []
    for t in np.round(np.arange(0.30, 0.995, 0.01), 2):
        m = conf >= t
        filas.append({"umbral": float(t), "cobertura": float(m.mean()),
                      "exactitud_cubiertos": float((pr[m] == real[m]).mean()) if m.any() else float("nan"),
                      "errores_derivados": float(((pr != real) & ~m).sum() / max((pr != real).sum(), 1))})
    return filas


cv, ct = curva(p_val, valid.intencion.to_numpy()), curva(p_test, y)
objetivo = 0.90
elegido = next((f for f in cv if f["exactitud_cubiertos"] >= objetivo), cv[-1])
t = elegido["umbral"]
en_prueba = next(f for f in ct if f["umbral"] == t)
conf_t = p_test.max(1)
m = conf_t >= t
res["umbral"] = {"criterio": f"menor umbral con exactitud >= {objetivo:.0%} en validación", "umbral": t,
                 "validacion": elegido, "prueba": en_prueba,
                 "f1_macro_cubiertos_prueba": float(f1_score(y[m], pred["E3"][m], average="macro")),
                 "derivados_por_clase_prueba": {c: int(((~m) & (y == c)).sum()) for c in E.CLASES},
                 "confianza_media_aciertos": float(conf_t[pred["E3"] == y].mean()),
                 "confianza_media_errores": float(conf_t[pred["E3"] != y].mean())}

fig, ax = plt.subplots(figsize=(6, 3.6))
u = [f["umbral"] for f in ct]
ax.plot(u, [f["cobertura"] for f in ct], "-", label="Cobertura (mensajes respondidos)")
ax.plot(u, [f["exactitud_cubiertos"] for f in ct], "--", color="tab:orange", label="Exactitud en los respondidos")
ax.plot(u, [f["errores_derivados"] for f in ct], ":", color="tab:green", label="Errores derivados a una persona")
ax.axvline(t, color="gray", lw=0.8)
ax.text(t + 0.01, 0.05, f"umbral = {t:.2f}", fontsize=8, color="gray")
ax.set_xlabel("Umbral de confianza (probabilidad softmax máxima)")
ax.set_ylabel("Proporción")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(SALIDA / "umbral_confianza_E3.png", dpi=200)
plt.close(fig)

json.dump(res, open(SALIDA / "analisis_complementario.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False, indent=1, default=float))
