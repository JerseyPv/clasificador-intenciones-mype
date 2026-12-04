# IC 95 % del F1 macro remuestreando plantillas (bootstrap por conglomerados) y conteo de plantillas con errores.
# Uso: python bootstrap_plantillas.py <carpeta proyecto>
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PROY = Path(sys.argv[1])
sys.path.insert(0, str(PROY / "src"))
import entrenar as E

entren, valid, prueba = E.cargar_y_particionar(PROY / "data" / "dataset_intenciones.csv")
pred3 = pd.read_csv(PROY / "resultados" / "predicciones_prueba_E3.csv").E3.to_numpy()
pred2 = E.crear_e2(1.0).fit(entren.texto, entren.intencion).predict(prueba.texto)
y = prueba.intencion.to_numpy()
pl = prueba.plantilla.to_numpy()

err = pd.DataFrame({"pl": pl, "ok3": pred3 == y, "ok2": pred2 == y})
por_pl = err.groupby("pl").agg(n=("ok3", "size"), err3=("ok3", lambda s: int((~s).sum())), err2=("ok2", lambda s: int((~s).sum())))
print("plantillas de prueba", len(por_pl))
print("plantillas con algún error E3:", int((por_pl.err3 > 0).sum()), " con >=50% de error:", int((por_pl.err3 >= por_pl.n / 2).sum()))
print("plantillas con algún error E2:", int((por_pl.err2 > 0).sum()), " con >=50% de error:", int((por_pl.err2 >= por_pl.n / 2).sum()))
print(por_pl.sort_values("err3", ascending=False).head(10))

# Bootstrap por conglomerados estratificado por intención (se remuestrean plantillas dentro de cada intención)
rng = np.random.default_rng(42)
grupos = {c: [np.where(pl == p)[0] for p in np.unique(pl[y == c])] for c in np.unique(y)}
f2, f3, d = [], [], []
for _ in range(2000):
    idx = np.concatenate([g[j] for c, g in grupos.items() for j in rng.integers(0, len(g), len(g))])
    a = f1_score(y[idx], pred2[idx], average="macro", zero_division=0)
    b = f1_score(y[idx], pred3[idx], average="macro", zero_division=0)
    f2.append(a); f3.append(b); d.append(b - a)
pc = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
res = {"E2_ic95_plantillas": pc(f2), "E3_ic95_plantillas": pc(f3), "dif_ic95_plantillas": pc(d),
       "prob_E3_mayor": float(np.mean(np.array(d) > 0)),
       "plantillas_por_intencion_prueba": {c: len(g) for c, g in grupos.items()}}
print(json.dumps(res, indent=1, ensure_ascii=False))
