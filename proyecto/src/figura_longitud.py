# Fig.: longitud de los mensajes (palabras) por intención. Escala de grises, ancho de columna IEEE.
# Uso: python figura_longitud.py <dataset_intenciones.csv> <salida.png>
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv(sys.argv[1])
df["palabras"] = df.texto.str.split().str.len()
ORDEN = ["precio", "disponibilidad", "pedido", "pago", "envio", "soporte", "reclamo", "otros"]
NOMBRE = {"precio": "Precio", "disponibilidad": "Disponibilidad", "pedido": "Pedido", "pago": "Pago",
          "envio": "Envío", "soporte": "Soporte", "reclamo": "Reclamo", "otros": "Otros"}
datos = [df.loc[df.intencion == c, "palabras"].values for c in ORDEN]
print(df.groupby("intencion").palabras.describe()[["count", "mean", "50%", "min", "max"]].loc[ORDEN].round(2))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, ax = plt.subplots(figsize=(3.3, 2.35), dpi=300)
bp = ax.boxplot(datos[::-1], orientation="horizontal", widths=0.55, patch_artist=True,
                medianprops={"color": "black", "linewidth": 1.4},
                boxprops={"facecolor": "#d9d9d9", "edgecolor": "#404040", "linewidth": 0.6},
                whiskerprops={"color": "#404040", "linewidth": 0.6}, capprops={"color": "#404040", "linewidth": 0.6},
                flierprops={"marker": "o", "markersize": 2.2, "markerfacecolor": "#808080", "markeredgewidth": 0})
ax.set_yticks(range(1, len(ORDEN) + 1), [NOMBRE[c] for c in ORDEN[::-1]])
ax.set_xlabel("Palabras por mensaje")
ax.set_xlim(0, df.palabras.max() + 1)
ax.set_xticks(range(0, int(df.palabras.max()) + 2, 2))
ax.xaxis.grid(True, color="#e0e0e0", linewidth=0.5)
ax.set_axisbelow(True)
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(sys.argv[2], dpi=300)
print("guardado", sys.argv[2])
