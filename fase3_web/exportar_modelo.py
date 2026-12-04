"""Prepara el modelo E3 (BETO afinado) para publicarlo en Hugging Face Hub y ejecutarlo en el navegador.

1. Copia los archivos del modelo y pone los nombres de las ocho intenciones en config.json.
2. Exporta el modelo a ONNX (onnx/model.onnx), el formato que carga Transformers.js.
3. Comprueba con ONNX Runtime que el modelo exportado da las mismas predicciones que PyTorch en los 402 mensajes de
   prueba y guarda la comparación en verificacion_onnx.json, junto a este programa.

Uso: python exportar_modelo.py <modelo_entrenado> <predicciones_prueba_E3.csv> <carpeta_salida>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Orden de las etiquetas usado al entrenar este BETO en proyecto/src/entrenar.py.
CLASES = ("precio", "disponibilidad", "pedido", "pago", "envio", "soporte", "reclamo", "otros")
LONGITUD_MAXIMA = 64
LOTE = 64
ENTRADAS = ("input_ids", "attention_mask", "token_type_ids")

origen, ruta_predicciones, salida = (Path(a) for a in sys.argv[1:4])
(salida / "onnx").mkdir(parents=True, exist_ok=True)

config = json.loads((origen / "config.json").read_text(encoding="utf-8"))
config["id2label"] = {str(i): c for i, c in enumerate(CLASES)}
config["label2id"] = {c: i for i, c in enumerate(CLASES)}
(salida / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
for nombre in ("model.safetensors", "tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(origen / nombre, salida / nombre)

tokenizador = AutoTokenizer.from_pretrained(salida)
# La exportación usa la atención "eager", que se traza sin problemas; la comparación usa el modelo tal como se evaluó.
modelo_exportado = AutoModelForSequenceClassification.from_pretrained(salida, attn_implementation="eager",
                                                                      use_safetensors=True).eval()
modelo = AutoModelForSequenceClassification.from_pretrained(salida, use_safetensors=True).eval()


class SoloLogits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def tokenizar(textos):
    return tokenizador(textos, padding="max_length", truncation=True, max_length=LONGITUD_MAXIMA, return_tensors="pt")


ejemplo = tokenizar(["hola amiga, a cuánto el par?"])
ejes = {n: {0: "batch_size", 1: "sequence_length"} for n in ENTRADAS}
ejes["logits"] = {0: "batch_size"}
ruta_onnx = salida / "onnx" / "model.onnx"
with torch.no_grad():
    torch.onnx.export(SoloLogits(modelo_exportado), tuple(ejemplo[n] for n in ENTRADAS), str(ruta_onnx),
                      input_names=list(ENTRADAS), output_names=["logits"], dynamic_axes=ejes, opset_version=17,
                      dynamo=False)

predicciones = pd.read_csv(ruta_predicciones)
textos = predicciones["texto"].tolist()
sesion = ort.InferenceSession(str(ruta_onnx), providers=["CPUExecutionProvider"])
prob_torch, prob_onnx = [], []
for i in range(0, len(textos), LOTE):
    entrada = tokenizar(textos[i:i + LOTE])
    with torch.no_grad():
        prob_torch.append(SoloLogits(modelo)(*(entrada[n] for n in ENTRADAS)).softmax(-1).numpy())
    logits = sesion.run(["logits"], {n: entrada[n].numpy().astype(np.int64) for n in ENTRADAS})[0]
    prob_onnx.append(torch.from_numpy(logits).softmax(-1).numpy())
prob_torch, prob_onnx = np.concatenate(prob_torch), np.concatenate(prob_onnx)
clase_torch = [CLASES[i] for i in prob_torch.argmax(1)]
clase_onnx = [CLASES[i] for i in prob_onnx.argmax(1)]

resultado = {
    "mensajes": len(textos),
    "onnx_igual_a_pytorch": int(sum(a == b for a, b in zip(clase_onnx, clase_torch))),
    "onnx_igual_a_evaluacion": int(sum(a == b for a, b in zip(clase_onnx, predicciones["E3"]))),
    "diferencia_maxima_probabilidad": float(np.abs(prob_onnx - prob_torch).max()),
    "exactitud_onnx": float(np.mean([a == b for a, b in zip(clase_onnx, predicciones["real"])])),
    "derivados_onnx": int((prob_onnx.max(1) < 0.93).sum()),
    "tamano_onnx_mb": round(ruta_onnx.stat().st_size / 2 ** 20, 1),
}
Path(__file__).with_name("verificacion_onnx.json").write_text(json.dumps(resultado, indent=2) + "\n", encoding="utf-8")
print(json.dumps(resultado, indent=2))
