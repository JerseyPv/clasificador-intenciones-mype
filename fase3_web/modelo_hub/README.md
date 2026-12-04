---
language: es
license: cc-by-4.0
library_name: transformers
pipeline_tag: text-classification
base_model: dccuchile/bert-base-spanish-wwm-cased
tags:
  - intent-classification
  - whatsapp
  - onnx
  - transformers.js
---

# BETO afinado para clasificar intenciones de clientes de MYPEs

Modelo de la investigación formativa "Implementación de aprendizaje automático para la clasificación de intenciones
en mensajes de clientes de MYPEs por WhatsApp, Trujillo, 2026" (curso de Inteligencia Artificial II, Escuela de
Informática, Universidad Nacional de Trujillo). Es
[BETO](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased) con ajuste fino para asignar cada mensaje a una
de ocho intenciones: `precio`, `disponibilidad`, `pedido`, `pago`, `envio`, `soporte`, `reclamo` u `otros`.

Demo en el navegador: <https://huggingface.co/spaces/Jerseypv/clasificador-intenciones-mype>

## Resultados

Evaluado con 402 mensajes generados a partir de 28 plantillas que el modelo no vio al entrenar:

| Indicador | Valor |
|---|---|
| F1 macro | 78,2 % |
| Exactitud | 81,6 % |
| Exhaustividad en reclamos | 16 de 24 |

Si la probabilidad máxima es menor que 0,93, se recomienda derivar el mensaje a una persona. Con ese umbral el
modelo respondió el 77,9 % de los mensajes de prueba con una exactitud de 89,1 %.

## Uso

En Python, con Transformers:

```python
from transformers import pipeline

clasificador = pipeline("text-classification", model="Jerseypv/beto-intenciones-mype", top_k=None)
print(clasificador("ya te yapeé")[0])
```

En el navegador, con [Transformers.js](https://huggingface.co/docs/transformers.js), se usa `onnx/model.onnx`, la
exportación a ONNX del mismo modelo. En los 402 mensajes de prueba da las mismas predicciones que el modelo en
PyTorch (diferencia máxima de probabilidad: 3,4 × 10⁻⁶).

## Datos y limitaciones

Los mensajes de entrenamiento y prueba son semisintéticos: se generaron con plantillas escritas por los autores a
partir del lenguaje de los clientes de comercios de Trujillo y no contienen datos personales. Las métricas miden la
generalización a frases no vistas, no el desempeño con clientes reales; antes de usar el modelo en un negocio hay que
validarlo con mensajes reales anonimizados. El código y el dataset están en
<https://github.com/JerseyPv/clasificador-intenciones-mype>.
