# Clasificación de intenciones en mensajes de clientes de MYPEs por WhatsApp (Trujillo, 2026)

Código, dataset y resultados de la investigación formativa "Implementación de aprendizaje automático para la
clasificación de intenciones en mensajes de clientes de MYPEs por WhatsApp, Trujillo, 2026" (curso de
Inteligencia Artificial II, Escuela de Informática, Universidad Nacional de Trujillo).

El clasificador asigna cada mensaje a una de ocho intenciones: precio, disponibilidad, pedido, pago, envío,
soporte, reclamo u otros. Se compararon tres configuraciones y se desplegó la mejor (BETO afinado):

| Configuración | Representación y algoritmo | F1 macro en prueba |
|---|---|---|
| E1 | TF-IDF de palabras + Naïve Bayes multinomial | 44,1 % |
| E2 | TF-IDF de palabras y caracteres + SVM lineal | 74,5 % |
| E3 | Ajuste fino de BETO (`dccuchile/bert-base-spanish-wwm-cased`) | 78,2 % |

- Aplicación web (el modelo corre en el navegador): <https://huggingface.co/spaces/Jerseypv/clasificador-intenciones-mype>
- Modelo en Hugging Face Hub: <https://huggingface.co/Jerseypv/beto-intenciones-mype>
- Dataset: [`proyecto/data/dataset_intenciones.csv`](proyecto/data/dataset_intenciones.csv)

## Estructura

```
proyecto/
  data/dataset_intenciones.csv      3 000 mensajes semisintéticos (texto, intención, plantilla)
  src/generar_dataset.py            genera el dataset a partir de 218 plantillas (semilla 42)
  src/entrenar.py                   partición por plantilla, entrenamiento y evaluación de E1, E2 y E3
  src/analisis_complementario.py    bootstrap del F1 macro, McNemar y umbral de confianza
  src/bootstrap_plantillas.py       intervalo de confianza remuestreando plantillas
  src/figura_longitud.py            figura de longitud de los mensajes por intención
  resultados/                       métricas, matrices de confusión, curvas y predicciones de prueba
fase3_web/
  exportar_modelo.py                exportación a ONNX y comprobación contra PyTorch
  modelo_hub/README.md              tarjeta del modelo en Hugging Face Hub
  space/                            aplicación web (HTML, CSS y JavaScript con Transformers.js)
  pruebas_navegador.py              pruebas funcionales, de consistencia y de tiempo en Chrome
  resultados_pruebas_nube.json      resultado de las pruebas contra el Space publicado
```

## Reproducir

Se usó Python 3.11 con PyTorch 2.11, Transformers 5.22, scikit-learn 1.9, pandas 3.1 y SciPy 1.17.

```powershell
python proyecto/src/generar_dataset.py proyecto/data/dataset_intenciones.csv
python proyecto/src/entrenar.py proyecto/data/dataset_intenciones.csv proyecto/resultados
python proyecto/src/analisis_complementario.py proyecto $HOME/IA2_modelos/beto_intenciones proyecto/resultados
python proyecto/src/bootstrap_plantillas.py proyecto
```

`entrenar.py` guarda el modelo BETO seleccionado en `~/IA2_modelos/beto_intenciones` (unos 420 MB, fuera del
repositorio; la versión publicada está en Hugging Face Hub). La aplicación web y su despliegue se describen en
[`fase3_web/README.md`](fase3_web/README.md).

## Limitaciones

Los mensajes son semisintéticos: se generaron con plantillas redactadas por los autores y no contienen datos
personales. Las métricas miden la generalización a frases no vistas, no el desempeño con clientes reales; antes de
usar el modelo en un negocio debe validarse con mensajes reales anonimizados.
