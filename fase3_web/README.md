# Aplicación web del clasificador (Transformers.js)

El modelo seleccionado (E3, BETO afinado) se publicó en Hugging Face Hub y se ejecuta en el navegador del usuario con
[Transformers.js](https://huggingface.co/docs/transformers.js) y ONNX Runtime Web. La página es un Space estático de
Hugging Face, que se aloja gratis: no hay un servidor que ejecute el modelo y los mensajes no salen del equipo.

- Aplicación: <https://huggingface.co/spaces/Jerseypv/clasificador-intenciones-mype>
  (dirección directa: <https://jerseypv-clasificador-intenciones-mype.static.hf.space>)
- Modelo: <https://huggingface.co/Jerseypv/beto-intenciones-mype>

| Archivo | Contenido |
|---|---|
| `exportar_modelo.py` | Exporta E3 a ONNX y comprueba que da las mismas predicciones que PyTorch |
| `verificacion_onnx.json` | Resultado de esa comprobación con los 402 mensajes de prueba |
| `modelo_hub/README.md` | Tarjeta del modelo publicada en Hugging Face Hub |
| `space/` | Archivos del Space: `index.html`, `app.js`, `estilos.css` y `README.md` (configuración) |
| `pruebas_navegador.py` | Pruebas de la aplicación desplegada en Chrome sin ventana |
| `resultados_pruebas_nube.json` | Resultado de las pruebas contra el Space publicado |

## Publicar

Con una sesión de Hugging Face iniciada (`hf auth login`) y el modelo entrenado en `~/IA2_modelos/beto_intenciones`:

```powershell
python exportar_modelo.py $HOME/IA2_modelos/beto_intenciones ../proyecto/resultados/predicciones_prueba_E3.csv $HOME/IA2_modelos/beto_intenciones_hub
Copy-Item modelo_hub/README.md $HOME/IA2_modelos/beto_intenciones_hub/
hf repos create <usuario>/beto-intenciones-mype --type model --public
hf upload <usuario>/beto-intenciones-mype $HOME/IA2_modelos/beto_intenciones_hub . --repo-type model
hf repos create <usuario>/clasificador-intenciones-mype --type space --sdk static --public
hf upload <usuario>/clasificador-intenciones-mype space . --repo-type space
```

`exportar_modelo.py` necesita PyTorch, Transformers, ONNX Runtime, `onnx` y `onnxscript`. Si se usa otro usuario,
hay que cambiar `MODELO_ID` en `space/app.js`.

Para probar la página en local basta un servidor de archivos estáticos:

```powershell
python -m http.server 8000 --directory space
```

## Pruebas

```powershell
python pruebas_navegador.py https://jerseypv-clasificador-intenciones-mype.static.hf.space/ ../proyecto/resultados/predicciones_prueba_E3.csv resultados_pruebas_nube.json
```

El programa abre la página en Chrome sin ventana con un perfil vacío y mide la carga del modelo en la primera visita y
con caché. Después ejecuta 12 casos funcionales y clasifica los 402 mensajes de prueba en lotes de 64 para comparar
las predicciones con las del modelo evaluado. También mide la inferencia de un mensaje a la vez y comprueba que la
página no hace solicitudes a la red mientras clasifica. Requiere Google Chrome y los paquetes `pandas` y `websockets`.
