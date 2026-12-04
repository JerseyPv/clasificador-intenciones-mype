---
title: Clasificador de intenciones MYPE
emoji: 💬
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
license: cc-by-4.0
short_description: Intenciones de clientes de MYPEs con BETO, en el navegador
models:
  - Jerseypv/beto-intenciones-mype
---

# Clasificador de intenciones para MYPEs

Prototipo de la investigación formativa "Implementación de aprendizaje automático para la clasificación de
intenciones en mensajes de clientes de MYPEs por WhatsApp, Trujillo, 2026" (Inteligencia Artificial II, Escuela de
Informática, Universidad Nacional de Trujillo).

La página descarga el modelo [Jerseypv/beto-intenciones-mype](https://huggingface.co/Jerseypv/beto-intenciones-mype)
(BETO afinado, exportado a ONNX) y lo ejecuta en el navegador con
[Transformers.js](https://huggingface.co/docs/transformers.js). Los mensajes no salen del equipo del usuario. La
primera visita descarga unos 420 MB, que el navegador guarda para las siguientes.

Cada mensaje se asigna a una de ocho intenciones: precio, disponibilidad, pedido, pago, envío, soporte, reclamo u
otros. Los pagos y reclamos se marcan como prioridad alta, y los mensajes con confianza menor que 0,93 se derivan a una
persona.

Código y dataset: <https://github.com/JerseyPv/clasificador-intenciones-mype>
