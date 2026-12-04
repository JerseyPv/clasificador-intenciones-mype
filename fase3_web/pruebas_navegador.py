"""Pruebas de la aplicación web desplegada, ejecutadas en Chrome sin ventana mediante el protocolo DevTools.

Mide la carga del modelo (primera visita y visita con caché), ejecuta los casos funcionales, envía los 402 mensajes de
prueba en lotes de 64 para comprobar que el navegador da las mismas predicciones que el modelo evaluado, mide el tiempo
de inferencia por mensaje y registra las solicitudes de red que hace la página mientras clasifica.

Uso: python pruebas_navegador.py <url_app> <predicciones_prueba_E3.csv> <salida.json>
Requiere Google Chrome y el paquete websockets.
"""
import asyncio
import datetime
import itertools
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

import pandas as pd
import websockets

URL, PRED, SALIDA = sys.argv[1], pd.read_csv(sys.argv[2]), sys.argv[3]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PUERTO = 9334
LOTE = 64
ORDEN = {"alta": 0, "media": 1, "baja": 2}
EJEMPLOS_UI = [0, 6, 3, 5, 1]  # precio, reclamo, pago, soporte y disponibilidad en EJEMPLOS de app.js


class DevTools:
    """Cliente mínimo del protocolo DevTools que guarda los eventos con su instante de llegada."""

    def __init__(self, ws):
        self.ws, self.ids, self.pendientes, self.eventos = ws, itertools.count(1), {}, []
        self.lector = asyncio.create_task(self._leer())

    async def _leer(self):
        async for crudo in self.ws:
            msg = json.loads(crudo)
            if "id" in msg:
                futuro = self.pendientes.pop(msg["id"], None)
                if futuro:
                    futuro.set_result(msg)
            else:
                self.eventos.append((time.perf_counter(), msg))

    async def __call__(self, metodo, **params):
        ident = next(self.ids)
        futuro = asyncio.get_running_loop().create_future()
        self.pendientes[ident] = futuro
        await self.ws.send(json.dumps({"id": ident, "method": metodo, "params": params}))
        msg = await futuro
        if "error" in msg:
            raise RuntimeError(msg["error"])
        return msg.get("result", {})

    async def js(self, expresion):
        r = await self("Runtime.evaluate", expression=expresion, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def descargado_mb(self, desde, hasta=float("inf")):
        return sum(m["params"]["encodedDataLength"] for t, m in self.eventos
                   if desde <= t <= hasta and m["method"] == "Network.loadingFinished") / 2 ** 20

    def solicitudes(self, desde, hasta=float("inf")):
        return [m["params"]["request"]["url"] for t, m in self.eventos
                if desde <= t <= hasta and m["method"] == "Network.requestWillBeSent"]


async def esperar_modelo(dt, limite_s=900):
    for _ in range(limite_s * 2):
        estado = await dt.js("(!window.__anterior && document.body) ? document.body.dataset.estado : ''")
        if estado in ("listo", "error"):
            return estado
        await asyncio.sleep(0.5)
    return "tiempo agotado"


def error_js(llamada):
    return f"window.clasificador.{llamada}.then(() => 'Sin error', e => 'Error: ' + e.message)"


def resumen(valores):
    v = sorted(valores)
    return {"n": len(v), "media": statistics.mean(v), "mediana": statistics.median(v),
            "p95": v[min(len(v) - 1, round(0.95 * (len(v) - 1)))]}


async def pruebas(dt):
    casos = []

    def caso(nombre, esperado, obtenido, ok):
        casos.append({"caso": nombre, "esperado": esperado, "obtenido": obtenido, "ok": bool(ok)})

    with urllib.request.urlopen(URL, timeout=60) as r:
        estado_http = r.status
    caso("Página de la aplicación (GET)", "HTTP 200", str(estado_http), estado_http == 200)

    await dt("Network.enable")
    await dt("Network.setCacheDisabled", cacheDisabled=False)
    await dt("Emulation.setDeviceMetricsOverride", width=760, height=1000, deviceScaleFactor=1, mobile=False)
    await dt("Page.enable")

    # Primera visita: perfil nuevo, sin nada en caché.
    t0 = time.perf_counter()
    await dt("Page.navigate", url=URL)
    estado = await esperar_modelo(dt)
    t1 = time.perf_counter()
    carga_fria = await dt.js("window.clasificador.listo.then(r => r.segundos)")
    caso("Descarga y carga del modelo en el navegador", "Modelo listo", estado.capitalize(), estado == "listo")
    if estado != "listo":
        texto = await dt.js("document.getElementById('estado-texto').textContent")
        raise RuntimeError(f"El modelo no cargó: {texto}")
    mb_frio = dt.descargado_mb(t0, t1)

    # Segunda visita: misma sesión del navegador; el modelo debe salir de la caché.
    await dt.js("window.__anterior = true")  # marca la página vieja para no confundirla con la recargada
    t2 = time.perf_counter()
    await dt("Page.reload")
    estado = await esperar_modelo(dt)
    t3 = time.perf_counter()
    carga_cache = await dt.js("window.clasificador.listo.then(r => r.segundos)")
    mb_cache = dt.descargado_mb(t2, t3)
    caso("Segunda visita: modelo tomado de la caché", "Sin volver a descargarlo",
         f"{mb_cache * 1024:.0f} kB descargados", estado == "listo" and mb_cache < 5)

    entorno = await dt.js("({nucleos: navigator.hardwareConcurrency, aislado: self.crossOriginIsolated})")
    entorno["navegador"] = (await dt("Browser.getVersion"))["product"]
    marca = time.perf_counter()  # desde aquí la página solo clasifica: no debería pedir nada a la red

    r = await dt.js("window.clasificador.clasificar('ya te yapeé')")
    suma = sum(r["probabilidades"].values())
    caso('Mensaje válido ("ya te yapeé")', "Intención y ocho probabilidades", r["intencion"],
         r["intencion"] == "pago" and len(r["probabilidades"]) == 8 and abs(suma - 1) < 1e-6)
    for nombre, llamada in [("Mensaje vacío", "clasificar('')"), ("Mensaje no textual (123)", "clasificar(123)"),
                            ("Mensaje de 1 001 caracteres", "clasificar('a'.repeat(1001))"),
                            ("Lote vacío", "clasificarLote([])"),
                            ("Lote de 65 mensajes", "clasificarLote(Array(65).fill('hola'))")]:
        obtenido = await dt.js(error_js(llamada))
        caso(nombre, "Error con mensaje", "Error" if obtenido.startswith("Error") else obtenido,
             obtenido.startswith("Error"))
    r = await dt.js("window.clasificador.clasificarLote(['a cuánto el par?', 'buenas', 'quiero 2, para mañana'])")
    caso("Lote de 3 mensajes", "Tres resultados", f"{len(r)} resultados", len(r) == 3)

    # Interfaz: cinco ejemplos con clic, tiempo hasta que aparecen en la bandeja y orden por prioridad.
    ui = await dt.js("""
    (async () => {
      const botones = [...document.querySelectorAll('#ejemplos button')];
      const tiempos = [];
      for (const i of %s) {
        const n = document.querySelectorAll('#bandeja li').length;
        const t = performance.now();
        botones[i].click();
        for (let k = 0; k < 6000 && document.querySelectorAll('#bandeja li').length === n; k++) {
          await new Promise(r => setTimeout(r, 5));
        }
        tiempos.push(performance.now() - t);
      }
      const prioridades = [...document.querySelectorAll('#bandeja li .chip')].map(c => c.classList[1]);
      return {tiempos, prioridades};
    })()""" % json.dumps(EJEMPLOS_UI))
    orden = [ORDEN[p] for p in ui["prioridades"]]
    caso("Cinco ejemplos desde la interfaz", "Bandeja ordenada por prioridad",
         "Ordenada" if orden == sorted(orden) else "Desordenada", len(orden) == 5 and orden == sorted(orden))

    # Consistencia con el modelo evaluado: los 402 mensajes de prueba en lotes de 64.
    textos = PRED["texto"].tolist()
    lotes = await dt.js("""
    (async () => {
      const T = %s, salida = [], tiempos = [];
      for (let i = 0; i < T.length; i += %d) {
        const r = await window.clasificador.clasificarLote(T.slice(i, i + %d));
        tiempos.push(r[0].tiempo_ms);
        salida.push(...r.map(x => [x.intencion, x.derivar_a_persona]));
      }
      return {salida, tiempos};
    })()""" % (json.dumps(textos, ensure_ascii=False), LOTE, LOTE))
    pred = [s[0] for s in lotes["salida"]]
    consistencia = {
        "mensajes": len(textos), "lotes": len(lotes["tiempos"]),
        "iguales_al_modelo_local": sum(a == b for a, b in zip(pred, PRED["E3"])),
        "exactitud": sum(a == b for a, b in zip(pred, PRED["real"])) / len(textos),
        "derivados_a_persona": sum(s[1] for s in lotes["salida"]),
        "lote_64_ms_mediana": statistics.median(lotes["tiempos"][:-1]),
    }

    # Inferencia de un mensaje a la vez (uno de cada siete mensajes de prueba), tras una llamada de calentamiento.
    muestra = textos[::7]
    tiempos = await dt.js("""
    (async () => {
      const T = %s, t = [];
      await window.clasificador.clasificar(T[0]);
      for (const m of T) t.push((await window.clasificador.clasificar(m)).tiempo_ms);
      return t;
    })()""" % json.dumps(muestra, ensure_ascii=False))
    await asyncio.sleep(1)
    externas = dt.solicitudes(marca)
    caso("Solicitudes a la red mientras clasifica", "Ninguna", str(len(externas)), not externas)

    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True).stdout.strip()
    return {
        "url": URL, "fecha": datetime.date.today().isoformat(),
        "entorno": {"navegador": entorno["navegador"], "nucleos_logicos": entorno["nucleos"], "aislamiento_de_origen": entorno["aislado"], "cpu": cpu},
        "carga": {"primera_visita_s": carga_fria, "primera_visita_total_s": t1 - t0, "primera_visita_mb": mb_frio,
                  "con_cache_s": carga_cache, "con_cache_total_s": t3 - t2, "con_cache_mb": mb_cache},
        "casos": casos,
        "consistencia": consistencia,
        "inferencia_un_mensaje_ms": resumen(tiempos),
        "interfaz_clic_a_bandeja_ms": resumen(ui["tiempos"]),
        "solicitudes_durante_clasificacion": len(externas),
    }


async def main():
    perfil = tempfile.mkdtemp()
    proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PUERTO}",
                             f"--user-data-dir={perfil}", "--no-first-run", "about:blank"])
    try:
        for _ in range(100):
            try:
                objetivos = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PUERTO}/json"))
                pagina = next(o for o in objetivos if o["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        async with websockets.connect(pagina["webSocketDebuggerUrl"], max_size=2 ** 28) as ws:
            dt = DevTools(ws)
            resultado = await pruebas(dt)
            dt.lector.cancel()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        shutil.rmtree(perfil, ignore_errors=True)
    json.dump(resultado, open(SALIDA, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    c = resultado["consistencia"]
    print(f"casos conformes: {sum(x['ok'] for x in resultado['casos'])}/{len(resultado['casos'])}; "
          f"iguales al modelo: {c['iguales_al_modelo_local']}/{c['mensajes']}; exactitud {c['exactitud']:.4f}; "
          f"derivados {c['derivados_a_persona']}")


asyncio.run(main())
