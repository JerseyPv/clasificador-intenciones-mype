// Clasificador de intenciones (BETO afinado) ejecutado en el navegador con Transformers.js y ONNX Runtime Web.
// El modelo se descarga de Hugging Face Hub una vez; después los mensajes se clasifican en el equipo del usuario.
import {
  AutoModelForSequenceClassification,
  AutoTokenizer,
  env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

const MODELO_ID = "Jerseypv/beto-intenciones-mype";
// Orden de las etiquetas usado al entrenar este BETO en proyecto/src/entrenar.py.
const CLASES = ["precio", "disponibilidad", "pedido", "pago", "envio", "soporte", "reclamo", "otros"];
const LONGITUD_MAXIMA = 64;
const CARACTERES_MAXIMOS = 1000;
const MENSAJES_POR_LOTE = 64;
// Umbral elegido en el conjunto de validación: por debajo, el mensaje se deriva a una persona.
const UMBRAL_CONFIANZA = 0.93;

const NOMBRES = {
  precio: "Consulta de precio", disponibilidad: "Disponibilidad", pedido: "Pedido", pago: "Reporte de pago",
  envio: "Envío / entrega", soporte: "Soporte / posventa", reclamo: "Reclamo", otros: "Saludo / otros",
};
const URGENTES = new Set(["pago", "reclamo"]);
const EJEMPLOS = ["a cuánto el par?", "todavía tienes en negro?", "quiero 2, para mañana", "ya te yapeé",
  "hacen delivery a Víctor Larco?", "no me funciona, cómo lo configuro", "hasta ahora no me llega nada", "buenas"];

env.allowLocalModels = false;

const $ = (id) => document.getElementById(id);
const num = (x) => x.toFixed(1).replace(".", ",");  // coma decimal
const MB = 2 ** 20;

// ------------------------------------------------------------------ modelo
function mostrarProgreso(info) {
  if (info.status === "progress" && String(info.file).endsWith(".onnx") && info.total) {
    $("estado-texto").textContent =
      `Descargando el modelo: ${Math.round(info.loaded / MB)} de ${Math.round(info.total / MB)} MB…`;
    $("progreso-barra").style.width = `${(100 * info.loaded) / info.total}%`;
  }
}

async function cargar() {
  const inicio = performance.now();
  const [tokenizador, modelo] = await Promise.all([
    AutoTokenizer.from_pretrained(MODELO_ID),
    AutoModelForSequenceClassification.from_pretrained(MODELO_ID, {
      dtype: "fp32", device: "wasm", progress_callback: mostrarProgreso,
    }),
  ]);
  return { tokenizador, modelo, segundos: (performance.now() - inicio) / 1000 };
}

const listo = cargar();

function validar(mensaje) {
  if (typeof mensaje !== "string" || !mensaje.trim()) throw new Error("Envía un texto no vacío.");
  if (mensaje.length > CARACTERES_MAXIMOS) {
    throw new Error(`El mensaje no debe superar ${CARACTERES_MAXIMOS} caracteres.`);
  }
  return mensaje;
}

function softmax(fila) {
  const max = Math.max(...fila);
  const exp = fila.map((v) => Math.exp(v - max));
  const suma = exp.reduce((a, b) => a + b, 0);
  return exp.map((v) => v / suma);
}

async function inferir(textos) {
  const { tokenizador, modelo } = await listo;
  const inicio = performance.now();
  // Relleno solo hasta el mensaje más largo del lote; la máscara de atención evita que cambie el resultado.
  const entrada = tokenizador(textos, { padding: true, truncation: true, max_length: LONGITUD_MAXIMA });
  const { logits } = await modelo(entrada);
  const tiempo_ms = performance.now() - inicio;
  const k = CLASES.length;
  return textos.map((_, i) => {
    const p = softmax(Array.from(logits.data.subarray(i * k, (i + 1) * k)));
    const confianza = Math.max(...p);
    return {
      intencion: CLASES[p.indexOf(confianza)],
      confianza,
      probabilidades: Object.fromEntries(CLASES.map((c, j) => [c, p[j]])),
      derivar_a_persona: confianza < UMBRAL_CONFIANZA,
      tiempo_ms,
    };
  });
}

// ONNX Runtime atiende una inferencia a la vez: las consultas esperan su turno.
let cola = Promise.resolve();
function enCola(tarea) {
  const r = cola.then(tarea);
  cola = r.catch(() => {});
  return r;
}

async function clasificar(mensaje) {
  validar(mensaje);
  return (await enCola(() => inferir([mensaje])))[0];
}

async function clasificarLote(mensajes) {
  if (!Array.isArray(mensajes) || mensajes.length < 1 || mensajes.length > MENSAJES_POR_LOTE) {
    throw new Error(`Envía una lista de 1 a ${MENSAJES_POR_LOTE} mensajes.`);
  }
  mensajes.forEach(validar);
  return enCola(() => inferir(mensajes));
}

// Acceso para pruebas automáticas desde la consola o con un navegador controlado por programa.
window.clasificador = {
  listo: listo.then(({ segundos }) => ({ segundos })),
  clasificar, clasificarLote, CLASES, UMBRAL_CONFIANZA,
};

// ------------------------------------------------------------------ interfaz
const entradas = [];

function prioridad(r) {
  if (URGENTES.has(r.intencion)) return ["alta", "Prioridad alta", 0];
  if (r.derivar_a_persona) return ["media", "Derivar a una persona", 1];
  return ["baja", "Respuesta automática", 2];
}

function crear(etiqueta, clase, texto) {
  const e = document.createElement(etiqueta);
  if (clase) e.className = clase;
  if (texto !== undefined) e.textContent = texto;
  return e;
}

function chip(r, texto) {
  return crear("span", `chip ${prioridad(r)[0]}`, texto);
}

function mostrarResultado(r) {
  const tarjeta = crear("div", "tarjeta");
  const titulo = crear("h2", "", NOMBRES[r.intencion]);
  titulo.append(chip(r, prioridad(r)[1]));
  const meta = crear("p", "meta",
    `Confianza ${num(r.confianza * 100)} % · inferencia en este equipo ${num(r.tiempo_ms)} ms`);
  const barras = crear("div", "barras");
  Object.entries(r.probabilidades).sort((a, b) => b[1] - a[1]).forEach(([c, v], i) => {
    const pista = crear("div", "pista");
    const relleno = crear("div", i === 0 ? "relleno top" : "relleno");
    relleno.style.width = `${(v * 100).toFixed(1)}%`;
    pista.append(relleno);
    barras.append(crear("span", "", NOMBRES[c]), pista, crear("span", "num", `${num(v * 100)} %`));
  });
  tarjeta.append(titulo, meta, barras);
  $("resultado").replaceChildren(tarjeta);
}

function mostrarBandeja() {
  const tarjeta = crear("div", "tarjeta");
  const lista = crear("ul", "bandeja");
  lista.id = "bandeja";
  for (const [m, r] of entradas.slice(0, 12)) {
    const li = crear("li");
    li.append(crear("span", "msg", m), chip(r, NOMBRES[r.intencion]));
    lista.append(li);
  }
  tarjeta.append(crear("div", "titulo-bandeja", "Bandeja ordenada por prioridad"), lista);
  $("panel").replaceChildren(tarjeta);
}

function bloquear(si) {
  document.querySelectorAll("#enviar, #ejemplos button").forEach((b) => { b.disabled = si; });
}

async function atender(texto) {
  texto = (texto || "").trim();
  if (!texto) return;
  bloquear(true);
  try {
    const r = await clasificar(texto);
    entradas.push([texto, r]);
    entradas.sort((a, b) => prioridad(a[1])[2] - prioridad(b[1])[2]);  // orden estable dentro de cada prioridad
    mostrarResultado(r);
    mostrarBandeja();
  } catch (e) {
    $("resultado").replaceChildren(crear("div", "tarjeta error", `No se pudo clasificar: ${e.message}`));
  } finally {
    bloquear(false);
  }
}

for (const texto of EJEMPLOS) {
  const boton = crear("button", "", texto);
  boton.type = "button";
  boton.disabled = true;
  boton.addEventListener("click", () => { $("mensaje").value = texto; atender(texto); });
  $("ejemplos").append(boton);
}

$("formulario").addEventListener("submit", (e) => { e.preventDefault(); atender($("mensaje").value); });
$("mensaje").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); atender($("mensaje").value); }
});

listo.then(({ segundos }) => {
  $("estado-texto").textContent = `Modelo listo (cargado en ${num(segundos)} s). ` +
    "Los mensajes se clasifican en este navegador y no se envían a ningún servidor.";
  $("progreso-barra").style.width = "100%";
  document.body.dataset.estado = "listo";
  bloquear(false);
}).catch((e) => {
  $("estado-texto").textContent = `No se pudo cargar el modelo: ${e.message}`;
  document.body.dataset.estado = "error";
});
