# -*- coding: utf-8 -*-
"""Genera el dataset semisintético de mensajes de clientes de MYPEs de Trujillo.

Cada mensaje se arma a partir de plantillas redactadas por los autores para
cada intención, que se completan con productos, distritos, montos y medios de
pago, y luego se alteran con el ruido típico de WhatsApp (minúsculas, sin
tildes, abreviaturas, letras repetidas, errores de tipeo y emojis).
Uso: python generar_dataset.py <salida.csv>
"""
import csv
import random
import sys
import unicodedata

SEMILLA = 42
rng = random.Random(SEMILLA)

# Cantidad de mensajes por intención (distribución desbalanceada a propósito)
CANTIDAD = {
    "precio": 600, "disponibilidad": 480, "pedido": 400, "envio": 400,
    "otros": 340, "pago": 330, "soporte": 250, "reclamo": 200,
}

ROPA = ["las zapatillas", "las zapatillas blancas", "el polo oversize", "la casaca", "el jean", "el vestido",
        "las sandalias", "la casaca de cuero", "el short", "las ojotas", "el buzo", "la blusa"]
ELECTRO = ["los audifonos inalambricos", "el smartwatch", "el parlante bluetooth", "el mouse gamer",
           "el teclado", "la lampara led", "el cargador tipo c", "la plancha de cabello", "el reloj"]
BELLEZA = ["el perfume", "la crema hidratante", "el labial matte", "el serum", "el bloqueador", "el set de brochas"]
DIGITAL = ["la cuenta de netflix", "el plan de spotify", "la cuenta de disney"]
OTROS_PROD = ["la mochila", "la cartera", "la gorra", "las medias", "la funda del iphone", "el case",
              "el protector de pantalla"]
PRODUCTOS = ROPA + ELECTRO + BELLEZA + DIGITAL + OTROS_PROD
FISICOS = ROPA + ELECTRO + BELLEZA + OTROS_PROD
COLORES = ["negro", "blanco", "rojo", "azul", "rosado", "beige", "verde", "plomo", "marron", "lila"]
TALLAS = ["s", "m", "l", "xl", "38", "39", "40", "41", "42", "36", "37", "talla unica"]
DISTRITOS = [
    "victor larco", "la esperanza", "el porvenir", "florencia de mora", "huanchaco", "moche",
    "laredo", "el centro", "alto trujillo", "salaverry", "la noria", "san andres", "california",
    "el golf", "los pinos", "primavera", "santa maria", "covicorti", "mansiche", "el bosque",
]
MEDIOS = ["yape", "plin", "transferencia", "deposito bcp", "interbank", "bbva", "tarjeta", "efectivo"]
DIAS = ["hoy", "manana", "el sabado", "el lunes", "esta tarde", "en la noche", "pasado manana", "el fin de semana"]
CANT = ["1", "2", "3", "un par", "dos", "tres", "media docena", "una docena", "4", "5"]
SALUDOS = ["", "", "", "hola ", "buenas ", "buenas tardes ", "buen dia ", "buenas noches ", "holaa ",
           "disculpa ", "amiga ", "amigo ", "señito ", "joven ", "oye ", "hola amiga ", "hola buenas "]
CIERRES = ["", "", "", "", " gracias", " porfa", " por favor", " gracias de antemano", " pls",
           " ?", " !!", " xfa", " bendiciones", " saludos"]
EMOJIS = ["🙏", "😊", "😅", "👍", "🙂", "😡", "😢", "❤️", "🔥", "🤔", "😬", "✅"]

PLANTILLAS = {
    "precio": [
        "cuanto cuesta {p}", "a cuanto {p}", "precio de {p}", "que precio tiene {p}", "cuanto esta {p}",
        "a como el par", "q valor tiene {p}", "me pasas el precio de {p}", "cuanto sale {pf} en {c}",
        "cuanto seria por {n}", "precio por mayor de {p}", "hacen descuento si llevo {n}", "cuanto es lo menos",
        "info de precio", "cuanto cuesta con el delivery incluido", "el precio de la publicacion es real",
        "a cuanto lo dejas", "tienes precio por docena", "cuanto me sale {pr} talla {t}", "precio porfa",
        "{p} a cuanto amiga", "y cuanto cuesta el de color {c}", "esta en oferta {p}", "cual es el costo de {p}",
        "me cotizas {n} de {p}", "el que sale en la foto cuanto esta", "sigue al mismo precio {p}",
        "precio?", "cuanto?", "costo de {p} y del envio a {d}", "q precio x mayor", "cuanto vale {p}",
    ],
    "disponibilidad": [
        "tienes {pf} en {c}", "hay {pr} talla {t}", "todavia tienes en {c}", "aun hay stock de {p}",
        "queda {p}", "tienes en talla {t}", "llego {pf} en {c}", "hay disponible {p}", "cuando te llega stock de {p}",
        "tienes otros colores de {pf}", "sigue disponible lo de la publicacion", "tienes {p} original",
        "hay en {c} o solo en {c2}", "te quedan {n}", "tienes {pf} para entregar en {d}", "hay stock",
        "todavia lo tienes", "ya se agoto {p}", "va a volver a llegar {p}", "tienes la talla {t} en {c}",
        "que colores tienes de {p}", "tienes {p} en tienda fisica", "hay de otra marca", "que modelos tienes",
        "me mandas fotos de lo que tienes de {p}", "tienes catalogo", "aun esta {p} de la foto",
    ],
    "pedido": [
        "quiero {n} {p}", "me separas {pf} en {c}", "lo quiero para {dia}", "quiero pedir {pr} talla {t}",
        "me apartas {n} de {pf} porfa", "voy a llevar {p}", "separamelo hasta {dia}", "quiero hacer un pedido",
        "anotame {n} de {p}", "me lo llevo, como hago", "quiero el de color {c} talla {t}",
        "dame {n} {p} para {dia}", "confirmo el pedido de {p}", "agregale {p} a mi pedido",
        "quiero comprar {p}", "me interesa {p} lo quiero", "separame el ultimo", "quiero {n} para regalo",
        "cambia mi pedido a talla {t}", "en vez de {c} quiero {c2}", "quiero 2, para {dia}",
        "lo compro, me mandas {pf} a {d}", "deseo adquirir {p}", "ya me decidi, quiero {p}",
    ],
    "pago": [
        "ya te yapee", "ya te pase por {m}", "listo ya pague", "te envio la captura del {m}",
        "ya hice la transferencia", "ya deposite, revisa porfa", "te mande {monto} soles por {m}",
        "pague {monto} confirma", "ya esta pagado {p}", "te yapee el adelanto", "ya cancele el saldo",
        "te acabo de plinear", "ahi va el comprobante", "envie el voucher", "pagado ✅", "ya te pague lo de {p}",
        "te yapee {monto} revisa", "confirmame si te llego el pago", "a que numero yapeo",
        "aceptan {m}", "puedo pagar con {m}", "te pago contraentrega o adelantado", "pase el yape hace rato",
        "ya transferi a tu cuenta {m}", "deposite a la cuenta que me pasaste",
    ],
    "envio": [
        "hacen delivery a {d}", "cuanto demora en llegar a {d}", "cuando llega mi pedido",
        "hacen envios a provincia", "envian por shalom", "el delivery a {d} cuanto es", "a que hora llega",
        "ya salio mi pedido", "por donde viene el motorizado", "me lo pueden entregar {dia}",
        "hacen entregas en {d}", "puedo recoger en tienda", "donde queda su tienda", "el envio es gratis",
        "llega {dia} a {d}", "en cuanto tiempo me llega", "me dan el numero de seguimiento",
        "envian por olva", "el delivery llega hasta la puerta", "pueden dejarlo en la porteria",
        "hacen entregas contraentrega en {d}", "hasta que hora hacen delivery", "ya esta en camino",
        "a que hora pasa el motorizado por {d}", "puedo cambiar la direccion de entrega",
    ],
    "soporte": [
        "no me funciona, como lo configuro", "como se conecta {pe}", "no prende {pe}", "como se carga {pe}",
        "no se como usar {pe}", "como vinculo {pe} al celular", "tiene garantia {pe}", "como hago valer la garantia",
        "me pasas el manual de {pe}", "no me deja iniciar sesion en {pd}", "como se lava {pr}", "como se aplica {pb}",
        "la app de {pe} no sincroniza", "se puede cambiar de talla", "como hago un cambio", "como se usa el serum",
        "cada cuanto se aplica {pb}", "el bluetooth no se empareja", "como reseteo {pe}",
        "hacen cambios si no me queda", "dan boleta o factura", "necesito factura con ruc",
    ],
    "reclamo": [
        "hasta ahora no me llega nada", "me estafaron", "{pf} llego roto", "me mandaron otra talla",
        "me enviaron otro color", "ya pague y no me responden", "pesimo servicio", "{pe} vino fallado",
        "quiero mi devolucion", "no es lo que pedi", "{pf} es bamba", "llevo {dia2} esperando",
        "el motorizado nunca llego", "me cobraron de mas", "devuelvanme mi plata", "voy a denunciar",
        "{pe} se malogro al dia", "me llego incompleto", "nadie me contesta", "es una estafa su pagina",
        "llego mojado el paquete", "no se parece a la foto", "me dejaron plantada con el pedido",
    ],
    "otros": [
        "hola", "buenas", "buenas tardes", "buen dia", "gracias", "muchas gracias", "ok", "oki", "listo",
        "dale", "ya", "perfecto", "jajaja", "👍", "🙏", "a que hora atienden", "atienden los domingos",
        "estan atendiendo", "tienen otra pagina", "trabajan con boleta", "estan contratando personal",
        "me pasas tu numero de contacto", "sigues vendiendo", "quien es", "ya te escribo luego",
        "lo pensare", "luego te confirmo", "ok gracias", "despues paso", "uy no", "que bonito todo",
        "felicidades por la tienda", "buenas noches", "hola hola", "me equivoque de chat", "sorry",
        "es tu tienda", "tienes instagram", "vendes al por mayor para negocio", "hola, como estas",
    ],
}

DIAS_ESPERA = ["una semana", "3 dias", "5 dias", "dos semanas", "un mes", "10 dias"]


def quitar_tildes(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def rellenar(pl):
    c, c2 = rng.sample(COLORES, 2)
    return pl.format(
        p=rng.choice(PRODUCTOS), pf=rng.choice(FISICOS), pr=rng.choice(ROPA), pe=rng.choice(ELECTRO),
        pb=rng.choice(BELLEZA), pd=rng.choice(DIGITAL), c=c, c2=c2, t=rng.choice(TALLAS), d=rng.choice(DISTRITOS),
        m=rng.choice(MEDIOS), dia=rng.choice(DIAS), dia2=rng.choice(DIAS_ESPERA), n=rng.choice(CANT),
        monto=rng.choice([25, 30, 35, 39.9, 45, 50, 59, 60, 70, 80, 89, 99, 120, 150, 180]),
    )


ABREV = [(" que ", " q "), (" por ", " x "), (" porque ", " xq "), (" para ", " pa "),
         (" favor", " fa"), (" tambien ", " tb "), (" bueno", " wueno"), (" esta ", " sta ")]


def ruido(s):
    """Altera el texto como lo haría un cliente escribiendo rápido por WhatsApp."""
    s = " " + s + " "
    for a, b in ABREV:
        if a in s and rng.random() < 0.35:
            s = s.replace(a, b)
    s = s.strip()
    if rng.random() < 0.15:  # letras repetidas al final de una palabra
        pal = s.split()
        i = rng.randrange(len(pal))
        if pal[i][-1].isalpha():
            pal[i] += pal[i][-1] * rng.randint(1, 3)
        s = " ".join(pal)
    if rng.random() < 0.12 and len(s) > 6:  # error de tipeo: intercambio de dos letras
        i = rng.randrange(1, len(s) - 2)
        s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if rng.random() < 0.25:
        s = "¿" + s + "?" if rng.random() < 0.3 else s + "?"
    if rng.random() < 0.3:  # mayúscula inicial y tildes, como en un teclado con autocorrector
        s = s[:1].upper() + s[1:]
    if rng.random() < 0.18:
        s += " " + rng.choice(EMOJIS)
    if rng.random() < 0.05:
        s = s.upper()
    return s


def generar(intencion):
    """Devuelve el mensaje y el identificador de la plantilla que lo originó."""
    k = rng.randrange(len(PLANTILLAS[intencion]))
    s = rellenar(PLANTILLAS[intencion][k])
    if intencion != "otros":
        s = rng.choice(SALUDOS) + s + rng.choice(CIERRES)
    return ruido(s.strip()), f"{intencion}_{k:02d}"


def main(salida):
    filas, vistos = [], set()
    for intencion, n in CANTIDAD.items():
        intentos = 0
        while sum(1 for f in filas if f[1] == intencion) < n and intentos < n * 200:
            intentos += 1
            texto, plantilla = generar(intencion)
            clave = quitar_tildes(texto.lower())
            if clave in vistos:
                continue
            vistos.add(clave)
            filas.append((texto, intencion, plantilla))
    rng.shuffle(filas)
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "texto", "intencion", "plantilla"])
        for i, fila in enumerate(filas, 1):
            w.writerow([i, *fila])
    print(f"{len(filas)} mensajes guardados en {salida}")


if __name__ == "__main__":
    main(sys.argv[1])
