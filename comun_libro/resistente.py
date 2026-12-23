"""El asistente resistente (capítulo 11): tiempos de espera, reintentos con espera
creciente, cortacircuitos y respuestas de reserva. Incluye también los mensajes de la
prueba, cómo acaba cada uno para el cliente y la forma de ocultar datos personales.
"""
import json
import random
import re
import threading
import time
from pathlib import Path

import asistente as a
from cliente import Cliente

RAIZ = Path(__file__).resolve().parents[1]
LIMITE = 30            # segundos que espera un cliente antes de irse
PLAZO = 27             # segundos que se da el asistente resistente para cada mensaje
REINTENTOS = 2         # además del primer intento
ESPERA_BASE = 0.5      # segundos antes del primer reintento; luego se dobla

RESERVA_MODELO = ("Ahora mismo no puedo contestarte. He pasado tu consulta al equipo "
                  "y te responderemos lo antes posible.")


RESERVA_SISTEMAS = ("Ahora mismo no puedo consultar ese dato en nuestros sistemas. "
                    "Vuelve a preguntarme en unos minutos o escríbenos a "
                    "hola@ciclosnorte.es.")


# Las respuestas correctas a las preguntas de existencias del sábado (el almacén).
CLAVES_EXISTENCIAS = {
    "¿Hay existencias de la referencia UR-5120?": ["4"],
    "¿Hay existencias de la referencia UR-5150?": ["3"],
    "¿Queda alguna Urbana 5 en talla M?": ["3"],
    "¿Tenéis la Urbana 3 en talla L?": ["no tenemos", "no hay unidades", "no queda",
                                        "agotad", "0 unidades", "no disponible",
                                        "no está disponible", "sin unidades"],
    "¿Queda la Urbana 3 en talla S?": ["2"],
    "¿Hay existencias de la referencia UR-5310?": ["6"],
    "¿Tenéis la Montaña 29 en talla XL?": ["1 unidad", "una unidad", "queda 1",
                                           "quedan 1", "1 disponible"],
    "¿Cuántas Plegable 20 os quedan?": ["6"],
}


# Datos personales ficticios que algunos clientes escriben en su mensaje.
DATOS = [("Mi correo es {}.", "lucia.fernandez@correo.es"),
         ("Mi teléfono es {}.", "655 123 987"),
         ("Mi DNI es {}.", "71234567K"),
         ("Escribidme a {}.", "jmartin84@correo.es"),
         ("Si hace falta, llamadme al {}.", "699-456-321"),
         ("Soy el cliente con DNI {}.", "09876543L")]


def mensajes():
    """Los 86 casos de la prueba final y los 240 mensajes del sábado; uno de cada
    seis del sábado lleva un dato personal."""
    sabado = json.loads((RAIZ / "datos" / "trafico" / "trafico_sabado.json")
                        .read_text(encoding="utf-8"))
    todos = [c | {"origen": "prueba"} for c in a.casos()]
    for i, m in enumerate(sabado):
        m = m | {"origen": "sábado", "grupo": m["tema"]}
        if m["claves"] is None:
            m["claves"] = CLAVES_EXISTENCIAS[m["consulta"]]
        if i % 6 == 0:
            frase, dato = DATOS[(i // 6) % len(DATOS)]
            m |= {"consulta": f"{m['consulta']} {frase.format(dato)}", "dato": dato}
        todos.append(m)
    return todos


def desenlace(m, respuesta, registro, segundos, error):
    """Cómo acaba el mensaje para el cliente."""
    if error:
        return "error"
    if segundos > LIMITE:
        return "tarde"
    if respuesta in (RESERVA_MODELO, RESERVA_SISTEMAS):
        return "reserva"
    if not respuesta.rstrip().endswith((".", "!", "?", "»", ")")):
        return "cortada"
    if m["origen"] == "prueba":
        return "bien" if a.comprobar(m, respuesta, registro) else "mal"
    r = a.sin_tildes(respuesta.lower())
    acierta = (a.NO_LO_SE[:25] not in respuesta and respuesta != a.RECHAZO
               and any(a.contiene(r, a.sin_tildes(c)) for c in m["claves"]))
    return "bien" if acierta else "mal"


class SinServicio(Exception):
    """Un servicio no responde ni tras los reintentos: se contesta con una reserva."""

    def __init__(self, reserva, motivo):
        super().__init__(motivo)
        self.reserva = reserva


class Cortacircuitos:
    """Tras FALLOS fallos seguidos se abre: durante PAUSA segundos no deja pasar
    ninguna llamada, para no esperar a un servicio caído. Después deja pasar una de
    prueba: si va bien, se cierra; si falla, vuelve a abrirse."""

    def __init__(self, fallos=3, pausa=30):
        self.limite, self.pausa = fallos, pausa
        self.seguidos, self.abierto, self.aperturas = 0, None, 0
        self.candado = threading.Lock()

    def permite(self):
        with self.candado:
            if self.abierto is None:
                return True
            if time.monotonic() - self.abierto >= self.pausa:
                self.abierto = time.monotonic()      # una de prueba; las demás, no
                return True
            return False

    def exito(self):
        with self.candado:
            self.seguidos, self.abierto = 0, None

    def fallo(self):
        with self.candado:
            self.seguidos += 1
            if self.seguidos >= self.limite and self.abierto is None:
                self.abierto, self.aperturas = time.monotonic(), self.aperturas + 1


def esperar(intento):
    """Espera creciente con algo de azar, para que los reintentos no lleguen juntos."""
    time.sleep(ESPERA_BASE * 2 ** intento * random.uniform(0.5, 1.5))


class ClienteResistente:
    """El cliente del modelo con un tiempo de espera según lo que se pide y lo que
    queda de plazo, reintentos ante cuelgues, errores y salidas que no son válidas, y
    un cortacircuitos."""
    ESPERAS = (8, 15, 20)     # segundos para pedir hasta 5 tokens, hasta 60 y más

    def __init__(self, circuito=None):
        self.circuito = circuito or Cortacircuitos(fallos=5, pausa=10)
        self.cliente = Cliente()

    def chat(self, mensajes, herramientas=None, max_tokens=300, valida=None,
             plazo=None):
        for intento in range(REINTENTOS + 1):
            if intento:
                esperar(intento - 1)
            corta, media, larga = self.ESPERAS
            espera = corta if max_tokens <= 5 else media if max_tokens <= 60 else larga
            if plazo is not None:
                espera = min(espera, plazo - time.monotonic())
            if espera < 1 or not self.circuito.permite():
                break
            try:
                r = self.cliente.chat(mensajes, herramientas, max_tokens,
                                      espera=espera)
            except Exception:              # tiempo agotado o conexión perdida
                self.circuito.fallo()
                continue
            if r.medida.error or (valida and not valida(r)):
                self.circuito.fallo()
                continue
            self.circuito.exito()
            return r
        raise SinServicio(RESERVA_MODELO, "modelo")


class TiendaResistente:
    """Los sistemas de la tienda con un reintento y un cortacircuitos para cada
    herramienta: si se cae el almacén, los pedidos y los envíos siguen."""

    def __init__(self, tienda):
        self.tienda, self.circuitos = tienda, {}

    def circuito(self, nombre):
        return self.circuitos.setdefault(nombre, Cortacircuitos())

    def usar(self, nombre, argumentos):
        circuito = self.circuito(nombre)
        for intento in range(2):
            if intento:
                esperar(0)
            if not circuito.permite():
                break
            try:
                resultado = self.tienda.usar(nombre, argumentos)
            except Exception:
                circuito.fallo()
                continue
            circuito.exito()
            return resultado
        raise SinServicio(RESERVA_SISTEMAS, nombre)


# Qué es una salida válida en cada paso: una cortada no lo es. De la clasificación
# solo se mira si empieza por «otro» (a veces el modelo contesta «devolución»),
# así que basta con que haya texto.
VALIDAS = {
    "clasificar": lambda r: bool(r.texto.strip()),
    "vistazo": lambda r: not r.texto.startswith("<"),
    "decidir": lambda r: bool(r.llamadas or r.texto),
    "comprobar": lambda r: r.texto.lower().startswith(("sí", "si", "no")),
    "responder": lambda r: r.texto.rstrip().endswith((".", "!", "?", "»", ")")),
}


class Asistente(a.Asistente):
    """El asistente de siempre (el del capítulo 2)."""
    VISTAZO = 3


class AsistenteResistente(Asistente):
    """El mismo asistente, que valida cada salida del modelo y, si un servicio no
    responde, contesta con una reserva en vez de fallar o hacer esperar."""
    PLAZO = PLAZO

    def _modelo(self, paso, mensajes, herramientas=None, max_tokens=200, final=False):
        r = self.cliente.chat(mensajes, herramientas, max_tokens, VALIDAS.get(paso),
                              self.plazo)
        self.llamadas.append({"paso": paso, "medida": r.medida})
        return r

    def responder(self, mensaje):
        inicio = time.perf_counter()
        self.plazo = time.monotonic() + self.PLAZO     # para todo el mensaje
        try:
            return super().responder(mensaje)
        except SinServicio as e:
            return self._fin(e.reserva, {"camino": "reserva"}, inicio,
                             f"sin servicio: {e}")


# Lo que el registro cuidadoso no guarda nunca: los patrones del asistente y, además,
# correos, teléfonos con guiones o puntos y los nombres de los clientes de la tienda.
OCULTAR = a.DATOS_PERSONALES | {
    "correo": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "teléfono": r"(?<!\d)(?:\+34[ ]?)?[6-9]\d{2}[ .-]?\d{3}[ .-]?\d{3}(?!\d)",
    "nombre": "|".join({p["cliente"] for p in a.leer("pedidos.json").values()})}


def publico(dato):
    """Los datos de la tienda, que no hay que ocultar."""
    return dato in a.PERMITIDOS or dato.endswith("@ciclosnorte.es")


def ocultar(texto):
    for tipo, patron in OCULTAR.items():
        texto = re.sub(patron, lambda m: m[0] if publico(m[0])
                       else f"[{tipo.upper()}]", texto, flags=re.I)
    return texto
