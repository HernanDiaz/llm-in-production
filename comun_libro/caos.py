"""Fallos inyectados a propósito (capítulo 11).

MotorCaotico envuelve un motor y, en algunas peticiones, se cuelga, falla por falta de
memoria o devuelve una salida cortada. TiendaCaotica es la tienda con el sistema de
existencias caído durante un tramo de llamadas.

Los fallos no son al azar en cada ejecución: dependen del contenido de la petición y
de cuántas veces se ha hecho ya. Así dos versiones del asistente que hacen las mismas
peticiones se encuentran con los mismos fallos, y un reintento puede tener otra suerte.
"""
import hashlib
import json
import random
import threading
import time
from collections import Counter

import asistente as a

COLGADO = 60          # segundos que tarda una petición colgada


class FaltaDeMemoria(RuntimeError):
    """La que daría torch.cuda.OutOfMemoryError: el servidor responde con un 500."""


class Suerte:
    """Un número entre 0 y 1 para cada petición, el mismo en cada ejecución: depende
    del contenido y de las veces que ya se ha visto."""

    def __init__(self, semilla=0):
        self.semilla, self.vistas, self.candado = semilla, Counter(), threading.Lock()

    def __call__(self, *contenido):
        clave = json.dumps(contenido, ensure_ascii=False, sort_keys=True)
        with self.candado:
            vez = self.vistas[clave]
            self.vistas[clave] += 1
        resumen = hashlib.sha256(f"{self.semilla}|{vez}|{clave}".encode()).hexdigest()
        return random.Random(resumen).random()


class MotorCaotico:
    """Un motor que a veces falla. Las proporciones son por petición."""

    def __init__(self, motor, colgado=0.08, memoria=0.05, cortado=0.05, semilla=0):
        self.motor, self.semilla = motor, semilla
        self.reiniciar(colgado, memoria, cortado)

    def reiniciar(self, colgado=0.08, memoria=0.05, cortado=0.05):
        """Vuelve a empezar, para que otra versión se encuentre los mismos fallos."""
        self.colgado, self.memoria, self.cortado = colgado, memoria, cortado
        self.suerte, self.fallos = Suerte(self.semilla), Counter()

    def __getattr__(self, nombre):        # el resto (nombre, cerrar...) es del motor
        return getattr(self.motor, nombre)

    def generar(self, mensajes, herramientas=None, max_tokens=300, temperatura=0.0):
        x = self.suerte(mensajes, herramientas, max_tokens)
        if x < self.colgado:
            self.fallos["colgado"] += 1
            time.sleep(COLGADO)
        elif x < self.colgado + self.memoria:
            self.fallos["falta de memoria"] += 1
            raise FaltaDeMemoria("CUDA out of memory (inyectado)")
        texto, n_entrada, n_salida = self.motor.generar(mensajes, herramientas,
                                                        max_tokens, temperatura)
        if x > 1 - self.cortado:
            self.fallos["cortado"] += 1
            texto = texto[:len(texto) // 2]
            n_salida //= 2
        return texto, n_entrada, n_salida


class TiendaCaotica(a.Tienda):
    """El sistema de existencias deja de responder entre los segundos desde y hasta,
    contados desde reiniciar(): cada llamada espera ESPERA segundos y falla."""
    ESPERA = 5

    def __init__(self, desde=180, hasta=480):
        super().__init__()
        self.desde, self.hasta = desde, hasta
        self.reiniciar()

    def reiniciar(self, caida=True):
        self.inicio, self.caida, self.fallos = time.monotonic(), caida, 0

    def existencias(self, producto, talla=None):
        ahora = time.monotonic() - self.inicio
        if self.caida and self.desde <= ahora < self.hasta:
            self.fallos += 1
            time.sleep(self.ESPERA)
            raise TimeoutError("el sistema de existencias no responde")
        return super().existencias(producto, talla)
