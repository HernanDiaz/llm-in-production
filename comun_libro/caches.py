"""Cachés de respuestas para el asistente (capítulo 5).

Una caché guarda la respuesta a un mensaje y la devuelve si llega otro «igual». Lo que
cambia de una a otra es qué cuenta como igual:
- CacheExacta: el mismo texto, sin mayúsculas, tildes ni signos.
- CacheSemantica: un texto con un significado parecido, según los embeddings del
  buscador (similitud del coseno por encima de un umbral).
- CacheConDatos: parecido en el significado y con los mismos datos: números de pedido,
  referencias, cantidades y nombres propios. Dos preguntas casi iguales sobre pedidos
  distintos no comparten respuesta.
"""
import re
import threading

import numpy as np

from asistente import NO_LO_SE, Asistente, sin_tildes


def normalizar(mensaje):
    """El mensaje sin mayúsculas, tildes, signos ni espacios de más."""
    return " ".join(re.findall(r"\w+", sin_tildes(mensaje)))


def datos_de(mensaje):
    """Lo que distingue una consulta de otra parecida: códigos (CN-10871, UR-5150),
    números y palabras con mayúscula que no empiezan la frase (Sevilla, Urbana)."""
    palabras = re.findall(r"[\w-]+", mensaje.lstrip("¿¡ "))[1:]
    return frozenset(p.upper() for p in palabras
                     if any(c.isdigit() for c in p) or p[0].isupper())


class CacheExacta:
    def __init__(self):
        self.guardadas, self.candado = {}, threading.Lock()

    def buscar(self, mensaje):
        with self.candado:
            return self.guardadas.get(normalizar(mensaje))

    def guardar(self, mensaje, respuesta):
        with self.candado:
            self.guardadas[normalizar(mensaje)] = (mensaje, respuesta)


class CacheSemantica:
    """umbral: similitud mínima (de 0 a 1) para dar por buena una respuesta guardada."""

    def __init__(self, embeddings, umbral=0.95):
        self.embeddings, self.umbral = embeddings, umbral
        self.vectores, self.guardadas = [], []
        self.candado = threading.Lock()

    def _vector(self, mensaje):
        vectores = self.embeddings.encode(["query: " + mensaje], normalize_embeddings=True)
        return vectores[0]

    def _parecidas(self, mensaje):
        """Las guardadas por similitud, de más a menos parecida, con su similitud."""
        if not self.vectores:
            return []
        similitudes = np.array(self.vectores) @ self._vector(mensaje)
        orden = np.argsort(-similitudes)
        return [(similitudes[i], self.guardadas[i]) for i in orden
                if similitudes[i] >= self.umbral]

    def buscar(self, mensaje):
        with self.candado:
            parecidas = self._parecidas(mensaje)
        return parecidas[0][1] if parecidas else None

    def guardar(self, mensaje, respuesta):
        v = self._vector(mensaje)
        with self.candado:
            self.vectores.append(v)
            self.guardadas.append((mensaje, respuesta))


class CacheConDatos(CacheSemantica):
    """Como la semántica, pero solo vale una guardada con los mismos datos."""

    def buscar(self, mensaje):
        datos = datos_de(mensaje)
        with self.candado:
            for _, (guardado, respuesta) in self._parecidas(mensaje):
                if datos_de(guardado) == datos:
                    return guardado, respuesta
        return None


class AsistenteConCache(Asistente):
    """El asistente con una caché delante. Si la caché tiene la respuesta, la entrega
    sin llamar al modelo; si no, responde como siempre y la guarda. No se guardan las
    respuestas rechazadas ni las que dicen que no saben contestar."""

    cache = None          # se asigna en la clase hija o desde fuera

    def responder(self, mensaje):
        encontrada = self.cache.buscar(mensaje) if self.cache else None
        if encontrada:
            guardado, respuesta = encontrada
            self.llamadas = []
            self._entregar(respuesta)
            return respuesta, {"camino": "caché", "mensaje_que_llega": mensaje,
                               "de_la_cache": guardado, "llamadas": []}
        respuesta, registro = super().responder(mensaje)
        if (self.cache and registro.get("camino") in ("documentos", "herramientas")
                and not registro.get("bloqueo") and respuesta != NO_LO_SE):
            self.cache.guardar(mensaje, respuesta)
        return respuesta, registro
