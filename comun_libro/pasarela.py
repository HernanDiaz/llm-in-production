"""La pasarela: un modelo de una plataforma, con las precauciones que pide un
servicio que no es nuestro.

La aplicación la usa como a cualquier cliente (tiene el mismo método chat), pero
la pasarela lleva la cuenta de las llamadas gastadas y no pasa del cupo, pone un
plazo a cada petición y convierte los fallos de red en una respuesta vacía con su
error. Quien la usa ve el error y sigue con el modelo propio: la plataforma puede
mejorar las respuestas, pero no puede dejar a la tienda sin servicio.
"""
from collections import Counter

import httpx

from cliente import Medida, Respuesta


class Pasarela:
    """«cupo» es el número de llamadas que se permite gastar (las de la capa
    gratuita, o las que se está dispuesto a pagar) y «plazo», los segundos que
    se espera a cada petición. Los 429 con una espera corta ya los reintenta el
    cliente, que espera lo que pide la plataforma."""

    def __init__(self, cliente, cupo=100, plazo=30):
        self.cliente, self.cupo, self.plazo = cliente, cupo, plazo
        self.usadas, self.errores = 0, Counter()

    def chat(self, mensajes, herramientas=None, max_tokens=300, temperatura=0.0):
        if self.usadas >= self.cupo:
            return self._fallo("cupo agotado")
        self.usadas += 1
        try:
            r = self.cliente.chat(mensajes, herramientas, max_tokens, temperatura,
                                  espera=self.plazo)
        except httpx.HTTPError as e:     # sin conexión, plazo vencido...
            return self._fallo(type(e).__name__)
        if r.medida.error:               # 429 largo, 500, 503...
            self.errores[r.medida.error] += 1
        return r

    def _fallo(self, motivo):
        self.errores[motivo] += 1
        return Respuesta("", medida=Medida(error=motivo))
