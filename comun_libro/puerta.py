"""La puerta del asistente (capítulo 7): decide qué consultas entran, cuáles esperan y
cuáles se rechazan, para que un pico de tráfico no hunda el servicio.

- Admisión: como mucho «en_curso» consultas a la vez; las demás esperan en una cola,
  y si una espera más de «espera_maxima» segundos, se rechaza con un mensaje amable.
- Límite por cliente: como mucho «por_minuto» mensajes de un mismo cliente en el
  último minuto.
- Degradación: si al entrar hay «degradar_con» consultas o más esperando, la consulta
  se atiende en modo degradado (más barato).
Cualquiera de las tres se desactiva con None.
"""
import threading
import time
from collections import defaultdict, deque

OCUPADOS = ("Ahora mismo estamos atendiendo a muchos clientes. Vuelve a escribirnos "
            "en unos minutos, por favor.")
DEMASIADOS = ("Has enviado muchos mensajes seguidos. Espera un momento antes de "
              "escribir de nuevo, por favor.")


class Rechazo(Exception):
    """La consulta no entra; el texto es la respuesta que recibe el cliente."""


class Puerta:
    def __init__(self, en_curso=None, espera_maxima=None, por_minuto=None,
                 degradar_con=None):
        self.en_curso, self.espera_maxima = en_curso, espera_maxima
        self.por_minuto, self.degradar_con = por_minuto, degradar_con
        self.condicion = threading.Condition()
        self.dentro, self.esperando = 0, 0
        self.mensajes = defaultdict(deque)       # cliente -> instantes recientes

    def entrar(self, cliente):
        """Espera turno y devuelve el modo («normal» o «degradado»), o lanza Rechazo."""
        ahora = time.monotonic()
        with self.condicion:
            if self.por_minuto is not None:
                recientes = self.mensajes[cliente]
                while recientes and ahora - recientes[0] > 60:
                    recientes.popleft()
                if len(recientes) >= self.por_minuto:
                    raise Rechazo(DEMASIADOS)
                recientes.append(ahora)
            modo = ("degradado" if self.degradar_con is not None
                    and self.esperando >= self.degradar_con else "normal")
            if self.en_curso is not None:
                self.esperando += 1
                try:
                    while self.dentro >= self.en_curso:
                        resto = None
                        if self.espera_maxima is not None:
                            resto = ahora + self.espera_maxima - time.monotonic()
                            if resto <= 0:
                                raise Rechazo(OCUPADOS)
                        self.condicion.wait(resto)
                finally:
                    self.esperando -= 1
            self.dentro += 1
            return modo

    def salir(self):
        with self.condicion:
            self.dentro -= 1
            self.condicion.notify()
