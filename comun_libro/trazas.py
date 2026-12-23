"""Trazas (capítulo 8): qué pasó dentro de cada consulta, paso a paso.

Sigue el modelo de OpenTelemetry. Cada consulta es una traza, hecha de tramos (spans):
uno para la consulta entera y, dentro de él, uno por cada búsqueda, cada llamada al
modelo y cada herramienta. Cada tramo tiene un nombre, un inicio, un final, un estado
y unos atributos (lo que interese de ese paso), y sabe cuál es su tramo padre. Los
tramos se guardan en una tabla de SQLite, de la que salen las métricas y las alertas.
"""
import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager

from asistente import NO_LO_SE, RECHAZO, Asistente


class Almacen:
    """Los tramos, en una tabla de SQLite."""

    def __init__(self, archivo=":memory:"):
        self.bd = sqlite3.connect(archivo, check_same_thread=False)
        self.candado = threading.Lock()
        self.bd.execute("CREATE TABLE IF NOT EXISTS tramos (traza TEXT, tramo TEXT, "
                        "padre TEXT, nombre TEXT, inicio REAL, fin REAL, "
                        "estado TEXT, atributos TEXT)")

    def guardar(self, t):
        with self.candado:
            self.bd.execute("INSERT INTO tramos VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (t["traza"], t["tramo"], t["padre"], t["nombre"],
                             t["inicio"], t["fin"], t["estado"],
                             json.dumps(t["atributos"], ensure_ascii=False)))
            self.bd.commit()

    def leer(self, sql, *parametros):
        with self.candado:
            return self.bd.execute(sql, parametros).fetchall()


class Trazador:
    """Abre tramos con «with trazador.tramo(nombre) as atributos:». El tramo que se
    abre dentro de otro, en el mismo hilo, es su hijo."""

    def __init__(self, almacen):
        self.almacen, self.local = almacen, threading.local()

    @contextmanager
    def tramo(self, nombre, **atributos):
        padre = getattr(self.local, "actual", None)
        t = {"traza": padre["traza"] if padre else uuid.uuid4().hex,
             "tramo": uuid.uuid4().hex[:16], "padre": padre and padre["tramo"],
             "nombre": nombre, "inicio": time.time(), "estado": "ok",
             "atributos": dict(atributos)}
        self.local.actual = t
        try:
            yield t["atributos"]
        except Exception as e:
            t["estado"], t["atributos"]["excepcion"] = "error", repr(e)[:200]
            raise
        finally:
            t["fin"] = time.time()
            self.local.actual = padre
            self.almacen.guardar(t)


class BuscadorTrazado:
    """El buscador, con un tramo por búsqueda: cuántos documentos y cuántos vacíos."""

    def __init__(self, buscador, trazador):
        self.buscador, self.trazador = buscador, trazador

    def buscar(self, consulta, *args, **kwargs):
        with self.trazador.tramo("buscar") as atributos:
            documentos = self.buscador.buscar(consulta, *args, **kwargs)
            atributos["documentos"] = len(documentos)
            atributos["vacios"] = sum(not d.strip() for d in documentos)
            return documentos


class TiendaTrazada:
    """Las herramientas de la tienda, con un tramo por uso y su error, si lo hay."""

    def __init__(self, tienda, trazador):
        self.tienda, self.trazador = tienda, trazador

    def usar(self, nombre, argumentos):
        with self.trazador.tramo("herramienta." + nombre,
                                 argumentos=argumentos) as atributos:
            resultado = self.tienda.usar(nombre, argumentos)
            if "error" in resultado:
                atributos["error"] = resultado["error"]
            return resultado


class AsistenteTrazado(Asistente):
    """El asistente con trazas: un tramo por consulta y uno por cada llamada al
    modelo, búsqueda y herramienta. Sin tocar una línea del asistente."""

    trazador = None          # se asigna en la clase hija o desde fuera

    def __init__(self, cliente, buscador, tienda=None, **kwargs):
        super().__init__(cliente, BuscadorTrazado(buscador, self.trazador), **kwargs)
        self.tienda = TiendaTrazada(self.tienda if tienda is None else tienda,
                                    self.trazador)

    def responder(self, mensaje):
        with self.trazador.tramo("consulta", mensaje=mensaje) as atributos:
            respuesta, registro = super().responder(mensaje)
            atributos.update(camino=registro.get("camino"),
                             bloqueo=registro.get("bloqueo"),
                             no_lo_se=respuesta.startswith(NO_LO_SE[:25]),
                             rechazo=respuesta == RECHAZO,
                             respuesta=respuesta[:300])
            return respuesta, registro

    def _modelo(self, paso, mensajes, herramientas=None, max_tokens=200, final=False):
        with self.trazador.tramo("modelo." + paso) as atributos:
            r = super()._modelo(paso, mensajes, herramientas, max_tokens, final)
            atributos.update(tokens_entrada=r.medida.tokens_entrada,
                             tokens_salida=r.medida.tokens_salida,
                             primer_token=round(r.medida.primer_token, 3),
                             error=r.medida.error, texto=r.texto[:100],
                             herramientas=[l["name"] for l in r.llamadas])
            return r
