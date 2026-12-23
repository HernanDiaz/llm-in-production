"""Pruebas de carga: muchos clientes a la vez contra el asistente, y las cifras que
importan en producción.

Cada cliente simulado llega en su momento (según un calendario de llegadas), hace
su consulta en su propio hilo y anota: cuándo vio el primer texto, cuándo terminó y
si la respuesta era correcta.
"""
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from asistente import Asistente, comprobar


def llegadas_poisson(n, por_minuto, semilla=0):
    """Instantes de llegada (segundos desde el inicio) de n clientes que llegan al
    azar, con una media de por_minuto clientes por minuto: los huecos entre uno y
    otro siguen una distribución exponencial, como en una tienda de verdad."""
    azar = random.Random(semilla)
    t, instantes = 0.0, []
    for _ in range(n):
        instantes.append(t)
        t += azar.expovariate(por_minuto / 60)
    return instantes


class BuscadorCompartido:
    """El buscador usa la GPU. Cada hilo que la usa reserva en ella memoria propia
    (unos 40 MB), así que todas las búsquedas las hace un mismo hilo, de una en una."""

    def __init__(self, buscador):
        self.buscador, self.hilo = buscador, ThreadPoolExecutor(max_workers=1)

    def buscar(self, *args, **kwargs):
        return self.hilo.submit(self.buscador.buscar, *args, **kwargs).result()


def atender(cliente, buscador, caso, flujo=True, clase=Asistente):
    """Una consulta de principio a fin, medida desde que llega el cliente. «clase»
    permite probar variantes del asistente."""
    marca = {"primer_texto": None}
    inicio = time.perf_counter()

    def al_recibir(_trozo):
        if marca["primer_texto"] is None:
            marca["primer_texto"] = time.perf_counter() - inicio

    asistente = clase(cliente, buscador, flujo=flujo, al_recibir=al_recibir)
    try:
        respuesta, registro = asistente.responder(caso["consulta"])
        error = next((l["error"] for l in registro["llamadas"] if l["error"]), "")
    except Exception as e:   # un fallo del servicio no debe parar la prueba
        respuesta, registro, error = "", {"llamadas": []}, repr(e)[:200]
    total = time.perf_counter() - inicio
    return {"consulta": caso["consulta"], "grupo": caso["grupo"],
            "respuesta": respuesta, "camino": registro.get("camino",
                                                           registro.get("bloqueo")),
            "primer_texto": marca["primer_texto"] if marca["primer_texto"] else total,
            "total": total, "error": error,
            "bien": (not error) and comprobar(caso, respuesta, registro),
            "llamadas": registro["llamadas"]}


def prueba_de_carga(cliente, buscador, casos, instantes, flujo=True, hilos=64,
                    clase=Asistente):
    """Lanza cada caso en su instante y espera a que terminen todos. Devuelve una
    fila por consulta, con su llegada."""
    buscador = BuscadorCompartido(buscador)
    resultados = [None] * len(casos)
    inicio = time.perf_counter()

    def lanzar(i):
        espera = instantes[i] - (time.perf_counter() - inicio)
        if espera > 0:
            time.sleep(espera)
        fila = atender(cliente, buscador, casos[i], flujo, clase)
        resultados[i] = {"llegada": instantes[i], **fila}

    with ThreadPoolExecutor(max_workers=hilos) as grupo:
        list(grupo.map(lanzar, range(len(casos))))
    return resultados


def percentil(valores, p):
    return float(np.percentile(valores, p)) if len(valores) else float("nan")


def resumen(filas, duracion=None):
    """Las cifras de un experimento: latencias (p50 y p95), errores, aciertos y
    consultas por minuto atendidas."""
    primer = [f["primer_texto"] for f in filas if not f["error"]]
    total = [f["total"] for f in filas if not f["error"]]
    duracion = duracion or max(f["llegada"] + f["total"] for f in filas)
    return {"consultas": len(filas),
            "aciertos": sum(f["bien"] for f in filas),
            "errores": sum(bool(f["error"]) for f in filas),
            "primer_texto_p50": round(percentil(primer, 50), 2),
            "primer_texto_p95": round(percentil(primer, 95), 2),
            "total_p50": round(percentil(total, 50), 2),
            "total_p95": round(percentil(total, 95), 2),
            "por_minuto": round(len(filas) / duracion * 60, 2)}
