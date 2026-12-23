"""El panel del asistente (capítulo 12): una página HTML que se genera con lo que hay
en la base de datos del día, sin servidor ni bibliotecas de gráficos.

Lee dos tablas: «mensajes», con una fila por mensaje (cuándo llegó, cómo acabó,
cuánto tardó, si subió al modelo grande...), y «tramos», las trazas del capítulo 8.
De ellas salen las cifras de la cabecera, tres gráficas por minuto, las alertas, el
canario y el tiempo de cada paso. Las gráficas son SVG escrito a mano: rectángulos
y líneas.
"""
import html
import json
import math
import sqlite3
from collections import Counter, defaultdict

OBJETIVO = 30            # segundos: más tarde, el cliente se ha ido
COLORES = {"bien": "#2e6f9e", "mal": "#d1495b", "reserva": "#edae49",
           "rechazada": "#9e9e9e", "tarde": "#6a4c93", "error": "#000000",
           "cortada": "#8c564b"}
ANCHO, ALTO, MARGEN = 760, 170, 40


def filas(bd):
    cursor = bd.execute("SELECT * FROM mensajes")
    nombres = [c[0] for c in cursor.description]
    return [dict(zip(nombres, f)) for f in cursor.fetchall()]


def percentil(valores, p):
    valores = sorted(valores)
    return valores[min(len(valores) - 1, int(p / 100 * len(valores)))] if valores else 0


def por_minuto(mensajes):
    minutos = defaultdict(list)
    for m in mensajes:
        minutos[int(m["llegada"] // 60)].append(m)
    return [minutos[i] for i in range(max(minutos) + 1)]


# --- Las gráficas ----------------------------------------------------------------

def lienzo(contenido, minutos, maximo, bandas, eje):
    """Un SVG con el eje de los minutos, las bandas de las incidencias y el eje
    vertical hasta «maximo»."""
    ancho = (ANCHO - MARGEN) / minutos
    partes = []
    for nombre, (desde, hasta) in bandas.items():
        x = MARGEN + desde / 60 * ancho
        partes.append(f'<rect x="{x:.1f}" y="0" height="{ALTO}" fill="#f2eee3" '
                      f'width="{(hasta - desde) / 60 * ancho:.1f}"/>'
                      f'<text x="{x + 3:.1f}" y="11" font-size="9" '
                      f'fill="#7a7a7a">{html.escape(nombre)}</text>')
    for v in (0, maximo / 2, maximo):
        y = ALTO - 15 - v / maximo * (ALTO - 40)
        partes.append(f'<text x="{MARGEN - 4}" y="{y + 3:.1f}" font-size="9" '
                      f'text-anchor="end" fill="#555">{v:g}</text>'
                      f'<line x1="{MARGEN}" x2="{ANCHO}" y1="{y:.1f}" y2="{y:.1f}" '
                      f'stroke="#e5e5e5"/>')
    for m in range(0, minutos + 1, 3):
        partes.append(f'<text x="{MARGEN + m * ancho:.1f}" y="{ALTO - 2}" '
                      f'font-size="9" text-anchor="middle" fill="#555">{m}</text>')
    partes.append(f'<text x="4" y="12" font-size="9" fill="#555">{eje}</text>')
    return (f'<svg viewBox="0 0 {ANCHO + 12} {ALTO}" width="100%">'
            + "".join(partes) + contenido + "</svg>")


def barras(minutos, bandas):
    """Mensajes que llegan cada minuto, apilados según cómo acaban."""
    maximo = 10 * math.ceil(max(len(m) for m in minutos) / 10)   # un número redondo
    ancho, partes = (ANCHO - MARGEN) / len(minutos), []
    for i, propios in enumerate(minutos):
        y = ALTO - 15
        cuenta = Counter(m["desenlace"] for m in propios)
        for desenlace, color in COLORES.items():
            alto = cuenta[desenlace] / maximo * (ALTO - 40)
            if alto:
                y -= alto
                partes.append(f'<rect x="{MARGEN + i * ancho + 1:.1f}" y="{y:.1f}" '
                              f'width="{ancho - 2:.1f}" height="{alto:.1f}" '
                              f'fill="{color}"><title>minuto {i}: {cuenta[desenlace]}'
                              f' {desenlace}</title></rect>')
    return lienzo("".join(partes), len(minutos), maximo, bandas, "mensajes")


def lineas(series, minutos, maximo, bandas, eje, objetivo=None):
    """Una línea por serie (nombre -> (color, valores por minuto))."""
    ancho, partes = (ANCHO - MARGEN) / minutos, []
    def y(v):
        return ALTO - 15 - min(v, maximo) / maximo * (ALTO - 40)
    if objetivo is not None:
        partes.append(f'<line x1="{MARGEN}" x2="{ANCHO}" y1="{y(objetivo):.1f}" '
                      f'y2="{y(objetivo):.1f}" stroke="#d1495b" '
                      f'stroke-dasharray="4 3"/>')
    for nombre, (color, valores) in series.items():
        puntos = " ".join(f"{MARGEN + (i + 0.5) * ancho:.1f},{y(v):.1f}"
                          for i, v in enumerate(valores) if v is not None)
        partes.append(f'<polyline points="{puntos}" fill="none" stroke="{color}" '
                      f'stroke-width="1.6"><title>{nombre}</title></polyline>')
    return lienzo("".join(partes), minutos, maximo, bandas, eje)


# --- Las alertas -----------------------------------------------------------------

def alertas(minutos, bd):
    """Reglas sencillas, minuto a minuto, como las del capítulo 8."""
    avisos = []
    for i, propios in enumerate(minutos):
        motivos = Counter(m["camino"] for m in propios if m["desenlace"] == "reserva")
        for motivo, n in motivos.items():
            if n >= 2:
                avisos.append((i, "reservas", f"{n} reservas por «{motivo}»"))
        rechazadas = sum(m["desenlace"] == "rechazada" for m in propios)
        if rechazadas >= 5:
            avisos.append((i, "puerta", f"{rechazadas} mensajes rechazados"))
        lentos = [m["segundos"] for m in propios if m["desenlace"] != "rechazada"]
        if lentos and percentil(lentos, 95) > OBJETIVO:
            avisos.append((i, "tiempo", f"p95 de {percentil(lentos, 95):.0f} s"))
    inicio = bd.execute("SELECT MIN(inicio) FROM tramos").fetchone()[0]
    vistos = set()
    for instante, atributos in bd.execute("SELECT inicio, atributos FROM tramos "
                                          "WHERE nombre = 'grande' ORDER BY inicio"):
        error = json.loads(atributos).get("error")
        if error and error not in vistos:      # el primero de cada tipo
            vistos.add(error)
            avisos.append((int((instante - inicio) // 60), "plataforma",
                           f"el modelo grande falla: {error}"))
    return sorted(avisos)


# --- La página -------------------------------------------------------------------

def tabla(cabecera, filas_):
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in cabecera)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in f)
                 + "</tr>" for f in filas_)
    return f"<table><tr>{th}</tr>{tr}</table>"


def generar(archivo_bd, archivo_html, resultados, bandas):
    """resultados: las cifras de las pasadas («producción» y «capítulo 1»);
    bandas: nombre -> (desde, hasta) en segundos, las incidencias del día."""
    bd = sqlite3.connect(archivo_bd)
    mensajes = filas(bd)
    minutos = por_minuto(mensajes)
    hoy, antes = resultados["producción"], resultados.get("capítulo 1")
    p50 = [percentil([m["segundos"] for m in x if m["desenlace"] != "rechazada"], 50)
           if x else None for x in minutos]
    p95 = [percentil([m["segundos"] for m in x if m["desenlace"] != "rechazada"], 95)
           if x else None for x in minutos]
    cache = [100 * sum(m["camino"] == "caché" for m in x) / len(x) if x else None
             for x in minutos]
    grande, acumulado = [], 0
    for x in minutos:
        acumulado += sum(m["grande"] for m in x)
        grande.append(acumulado)

    cifras = [("mensajes", hoy["mensajes"]),
              ("a tiempo", f'{100 * hoy["a tiempo"] / hoy["mensajes"]:.1f} %'),
              ("bien entre las atendidas",
               f'{100 * hoy["bien entre las atendidas"]:.0f} %'),
              ("p95", f'{hoy["p95"]:.1f} s'),
              ("de la caché", hoy["caché"]),
              ("llamadas al grande", hoy.get("llamadas al grande", 0)),
              ("coste por mil mensajes", f'{hoy["coste"]["por mil mensajes"]:.2f} $')]
    tarjetas = "".join(f'<div class="tarjeta"><div class="valor">{str(v).replace(".", ",")}</div>'
                       f'<div class="nombre">{n}</div></div>' for n, v in cifras)
    leyenda = " ".join(f'<span style="color:{c}">■</span> {d}'
                       for d, c in COLORES.items())
    pasos = bd.execute("SELECT nombre, COUNT(*), AVG(fin - inicio), "
                       "SUM(estado = 'error') FROM tramos GROUP BY nombre "
                       "ORDER BY AVG(fin - inicio) DESC").fetchall()
    canario = [(v, d["mensajes"], d["bien"],
                f'{100 * d["bien"] / max(1, d["mensajes"]):.0f} %',
                d["fuera de tema"], d["suben al grande"])
               for v, d in hoy["canario"].items()]
    avisos = alertas(minutos, bd)
    avisos = (tabla(["minuto", "tipo", "detalle"], avisos) if avisos
              else "<p>Ninguna.</p>")
    comparacion = ""
    if antes:
        claves = ["mensajes", "a tiempo", "p50", "p95", "máximo", "minutos"]
        comparacion = "<h2>Frente al servidor del capítulo 1</h2>" + tabla(
            ["", "capítulo 1", "producción"],
            [(k, antes[k], hoy[k]) for k in claves]
            + [(d, antes["desenlaces"].get(d, 0), hoy["desenlaces"].get(d, 0))
               for d in COLORES]
            + [("coste por mil mensajes ($)", antes["coste"]["por mil mensajes"],
                hoy["coste"]["por mil mensajes"])])
    pagina = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Ciclos Norte · el asistente</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px auto; max-width: 800px;
       color: #222; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 15px; margin-top: 28px; }}
.tarjetas {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.tarjeta {{ border: 1px solid #ddd; border-radius: 6px; padding: 8px 12px; }}
.valor {{ font-size: 18px; font-weight: 600; }}
.nombre {{ font-size: 11px; color: #666; }}
table {{ border-collapse: collapse; font-size: 12px; }}
td, th {{ border-bottom: 1px solid #eee; padding: 3px 10px; text-align: left; }}
.leyenda {{ font-size: 11px; }}
</style></head><body>
<h1>Ciclos Norte · el asistente, hoy</h1>
<div class="tarjetas">{tarjetas}</div>
<h2>Mensajes por minuto, según cómo acaban</h2>
<div class="leyenda">{leyenda}</div>
{barras(minutos, bandas)}
<h2>Segundos hasta la respuesta: p50 (azul), p95 (morado) y objetivo</h2>
{lineas({"p50": ("#2e6f9e", p50), "p95": ("#6a4c93", p95)}, len(minutos), 60,
        bandas, "segundos", OBJETIVO)}
<h2>Respuestas de la caché (%, azul) y del modelo grande (acumuladas, naranja)</h2>
{lineas({"caché (%)": ("#2e6f9e", cache), "grande": ("#edae49", grande)},
        len(minutos), 100, bandas, "")}
<h2>Alertas</h2>
{avisos}
<h2>Canario</h2>
{tabla(["versión", "mensajes", "bien", "% bien", "fuera de tema", "suben al grande"],
       canario)}
<h2>Pasos (trazas)</h2>
{tabla(["paso", "veces", "segundos de media", "errores"],
       [(n, v, f"{s:.2f}", e) for n, v, s, e in pasos])}
{comparacion}
</body></html>"""
    with open(archivo_html, "w", encoding="utf-8") as f:
        f.write(pagina)
    bd.close()
