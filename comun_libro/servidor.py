"""El servidor: el motor detrás de una API web compatible con la de OpenAI.

Con la misma API que usan las plataformas (OpenAI, Groq, vLLM...), el asistente no
sabe ni le importa quién genera las respuestas: cambiar de modelo propio a una
plataforma es cambiar una dirección. Solo se implementa lo que usa el libro:
POST /v1/chat/completions, con herramientas y con «stream», y GET /salud.
"""
import json
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from motor import leer_llamadas


def crear_app(motor):
    """La aplicación web alrededor de un motor (motor.Motor o compatible)."""
    app = FastAPI()

    @app.get("/salud")
    def salud():
        return {"modelo": motor.nombre, "estado": "ok"}

    @app.post("/v1/chat/completions")
    def completar(peticion: dict):
        mensajes = peticion["messages"]
        herramientas = peticion.get("tools")
        max_tokens = peticion.get("max_tokens") or peticion.get(
            "max_completion_tokens") or 300
        temperatura = peticion.get("temperature") or 0.0
        llegada = time.time()
        if peticion.get("stream"):
            return StreamingResponse(
                _en_flujo(motor, mensajes, herramientas, max_tokens, temperatura),
                media_type="text/event-stream")
        texto, n_entrada, n_salida = motor.generar(mensajes, herramientas,
                                                   max_tokens, temperatura)
        contenido, llamadas = leer_llamadas(texto)
        mensaje = {"role": "assistant", "content": contenido}
        if llamadas:
            mensaje["tool_calls"] = [
                {"id": f"llamada_{i}", "type": "function",
                 "function": {"name": l["name"],
                              "arguments": json.dumps(l["arguments"],
                                                      ensure_ascii=False)}}
                for i, l in enumerate(llamadas)]
        return {"id": uuid.uuid4().hex, "object": "chat.completion",
                "model": motor.nombre, "created": int(llegada),
                "choices": [{"index": 0, "message": mensaje,
                             "finish_reason": "tool_calls" if llamadas else "stop"}],
                "usage": {"prompt_tokens": n_entrada, "completion_tokens": n_salida,
                          "total_tokens": n_entrada + n_salida}}

    return app


def _en_flujo(motor, mensajes, herramientas, max_tokens, temperatura):
    """Eventos «data: {...}» con cada trozo de texto, como la API de OpenAI. El
    último lleva los tokens gastados; después, «data: [DONE]»."""
    identificador = uuid.uuid4().hex
    trozos = motor.flujo(mensajes, herramientas, max_tokens, temperatura)
    while True:
        try:
            trozo = next(trozos)
        except StopIteration as fin:
            n_entrada, n_salida = fin.value
            break
        evento = {"id": identificador, "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": {"content": trozo}}]}
        yield f"data: {json.dumps(evento, ensure_ascii=False)}\n\n"
    final = {"id": identificador, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": n_entrada, "completion_tokens": n_salida}}
    yield f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n"


def arrancar(motor, puerto=8000):
    """Arranca el servidor en un hilo aparte (sirve igual en Colab que en un
    programa) y espera a que responda. Devuelve el objeto uvicorn.Server: para
    pararlo, servidor.should_exit = True. FastAPI atiende cada petición en un hilo
    de un grupo de 40: caben 40 peticiones a la vez esperando turno ante el motor."""
    configuracion = uvicorn.Config(crear_app(motor), host="127.0.0.1", port=puerto,
                                   log_level="warning")
    servidor = uvicorn.Server(configuracion)
    threading.Thread(target=servidor.run, daemon=True).start()
    while not servidor.started:
        time.sleep(0.1)
    return servidor
