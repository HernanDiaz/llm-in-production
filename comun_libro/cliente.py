"""El cliente: habla con cualquier servicio compatible con la API de OpenAI (nuestro
servidor, vLLM, Groq...) y mide cada petición.

Cada respuesta viene con su medida: tiempo hasta el primer token (lo que el cliente
espera antes de ver algo), tiempo total y tokens. Son las cifras de todo el libro.
"""
import json
import time
from dataclasses import dataclass, field

import httpx

LOCAL = "http://127.0.0.1:8000/v1"
GROQ = "https://api.groq.com/openai/v1"


@dataclass
class Medida:
    """Lo que ha costado una petición."""
    primer_token: float = 0.0   # segundos hasta el primer trozo de texto
    total: float = 0.0          # segundos hasta el final
    tokens_entrada: int = 0
    tokens_salida: int = 0
    error: str = ""
    espera: float = 0.0         # segundos esperando por el límite de la plataforma

    @property
    def tokens_por_segundo(self):
        escritura = self.total - self.primer_token
        return self.tokens_salida / escritura if escritura > 0 else 0.0


@dataclass
class Respuesta:
    texto: str
    llamadas: list = field(default_factory=list)   # [{"name", "arguments"}]
    medida: Medida = field(default_factory=Medida)


class Cliente:
    """Un servicio y un modelo. Con clave=None no se manda cabecera de clave (el
    servidor propio no la pide). «extra» son opciones propias del servicio que se
    añaden a cada petición; por ejemplo, {"reasoning_effort": "none"} para que un
    modelo que razona conteste directamente. Un modelo que razona gasta tokens
    antes de escribir la respuesta: minimo_tokens le deja margen aunque la
    aplicación pida, por ejemplo, 3 tokens para una clasificación."""

    def __init__(self, url=LOCAL, modelo="local", clave=None, espera=300, extra=None,
                 minimo_tokens=0):
        self.url, self.modelo, self.clave = url.rstrip("/"), modelo, clave
        self.extra, self.minimo_tokens = extra or {}, minimo_tokens
        self.http = httpx.Client(timeout=espera)

    def _cabeceras(self):
        return {"Authorization": f"Bearer {self.clave}"} if self.clave else {}

    def _cuerpo(self, mensajes, herramientas, max_tokens, temperatura, flujo):
        cuerpo = {"model": self.modelo, "messages": mensajes,
                  "max_tokens": max(max_tokens, self.minimo_tokens),
                  "temperature": temperatura, **self.extra}
        if herramientas:
            cuerpo["tools"] = herramientas
        if flujo:
            cuerpo.update(stream=True, stream_options={"include_usage": True})
        return cuerpo

    @staticmethod
    def _esperar(r, intento, medida):
        """Ante un 429 (límite de peticiones o de tokens por minuto), espera lo que
        diga la plataforma en «retry-after» y devuelve True para reintentar. Si la
        espera es larga (el cupo del día) o ya se ha reintentado mucho, se rinde."""
        if r.status_code != 429 or intento >= 8:
            return False
        segundos = float(r.headers.get("retry-after", 10))
        if segundos > 120:
            return False
        medida.espera += segundos
        time.sleep(segundos)
        return True

    def chat(self, mensajes, herramientas=None, max_tokens=300, temperatura=0.0,
             espera=None):
        """Respuesta entera. El primer token llega a la vez que todo lo demás.
        «espera» cambia, solo para esta petición, el tiempo de espera del cliente."""
        inicio, medida = time.perf_counter(), Medida()
        for intento in range(9):
            r = self.http.post(f"{self.url}/chat/completions",
                               headers=self._cabeceras(),
                               json=self._cuerpo(mensajes, herramientas, max_tokens,
                                                 temperatura, False),
                               timeout=espera or httpx.USE_CLIENT_DEFAULT)
            if not self._esperar(r, intento, medida):
                break
        total = time.perf_counter() - inicio
        if r.status_code != 200:
            medida.primer_token = medida.total = total
            medida.error = str(r.status_code)
            return Respuesta("", medida=medida)
        datos = r.json()
        mensaje = datos["choices"][0]["message"]
        llamadas = []
        for l in mensaje.get("tool_calls") or []:
            try:
                argumentos = json.loads(l["function"]["arguments"] or "{}")
            except ValueError:
                argumentos = {}
            llamadas.append({"name": l["function"]["name"], "arguments": argumentos})
        uso = datos.get("usage") or {}
        medida.primer_token = medida.total = total
        medida.tokens_entrada = uso.get("prompt_tokens", 0)
        medida.tokens_salida = uso.get("completion_tokens", 0)
        return Respuesta(mensaje.get("content") or "", llamadas, medida)

    def flujo(self, mensajes, max_tokens=300, temperatura=0.0, al_recibir=None):
        """Respuesta en streaming. al_recibir(trozo), si se da, se llama con cada
        trozo según llega (para mostrarlo al cliente)."""
        inicio = time.perf_counter()
        medida, texto = Medida(), ""
        for intento in range(9):
            with self.http.stream("POST", f"{self.url}/chat/completions",
                                  headers=self._cabeceras(),
                                  json=self._cuerpo(mensajes, None, max_tokens,
                                                    temperatura, True)) as r:
                if self._esperar(r, intento, medida):
                    continue
                texto = self._leer_flujo(r, inicio, medida, al_recibir)
                break
        medida.total = time.perf_counter() - inicio
        return Respuesta(texto.strip(), medida=medida)

    @staticmethod
    def _leer_flujo(r, inicio, medida, al_recibir):
        """Lee los eventos «data: {...}» y devuelve el texto completo."""
        if r.status_code != 200:
            medida.error = str(r.status_code)
            return ""
        texto = ""
        for linea in r.iter_lines():
            if not linea.startswith("data: ") or linea == "data: [DONE]":
                continue
            evento = json.loads(linea[6:])
            # Groq manda los tokens gastados dentro de «x_groq».
            uso = evento.get("usage") or (evento.get("x_groq") or {}).get("usage")
            if uso:
                medida.tokens_entrada = uso.get("prompt_tokens", 0)
                medida.tokens_salida = uso.get("completion_tokens", 0)
            for opcion in evento.get("choices") or []:
                trozo = (opcion.get("delta") or {}).get("content")
                if trozo:
                    if not texto:
                        medida.primer_token = time.perf_counter() - inicio
                    texto += trozo
                    if al_recibir:
                        al_recibir(trozo)
        return texto
