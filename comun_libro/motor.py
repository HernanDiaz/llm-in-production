"""El motor de inferencia: el modelo de lenguaje cargado en la GPU y una forma de
pedirle respuestas, enteras o token a token.

Es la pieza que en producción hace un servidor de inferencia como vLLM. Aquí es
transformers sin más, para ver lo que pasa por dentro. Atiende una petición cada vez
(un candado lo garantiza): en el capítulo 3 se cambia por uno que agrupa peticiones.
"""
import re
import threading

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TextIteratorStreamer)

MODELO_GPU = "Qwen/Qwen3-4B-Instruct-2507"     # GPU T4 de Colab, en float16
MODELO_4BITS = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"   # el mismo, cuantizado
MODELO_CPU = "Qwen/Qwen3-1.7B"                  # sin GPU: más pequeño y lento


def cargar(nombre=None, bits=16):
    """Tokenizador y red. Los repositorios «bnb-4bit» ya traen su cuantización; con
    bits=8 o bits=4, bitsandbytes cuantiza el modelo al cargarlo (capítulo 4)."""
    gpu = torch.cuda.is_available()
    nombre = nombre or (MODELO_GPU if gpu else MODELO_CPU)
    tok = AutoTokenizer.from_pretrained(nombre)
    if bits in (4, 8):
        red = AutoModelForCausalLM.from_pretrained(
            nombre, dtype=torch.float16, device_map="cuda",
            quantization_config=cuantizacion(bits))
    elif "bnb-4bit" in nombre:
        red = AutoModelForCausalLM.from_pretrained(nombre, device_map="cuda")
    else:
        red = AutoModelForCausalLM.from_pretrained(
            nombre, dtype=torch.float16 if gpu else torch.float32,
            device_map="cuda" if gpu else "cpu")
    return nombre, tok, red.eval()


def cuantizacion(bits):
    """Configuración de bitsandbytes: enteros de 8 bits o NF4 de 4 bits, con los
    cálculos en float16."""
    if bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.float16)


def leer_llamadas(texto):
    """Separa el texto de las llamadas a herramientas que Qwen escribe entre
    <tool_call> y </tool_call>. Devuelve (texto, llamadas)."""
    import json
    llamadas = []
    for bloque in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", texto, re.S):
        try:
            datos = json.loads(bloque.strip(), strict=False)
            if isinstance(datos, dict) and "name" in datos:
                llamadas.append({"name": datos["name"],
                                 "arguments": datos.get("arguments") or {}})
        except ValueError:
            pass
    return texto.split("<tool_call>")[0].strip(), llamadas


class Motor:
    """El modelo y su cuenta de trabajo. generar() devuelve la respuesta entera;
    flujo() la va entregando a trozos mientras se genera."""

    def __init__(self, nombre=None, bits=16):
        self.nombre, self.tok, self.red = cargar(nombre, bits)
        self.candado = threading.Lock()   # una petición cada vez
        print(f"Motor: {self.nombre} en {self.red.device}")

    def _entrada(self, mensajes, herramientas):
        texto = self.tok.apply_chat_template(mensajes, tools=herramientas or None,
                                             tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        return self.tok(texto, return_tensors="pt").to(self.red.device)

    def _opciones(self, max_tokens, temperatura):
        opciones = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id,
                        do_sample=False, temperature=None, top_p=None, top_k=None)
        if temperatura > 0:
            opciones.update(do_sample=True, temperature=temperatura, top_p=0.8,
                            top_k=20)
        return opciones

    def generar(self, mensajes, herramientas=None, max_tokens=300, temperatura=0.0):
        """Respuesta entera: (texto, tokens de entrada, tokens de salida)."""
        with self.candado:
            entrada = self._entrada(mensajes, herramientas)
            with torch.no_grad():
                salida = self.red.generate(**entrada,
                                           **self._opciones(max_tokens, temperatura))
        nuevos = salida[0, entrada["input_ids"].shape[1]:]
        texto = self.tok.decode(nuevos, skip_special_tokens=True).strip()
        return texto, entrada["input_ids"].shape[1], len(nuevos)

    def flujo(self, mensajes, herramientas=None, max_tokens=300, temperatura=0.0):
        """Generador de trozos de texto según salen del modelo. La generación va en
        otro hilo; este solo lee lo que el streamer le pasa. Al final devuelve
        (tokens de entrada, tokens de salida)."""
        with self.candado:
            entrada = self._entrada(mensajes, herramientas)
            lector = TextIteratorStreamer(self.tok, skip_prompt=True,
                                          skip_special_tokens=True)
            hilo = threading.Thread(target=self._generar_en_hilo, args=(
                entrada, lector, self._opciones(max_tokens, temperatura)))
            hilo.start()
            texto = ""
            for trozo in lector:
                if trozo:
                    texto += trozo
                    yield trozo
            hilo.join()
        return entrada["input_ids"].shape[1], len(self.tok(texto)["input_ids"])

    def _generar_en_hilo(self, entrada, lector, opciones):
        with torch.no_grad():
            self.red.generate(**entrada, streamer=lector, **opciones)
