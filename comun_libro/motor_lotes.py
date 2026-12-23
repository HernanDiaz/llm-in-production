"""Motores que atienden a varios clientes a la vez, con la misma interfaz que Motor
(generar y flujo), para ponerlos detrás del mismo servidor.

MotorAgrupado agrupa las peticiones que esperan y las genera juntas, en lote, con un
bucle de generación escrito a mano: así se ve qué hace un servidor de inferencia por
dentro. Un lote empieza y termina entero: lo que llega mientras tanto espera al
siguiente.

MotorContinuo usa los lotes continuos de transformers: en cada paso de generación
pueden entrar peticiones nuevas y salir las terminadas, como en vLLM.
"""
import queue
import threading

import torch
from transformers import ContinuousBatchingConfig, DynamicCache, GenerationConfig

from motor import Motor


def fin_de(red):
    """Los tokens que marcan el final de una respuesta."""
    fin = red.generation_config.eos_token_id
    return set(fin) if isinstance(fin, list) else {fin}


class Peticion:
    """Lo que el motor necesita de una petición y la cola por la que devuelve sus
    tokens, uno a uno; None marca el final."""

    def __init__(self, ids, max_tokens):
        self.ids, self.max_tokens = ids, max_tokens
        self.cola = queue.Queue()


class MotorEnLotes(Motor):
    """Lo común a los dos: recibir peticiones y devolver el texto según llegan los
    tokens. Las subclases deciden cómo se generan (_tokens)."""

    def _tokens(self, mensajes, herramientas, max_tokens):
        """Los tokens de la respuesta según salen (un generador)."""
        raise NotImplementedError

    def flujo(self, mensajes, herramientas=None, max_tokens=300, temperatura=0.0):
        """Trozos de texto según salen; al final, (tokens de entrada, de salida).
        Siempre genera de forma voraz, como pide el asistente."""
        n_entrada, salida, texto = 0, [], ""
        for n_entrada, token in self._tokens(mensajes, herramientas, max_tokens):
            salida.append(token)
            nuevo = self.tok.decode(salida, skip_special_tokens=True)
            if nuevo.endswith("\ufffd"):     # un carácter a medias: esperar al resto
                continue
            if len(nuevo) > len(texto):
                yield nuevo[len(texto):]
                texto = nuevo
        return n_entrada, len(salida)

    def generar(self, mensajes, herramientas=None, max_tokens=300, temperatura=0.0):
        n_entrada, salida = 0, []
        for n_entrada, token in self._tokens(mensajes, herramientas, max_tokens):
            salida.append(token)
        texto = self.tok.decode(salida, skip_special_tokens=True).strip()
        return texto, n_entrada, len(salida)

    def _ids(self, mensajes, herramientas):
        return self._entrada(mensajes, herramientas)["input_ids"][0].tolist()


class MotorAgrupado(MotorEnLotes):
    """Un hilo de trabajo toma todas las peticiones que esperan (hasta «maximo») y
    las genera juntas. Las que llegan mientras tanto esperan a que acabe el lote."""

    def __init__(self, nombre=None, maximo=16, bits=16):
        super().__init__(nombre, bits)
        self.maximo, self.pendientes = maximo, queue.Queue()
        self.fin = fin_de(self.red)
        threading.Thread(target=self._trabajar, daemon=True).start()

    def _tokens(self, mensajes, herramientas, max_tokens):
        p = Peticion(self._ids(mensajes, herramientas), max_tokens)
        self.pendientes.put(p)
        while (token := p.cola.get()) is not None:
            yield len(p.ids), token

    def _trabajar(self):
        while True:
            lote = [self.pendientes.get()]           # espera a que haya alguna
            while len(lote) < self.maximo and not self.pendientes.empty():
                lote.append(self.pendientes.get())
            with torch.no_grad():
                self._generar_lote(lote)

    def _generar_lote(self, lote):
        """Generación voraz de un lote, paso a paso, con la caché de claves y valores.
        Las entradas se rellenan por la izquierda para que todas acaben a la vez."""
        largo = max(len(p.ids) for p in lote)
        relleno = self.tok.pad_token_id or 0
        ids = torch.tensor([[relleno] * (largo - len(p.ids)) + p.ids for p in lote],
                           device=self.red.device)
        mascara = torch.tensor([[0] * (largo - len(p.ids)) + [1] * len(p.ids)
                                for p in lote], device=self.red.device)
        posiciones = (mascara.cumsum(-1) - 1).clamp(min=0)
        cache = DynamicCache()
        activas = list(range(len(lote)))
        escritos = [0] * len(lote)
        while activas:
            salida = self.red(input_ids=ids, attention_mask=mascara,
                              position_ids=posiciones, past_key_values=cache,
                              use_cache=True, logits_to_keep=1)  # solo el último
            siguientes = salida.logits[:, -1].argmax(-1)
            for i in list(activas):
                token = int(siguientes[i])
                if token in self.fin:
                    lote[i].cola.put(None)
                    activas.remove(i)
                    continue
                lote[i].cola.put(token)
                escritos[i] += 1
                if escritos[i] == lote[i].max_tokens:
                    lote[i].cola.put(None)
                    activas.remove(i)
            # Un paso más para todas, también las terminadas: el lote va junto.
            ids = siguientes[:, None]
            mascara = torch.cat([mascara, torch.ones_like(ids)], dim=1)
            posiciones = posiciones[:, -1:] + 1


class MotorContinuo(MotorEnLotes):
    """Lotes continuos con el gestor de transformers: cada petición entra en cuanto
    hay sitio y sale en cuanto termina, sin esperar a las demás."""

    def __init__(self, nombre=None, memoria=0.5, compartir_prefijos=False, bits=16):
        """memoria: fracción de la memoria libre de la GPU para caché y cálculos.
        compartir_prefijos: reutilizar la caché de los comienzos repetidos (se ve en el
        capítulo 5). bits: 16, 8 o 4 (capítulo 4)."""
        super().__init__(nombre, bits)
        self.fin = fin_de(self.red)
        generacion = GenerationConfig(do_sample=False, max_new_tokens=300,
                                      eos_token_id=list(self.fin),
                                      pad_token_id=self.tok.pad_token_id)
        lotes = ContinuousBatchingConfig(max_memory_percent=memoria,
                                         allow_block_sharing=compartir_prefijos)
        self.gestor = self.red.init_continuous_batching(
            generation_config=generacion, continuous_batching_config=lotes)
        self.gestor.start()

    def cerrar(self):
        self.gestor.stop(block=True)

    def _tokens(self, mensajes, herramientas, max_tokens):
        ids = self._ids(mensajes, herramientas)
        peticion = self.gestor.add_request(ids, max_new_tokens=max_tokens,
                                           streaming=True)
        vistos = 0
        for resultado in self.gestor.request_id_iter(peticion):
            for token in resultado.generated_tokens[vistos:]:
                if token not in self.fin:
                    yield len(ids), token
            vistos = len(resultado.generated_tokens)


class MotorRepartido(MotorContinuo):
    """MotorContinuo con un repartidor (capítulo 7). En MotorContinuo, cada petición
    busca sus resultados en la cola común del gestor y devuelve a la cola los de las
    demás: con decenas de peticiones a la vez, todas dan vueltas a la misma cola, y los
    resultados de una petición que ya nadie espera se quedan dando vueltas para
    siempre. Aquí un solo hilo recoge todos los resultados y entrega a cada petición
    los suyos; si el cliente se va, la petición se cancela y sus restos se tiran."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.colas, self.candado_colas, self.numero = {}, threading.Lock(), 0
        threading.Thread(target=self._repartir, daemon=True).start()

    def _repartir(self):
        for resultado in self.gestor:
            with self.candado_colas:
                cola = self.colas.get(resultado.request_id)
            if cola is not None:
                cola.put(resultado)

    def _tokens(self, mensajes, herramientas, max_tokens):
        ids = self._ids(mensajes, herramientas)
        cola = queue.Queue()
        with self.candado_colas:
            self.numero += 1
            identificador = f"p{self.numero}"
            self.colas[identificador] = cola
        self.gestor.add_request(ids, request_id=identificador,
                                max_new_tokens=max_tokens, streaming=True)
        vistos, terminada = 0, False
        try:
            while not terminada:
                try:
                    resultado = cola.get(timeout=1)
                except queue.Empty:
                    if not self.gestor.is_running():
                        raise RuntimeError("El gestor de lotes se ha parado.")
                    continue
                for token in resultado.generated_tokens[vistos:]:
                    if token not in self.fin:
                        yield len(ids), token
                vistos = len(resultado.generated_tokens)
                terminada = resultado.is_finished()
        finally:
            with self.candado_colas:
                del self.colas[identificador]
            if not terminada:
                self.gestor.cancel_request(identificador)
