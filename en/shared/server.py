"""The server: the engine behind a web API compatible with OpenAI's.

With the same API the platforms use (OpenAI, Groq, vLLM...), the assistant neither
knows nor cares who generates the answers: moving from our own model to a
platform means changing an address. Only what the book uses is implemented:
POST /v1/chat/completions, with tools and with “stream”, and GET /health.
"""
import json
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from engine import read_calls


def create_app(engine):
    """The web application around an engine (engine.Engine or compatible)."""
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"model": engine.name, "status": "ok"}

    @app.post("/v1/chat/completions")
    def complete(request: dict):
        messages = request["messages"]
        tools = request.get("tools")
        max_tokens = request.get("max_tokens") or request.get(
            "max_completion_tokens") or 300
        temperature = request.get("temperature") or 0.0
        arrival = time.time()
        if request.get("stream"):
            return StreamingResponse(
                _streaming(engine, messages, tools, max_tokens, temperature),
                media_type="text/event-stream")
        text, n_input, n_output = engine.generate(messages, tools,
                                                  max_tokens, temperature)
        content, calls = read_calls(text)
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [
                {"id": f"call_{i}", "type": "function",
                 "function": {"name": c["name"],
                              "arguments": json.dumps(c["arguments"],
                                                      ensure_ascii=False)}}
                for i, c in enumerate(calls)]
        return {"id": uuid.uuid4().hex, "object": "chat.completion",
                "model": engine.name, "created": int(arrival),
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if calls else "stop"}],
                "usage": {"prompt_tokens": n_input, "completion_tokens": n_output,
                          "total_tokens": n_input + n_output}}

    return app


def _streaming(engine, messages, tools, max_tokens, temperature):
    """“data: {...}” events with every chunk of text, like the OpenAI API. The
    last one carries the tokens used; after it, “data: [DONE]”."""
    identifier = uuid.uuid4().hex
    chunks = engine.stream(messages, tools, max_tokens, temperature)
    while True:
        try:
            chunk = next(chunks)
        except StopIteration as end:
            n_input, n_output = end.value
            break
        event = {"id": identifier, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"content": chunk}}]}
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    final = {"id": identifier, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": n_input, "completion_tokens": n_output}}
    yield f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n"


def start(engine, port=8000):
    """Starts the server in a separate thread (it works the same in Colab and in a
    program) and waits until it responds. Returns the uvicorn.Server object: to
    stop it, server.should_exit = True. FastAPI handles each request in a thread
    from a pool of 40: 40 requests at once can wait their turn before the engine."""
    config = uvicorn.Config(create_app(engine), host="127.0.0.1", port=port,
                            log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    return server
