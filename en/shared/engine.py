"""The inference engine: the language model loaded on the GPU and a way to
ask it for answers, whole or token by token.

It is the part an inference server such as vLLM plays in production. Here it is
plain transformers, to see what happens inside. It handles one request at a time
(a lock guarantees it): in chapter 3 it is replaced by one that groups requests.
"""
import re
import threading

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TextIteratorStreamer)

MODEL_GPU = "Qwen/Qwen3-4B-Instruct-2507"      # Colab's T4 GPU, in float16
MODEL_4BIT = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"     # the same, quantized
MODEL_CPU = "Qwen/Qwen3-1.7B"                   # without a GPU: smaller and slow


def load(name=None, bits=16):
    """Tokenizer and network. The “bnb-4bit” repositories come already quantized; with
    bits=8 or bits=4, bitsandbytes quantizes the model as it loads (chapter 4)."""
    gpu = torch.cuda.is_available()
    name = name or (MODEL_GPU if gpu else MODEL_CPU)
    tok = AutoTokenizer.from_pretrained(name)
    if bits in (4, 8):
        net = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, device_map="cuda",
            quantization_config=quantization(bits))
    elif "bnb-4bit" in name:
        net = AutoModelForCausalLM.from_pretrained(name, device_map="cuda")
    else:
        net = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16 if gpu else torch.float32,
            device_map="cuda" if gpu else "cpu")
    return name, tok, net.eval()


def quantization(bits):
    """bitsandbytes configuration: 8-bit integers or 4-bit NF4, with the
    calculations in float16."""
    if bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.float16)


def read_calls(text):
    """Separates the text from the tool calls that Qwen writes between
    <tool_call> and </tool_call>. Returns (text, calls)."""
    import json
    calls = []
    for block in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S):
        try:
            data = json.loads(block.strip(), strict=False)
            if isinstance(data, dict) and "name" in data:
                calls.append({"name": data["name"],
                              "arguments": data.get("arguments") or {}})
        except ValueError:
            pass
    return text.split("<tool_call>")[0].strip(), calls


class Engine:
    """The model and its workload. generate() returns the whole answer;
    stream() hands it over in chunks as it is generated."""

    def __init__(self, name=None, bits=16):
        self.name, self.tok, self.net = load(name, bits)
        self.lock = threading.Lock()   # one request at a time
        print(f"Engine: {self.name} on {self.net.device}")

    def _input(self, messages, tools):
        text = self.tok.apply_chat_template(messages, tools=tools or None,
                                            tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        return self.tok(text, return_tensors="pt").to(self.net.device)

    def _options(self, max_tokens, temperature):
        options = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id,
                       do_sample=False, temperature=None, top_p=None, top_k=None)
        if temperature > 0:
            options.update(do_sample=True, temperature=temperature, top_p=0.8,
                           top_k=20)
        return options

    def generate(self, messages, tools=None, max_tokens=300, temperature=0.0):
        """The whole answer: (text, input tokens, output tokens)."""
        with self.lock:
            inputs = self._input(messages, tools)
            with torch.no_grad():
                output = self.net.generate(**inputs,
                                           **self._options(max_tokens, temperature))
        new = output[0, inputs["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        return text, inputs["input_ids"].shape[1], len(new)

    def stream(self, messages, tools=None, max_tokens=300, temperature=0.0):
        """Generator of chunks of text as they leave the model. Generation runs in
        another thread; this one only reads what the streamer passes on. At the end
        it returns (input tokens, output tokens)."""
        with self.lock:
            inputs = self._input(messages, tools)
            reader = TextIteratorStreamer(self.tok, skip_prompt=True,
                                          skip_special_tokens=True)
            thread = threading.Thread(target=self._generate_in_thread, args=(
                inputs, reader, self._options(max_tokens, temperature)))
            thread.start()
            text = ""
            for chunk in reader:
                if chunk:
                    text += chunk
                    yield chunk
            thread.join()
        return inputs["input_ids"].shape[1], len(self.tok(text)["input_ids"])

    def _generate_in_thread(self, inputs, reader, options):
        with torch.no_grad():
            self.net.generate(**inputs, streamer=reader, **options)
