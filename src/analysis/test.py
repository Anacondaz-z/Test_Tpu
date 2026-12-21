"""Measures ttft"""

import time
from openai import OpenAI

client = OpenAI(
    base_url='http://localhost:11434/v1', # This points to Ollama's local server
    api_key='ollama', # Required by the library, but ignored by Ollama
)

start = time.perf_counter()
ttft = None

stream = client.chat.completions.create(
    model="spooknik/hermes-2-pro-mistral-7b:latest",
    messages=[{"role": "user", "content": "Напиши короткий привет."}],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta
    if delta and delta.content:
        ttft = time.perf_counter() - start
        break

print(f"TTFT: {ttft:.3f} сек")

#TTFT: 0.051 sec