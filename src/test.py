from openai import OpenAI

client = OpenAI(
    base_url='http://localhost:11434/v1', # This points to Ollama's local server
    api_key='ollama', # Required by the library, but ignored by Ollama
)

response = client.chat.completions.create(
  model="spooknik/hermes-2-pro-mistral-7b:latest",
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello! Who are you?"},
  ]
)

print(response.choices[0].message.content)