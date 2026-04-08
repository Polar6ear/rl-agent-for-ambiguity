from openai import OpenAI
import os

client = OpenAI(
    api_key=os.getenv("HF_TOKEN")
)

res = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[{"role": "user", "content": "hello"}]
)

print(res.choices[0].message.content)