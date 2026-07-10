import requests
import os

api_key = os.environ.get("GROQ_API_KEY", "")
resp = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    json={
        "model": "llama-3.2-90b-vision-preview",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        ]
    }
)
print(resp.status_code)
print(resp.text)
