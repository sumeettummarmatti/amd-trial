import requests, json

api_key = "fw_Ps9NUGzRkg2MHRy1Q6RAbZ"
url = "https://api.fireworks.ai/inference/v1/chat/completions"
deployment = "accounts/sumeettummarmatti-uj/deployments/jhq9urao"
lora = "accounts/sumeettummarmatti-uj/models/ft-hh10pbhjkyluk"
prompt = "Write a sarcastic caption for a video of a cat walking through a garden."

# Call 1: base model only
r1 = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, json={
    "model": deployment,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 150, "temperature": 0
})
msg1 = r1.json()["choices"][0]["message"]
out1 = msg1.get("content") or msg1.get("reasoning_content") or ""
print("=== BASE MODEL ===")
print(out1[:400])

# Call 2: LoRA applied via lora_path
r2 = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, json={
    "model": deployment,
    "lora_path": lora,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 150, "temperature": 0
})
msg2 = r2.json()["choices"][0]["message"]
out2 = msg2.get("content") or msg2.get("reasoning_content") or ""
print("\n=== LORA MODEL ===")
print(out2[:400])

print("\n=== SAME OUTPUT? ===", out1.strip() == out2.strip())
