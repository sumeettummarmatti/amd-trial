import requests, json

api_key = "fw_Ps9NUGzRkg2MHRy1Q6RAbZ"
url = "https://api.fireworks.ai/inference/v1/chat/completions"

# Test with lora_path - print full response
resp = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, json={
    "model": "accounts/sumeettummarmatti-uj/deployments/jhq9urao",
    "lora_path": "accounts/sumeettummarmatti-uj/models/ft-hh10pbhjkyluk",
    "messages": [{"role": "user", "content": "Write a caption for a video of a dog running in a park."}],
    "max_tokens": 100
})
print(resp.status_code)
print(json.dumps(resp.json(), indent=2))
