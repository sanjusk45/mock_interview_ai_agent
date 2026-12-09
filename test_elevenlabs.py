import requests
import os
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("ELEVENLABS_API_KEY")
print("Key:", key[:15] if key else "NOT FOUND")

res = requests.post(
    "https://api.elevenlabs.io/v1/text-to-speech/EXAVITQu4vr4xnSDxMaL",
    headers={"xi-api-key": key, "Content-Type": "application/json"},
    json={"text": "Hello", "model_id": "eleven_flash_v2_5"},
    timeout=10
)
print("Status:", res.status_code)
print("Response:", res.text[:200])