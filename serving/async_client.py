import asyncio
import requests
import json

MODEL_URL = "http://127.0.0.1:5001/invocations"

async def call_model(instances):
    payload = json.dumps({"instances": instances})
    headers = {"Content-Type": "application/json"}

    def _post():
        return requests.post(MODEL_URL, headers=headers, data=payload).json()
    
    return await asyncio.to_thread(_post)