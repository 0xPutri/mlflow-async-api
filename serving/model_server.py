import mlflow.pyfunc
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import asyncio
from concurrent.futures import ThreadPoolExecutor
from .config import MODEL_URI

executor = ThreadPoolExecutor(max_workers=10)

app = FastAPI(title="Async MLflow Model Server")

model = mlflow.pyfunc.load_model(MODEL_URI)

class Input(BaseModel):
    instances: list

@app.post("/invocations")
async def predict(payload: Input):
    loop = asyncio.get_event_loop()

    def _predict():
        arr = np.array(payload.instances)
        return model.predict(arr).tolist()
    
    return await loop.run_in_executor(executor, _predict)