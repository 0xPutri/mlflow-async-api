import asyncio
import uuid
from .async_client import call_model
from .config import BATCH_SIZE, BATCH_WAIT

class Batcher:
    def __init__(self):
        self.queue = []
        self.futures = {}
        self.lock = asyncio.Lock()
        asyncio.create_task(self.worker())

    async def enqueue(self, item):
        rid = str(uuid.uuid4())
        fut = asyncio.get_event_loop().create_future()

        async with self.lock:
            self.queue.append((rid, item))
            self.futures[rid] = fut

        return rid
    
    async def worker(self):
        while True:
            await asyncio.sleep(BATCH_WAIT)

            async with self.lock:
                if not self.queue:
                    continue

                batch = self.queue[:BATCH_SIZE]
                self.queue = self.queue[BATCH_SIZE:]

            ids = [i for i, _ in batch]
            inputs = [x for _, x in batch]

            try:
                outputs = await call_model(inputs)
                for rid, out in zip(ids, outputs):
                    self.futures[rid].set_result(out)
            except Exception as e:
                for rid in ids:
                    self.futures[rid].set_exception(e)