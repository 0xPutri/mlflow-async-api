from pathlib import Path

BASE = Path(__file__).parent.parent
RUN_ID_PATH = BASE / "mlflow_training" / "run_id.txt"

MODEL_URI = RUN_ID_PATH.read_text().strip()

BATCH_SIZE = 16
BATCH_WAIT = 0.1