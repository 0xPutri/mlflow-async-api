import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import os

MLFLOW_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "async_serving_example"

os.environ.setdefault("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

X = np.random.rand(300, 5)
y = np.random.randint(0, 2, size=(300,))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

with mlflow.start_run() as run:
    mlflow.sklearn.log_model(model, "model")
    mlflow.log_metric("accuracy", float(acc))
    run_id = run.info.run_id

print("Trained and logged model with run_id:", run_id)

run_ref = f"runs:/{run_id}/model"
run_file = os.path.join(os.path.dirname(__file__), "run_id.txt")

with open(run_file, "w") as f:
    f.write(run_ref)

print("Wrote run_id.txt ->", run_ref)