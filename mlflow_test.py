from dotenv import load_dotenv
import os
import tempfile

load_dotenv('.env.local')

os.environ['MLFLOW_TRACKING_URI'] = os.getenv('MLFLOW_TRACKING_URI')
os.environ['MLFLOW_TRACKING_TOKEN'] = os.getenv('MLFLOW_TRACKING_TOKEN')

if os.getenv('INSECURE_SSL', 'False') == 'True':
    # Disable SSL certificate verification for self-signed certificates
    os.environ['MLFLOW_TRACKING_INSECURE_TLS'] = 'true'
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''

artifact_path = tempfile.mkdtemp()
os.environ['MLFLOW_ARTIFACTS_DESTINATION'] = artifact_path
os.environ['MLFLOW_HOME'] = artifact_path

import mlflow
import mlflow.tracing

mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])

# Configure artifact repository to use local temp directory
import mlflow.tracking
if hasattr(mlflow.tracking, '_get_store'):
    # Ensure artifacts are stored locally
    os.environ['MLFLOW_ARTIFACT_URI'] = f'file://{artifact_path}'
mlflow.set_experiment("test experiment")

print(f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")

try:
    experiments = mlflow.search_experiments()
    print(f"Successfully connected! Found {len(experiments)} experiments.")
except Exception as e:
    print(f"Connection failed: {e}")
    print("This might be an authentication or routing issue.")

import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

@mlflow.trace
def load_and_split_data():
    """Load iris dataset and split into train/test sets."""
    X, y = datasets.load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = load_and_split_data()

params = {
    "solver": "lbfgs",
    "max_iter": 1000,
    "multi_class": "auto",
    "random_state": 8888,
}

@mlflow.trace
def train_and_evaluate_model(X_train, X_test, y_train, y_test, params):
    """Train logistic regression model and evaluate performance."""
    lr = LogisticRegression(**params)
    lr.fit(X_train, y_train)
    
    y_pred = lr.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return lr, y_pred, accuracy

mlflow.sklearn.autolog()

lr, y_pred, accuracy = train_and_evaluate_model(X_train, X_test, y_train, y_test, params)
print(f"Model accuracy: {accuracy}")

