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
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import matplotlib.pyplot as plt

mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])
mlflow.set_experiment("manual logging experiment")

print(f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")

@mlflow.trace
def load_and_prepare_data():
    """Load and prepare the Iris dataset for training."""
    X, y = datasets.load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test, X, y

# Load and prepare data
X_train, X_test, y_train, y_test, X, y = load_and_prepare_data()

# Model parameters
params = {
    "solver": "lbfgs",
    "max_iter": 1000,
    "multi_class": "auto",
    "random_state": 8888,
}

# Start MLflow run with manual logging
with mlflow.start_run() as run:
    print(f"Run ID: {run.info.run_id}")
    
    # Log hyperparameters
    mlflow.log_params(params)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state_split", 42)
    
    @mlflow.trace
    def train_model(X_train, y_train, params):
        """Train logistic regression model."""
        lr = LogisticRegression(**params)
        lr.fit(X_train, y_train)
        return lr
    
    @mlflow.trace
    def make_predictions(model, X_test):
        """Make predictions using trained model."""
        return model.predict(X_test)
    
    # Train model
    lr = train_model(X_train, y_train, params)
    
    # Make predictions
    y_pred = make_predictions(lr, X_test)
    
    @mlflow.trace
    def calculate_metrics(y_test, y_pred):
        """Calculate evaluation metrics."""
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        return accuracy, precision, recall, f1
    
    # Calculate metrics
    accuracy, precision, recall, f1 = calculate_metrics(y_test, y_pred)
    
    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    
    print(f"Model accuracy: {accuracy:.4f}")
    print(f"Model precision: {precision:.4f}")
    print(f"Model recall: {recall:.4f}")
    print(f"Model f1_score: {f1:.4f}")
    
    # Note: Artifact logging disabled due to filesystem restrictions
    # In a normal environment, you would log model and plots like this:
    # model_path = "iris_model.pkl" 
    # joblib.dump(lr, model_path)
    # mlflow.log_artifact(model_path)
    
    # Log additional metadata
    mlflow.set_tag("algorithm", "Logistic Regression")
    mlflow.set_tag("dataset", "Iris")
    mlflow.set_tag("logging_type", "manual")
    
    # Log training data info
    mlflow.log_metric("training_samples", len(X_train))
    mlflow.log_metric("test_samples", len(X_test))
    mlflow.log_metric("features", X.shape[1])
    mlflow.log_metric("classes", len(set(y)))

print("Manual logging completed!")