# This is a test script to deploy experiments into a `<gateway>/mlflow` url in an OpenShift cluster.

## Setup

1. Run `python -m venv venv` to create your virtual environment.
2. Activate your virtual environment by running `source ./venv/bin/activate` (mac command).
3. In your virtual environment, run `pip install -r requirements.txt`.
4. Create your `.env.local` file using the template in the `.env` file. The token can be obtained in the OpenShift Dashboard UI.
5. If you are using an insecure cluster, you must set `INSECURE_SSL=False` in `.env.local`
6. Run `python manual_logging.py` or `python mlflow_test.py`.
