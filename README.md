# D501 – Deploying a Scalable ML Pipeline with FastAPI

Repository for the D501 chapter 13 project (Udacity): train a classification model on the Census
Income data, evaluate it on data slices, and serve it through a FastAPI REST API with CI.

## Required deliverables

### Model and training
- [ ] Training script that processes the data, trains the model, and saves the model and encoder.
- [ ] Model metrics (precision, recall, F1) computed on the test set.
- [ ] Performance on categorical data slices written to `slice_output.txt`.
- [ ] `model_card.md` completed (model details, intended use, data, metrics, ethics, caveats).

### Tests and CI
- [ ] At least three unit tests (pytest) for the ML functions.
- [ ] GitHub Actions running pytest and flake8 on every push.

### API
- [ ] FastAPI app with a `GET` on the root returning a welcome message.
- [ ] `POST` endpoint that runs model inference on the request body.
- [ ] Local API test script exercising both GET and POST.

### Screenshots
- [ ] `screenshots/continuous_integration.png` – passing CI run.
- [ ] `screenshots/unit_test.png` – passing unit tests.
- [ ] `screenshots/local_api.png` – GET and POST results from the local API.

## Starter kit and environment

- The official starter kit is included in this repository. Its original instructions are preserved
  in [UPSTREAM_README.md](UPSTREAM_README.md).
- Official source: https://github.com/udacity/Deploying-a-Scalable-ML-Pipeline-with-FastAPI
- The starter includes `data/census.csv`, the model/API scaffolding, and the GitHub Actions workflow.
- The starter recommends working in a command-line environment and using WSL on Windows. Choose
  either its `environment.yml` or `requirements.txt` setup instructions.
