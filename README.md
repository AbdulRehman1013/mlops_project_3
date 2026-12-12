# Project 03: End-to-End MLOps Pipeline (Terraform, Minikube, Kubeflow, MLflow, K8s & Nginx)

An end-to-end MLOps workflow deploying a real scikit-learn Iris classifier on local Kubernetes (Minikube) with Infrastructure as Code (Terraform), Kubeflow Pipelines SDK compilation, MLflow experiment tracking and Model Registry (`Production` stage/alias), multi-replica FastAPI model serving, Nginx load balancing, and Jenkins CI/CD automation.

## Architecture & Workflow

```mermaid
flowchart LR
    A["Terraform IaC (infra/)"] --> B["Minikube K8s Cluster (Docker Driver)"]
    B --> C["Jenkins CI/CD (Jenkinsfile)"]
    C --> D["Kubeflow SDK + Iris Pipeline (src/, pipeline/)"]
    D --> E["MLflow Tracking & Model Registry (IrisClassifier: Production)"]
    E --> F["K8s Deployment (3 Replicas) + Nginx Load Balancer (manifests/)"]
```

## Project Structure

- `infra/` — Terraform configuration (`providers.tf`, `variables.tf`, `main.tf`) provisioning the `mlops` namespace and `mlops-platform-config` ConfigMap on Minikube.
- `manifests/` — Kustomize manifests (`kustomization.yaml`, `model-deployment.yaml`, `model-service.yaml`, `nginx-configmap.yaml`, `nginx-deployment.yaml`, `nginx-service.yaml`) deploying 3 model-server replicas and an Nginx load balancer.
- `src/` — Modular ML components (`data_loader.py`, `train.py`, `evaluate.py`, `run_pipeline.py`) using `sklearn.datasets.load_iris()`.
- `pipeline/` — Kubeflow Pipelines v2 SDK definition (`iris_pipeline_def.py`) and compiled pipeline spec (`iris_pipeline.yaml`).
- `serving/` — FastAPI model server (`app.py`, `Dockerfile`) returning predictions and serving pod hostname (`pod_name`).
- `Jenkinsfile` — CI/CD pipeline automating Terraform -> Minikube -> KFP/MLflow -> Docker -> K8s + Nginx.

## Quick Start

### 1. Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Start Minikube & Apply Terraform IaC
```powershell
minikube start --driver=docker
cd infra
terraform init
terraform plan -out=tfplan
terraform apply tfplan
terraform state list
cd ..
```

### 3. Compile Kubeflow Pipeline & Run MLflow Training
```powershell
.\.venv\Scripts\python.exe -m pipeline.iris_pipeline_def
.\.venv\Scripts\python.exe -m src.run_pipeline --tracking-uri sqlite:///mlflow.db
```

### 4. Build Serving Image & Deploy with Kustomize
```powershell
docker build -t iris-model-server:latest -f serving/Dockerfile .
minikube image load iris-model-server:latest
minikube image load nginx:1.27-alpine
kubectl apply -k manifests
kubectl -n mlops get pods,svc,deploy -o wide
```

### 5. Test Load Balancing Across Replicas via Nginx
```powershell
kubectl -n mlops port-forward svc/nginx-lb-service 8080:80
```
In another terminal:
```powershell
1..6 | ForEach-Object {
  Invoke-RestMethod -Method Post -Uri "http://localhost:8080/predict" -ContentType "application/json" -Body '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
}
```

## GitHub Push & Screen Recording Checklist

1. **Initialize & Push to GitHub**:
   - Ensure `.gitignore` excludes `.venv/`, `infra/.terraform/`, `infra/terraform.tfstate*`, `mlflow.db`, and `mlruns/`.
   - Run `git init`, `git add .`, `git commit -m "Complete Project 03 MLOps end-to-end pipeline"`, and push to your GitHub remote.
2. **Screen Recording**:
   - Show `docker info` & `minikube status`
   - Show `terraform state list`
   - Show `kubectl -n mlops get pods,svc,deploy -o wide` (3 running model replicas + Nginx)
   - Show `artifacts/metrics.json` and MLflow UI (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) with `IrisClassifier` in `Production`
   - Send multiple `/predict` requests through Nginx demonstrating responses across different `pod_name` replicas.
