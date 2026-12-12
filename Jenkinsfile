pipeline {
    agent any

    environment {
        KUBE_CONTEXT   = 'minikube'
        KUBE_NAMESPACE = 'mlops'
        IMAGE_NAME     = 'iris-model-server:latest'
        MLFLOW_URI     = 'sqlite:///mlflow.db'
    }

    stages {
        stage('1. Terraform Infrastructure') {
            steps {
                dir('infra') {
                    bat 'terraform init -input=false'
                    bat 'terraform plan -out=tfplan -input=false'
                    bat 'terraform apply -auto-approve tfplan'
                }
            }
        }

        stage('2. Minikube Cluster Check') {
            steps {
                bat 'minikube status || minikube start --driver=docker'
                bat 'kubectl config use-context minikube'
            }
        }

        stage('3. Kubeflow Pipeline Compile & ML Training') {
            steps {
                bat '.venv\\Scripts\\python.exe -m pipeline.iris_pipeline_def'
                bat '.venv\\Scripts\\python.exe -m src.run_pipeline --tracking-uri %MLFLOW_URI%'
            }
        }

        stage('4. Build Serving Image & Load into Minikube') {
            steps {
                bat "docker build -t %IMAGE_NAME% -f serving/Dockerfile ."
                bat "minikube image load %IMAGE_NAME%"
            }
        }

        stage('5. Deploy K8s Replicas & Nginx Load Balancer') {
            steps {
                bat 'kubectl apply -k manifests'
                bat 'kubectl -n %KUBE_NAMESPACE% rollout status deployment/iris-model-server --timeout=120s'
                bat 'kubectl -n %KUBE_NAMESPACE% rollout status deployment/nginx-lb --timeout=120s'
            }
        }

        stage('6. Verify Deployment') {
            steps {
                bat 'kubectl -n %KUBE_NAMESPACE% get pods,svc,deploy -o wide'
            }
        }
    }
}
