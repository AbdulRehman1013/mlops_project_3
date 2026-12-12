resource "kubernetes_namespace" "mlops" {
  metadata {
    name = var.namespace
    labels = {
      app        = "iris-mlops"
      managed-by = "terraform"
    }
  }
}

resource "kubernetes_config_map" "mlops_config" {
  metadata {
    name      = "mlops-platform-config"
    namespace = kubernetes_namespace.mlops.metadata[0].name
    labels = {
      managed-by = "terraform"
    }
  }

  data = {
    ENVIRONMENT     = "local-minikube"
    MODEL_NAME      = "iris-classifier"
    MODEL_REPLICAS  = tostring(var.model_replicas)
    MLFLOW_REGISTRY = "IrisClassifier"
  }
}

output "mlops_namespace" {
  description = "Provisioned Kubernetes namespace"
  value       = kubernetes_namespace.mlops.metadata[0].name
}
