variable "kubeconfig_path" {
  description = "Path to kubeconfig file"
  type        = string
  default     = "~/.kube/config"
}

variable "kube_context" {
  description = "Kubernetes context targeting Minikube"
  type        = string
  default     = "minikube"
}

variable "namespace" {
  description = "Target Kubernetes namespace for MLOps workloads"
  type        = string
  default     = "mlops"
}

variable "model_replicas" {
  description = "Number of model server replicas"
  type        = number
  default     = 3
}
