# Projet 4 — Détection de fraude bancaire (Kubeflow Pipelines v2 + MLflow)

Pipeline MLOps de bout en bout pour la détection de fraudes sur cartes bancaires (**ULB Credit Card Fraud Detection** : 284 807 transactions, 492 fraudes soit 0,172 %).

---

## 1. Architecture du pipeline

```mermaid
flowchart LR
    A["1. ingest_validate<br/>(2 CPU, 4 Go)<br/>PVC /data/creditcard.csv"] --> B["2. temporal_split<br/>(1 CPU, 2 Go)<br/>70% / 15% / 15% sans fuite"]
    B -->|"train + val"| C1["3a. train-class_weight<br/>(4 CPU, 8 Go)<br/>LightGBM + seuil val"]
    B -->|"train + val"| C2["3b. train-smote<br/>(4 CPU, 8 Go)<br/>SMOTE(train) + LightGBM"]
    C1 --> D["4. pick_and_register<br/>(1 CPU, 2 Go)<br/>Choix sur val_pr_auc + eval test"]
    C2 --> D
    B -->|"test"| D
    D -->|"above_floor == 'true' (>= 0.70)"| E1["5a. gate<br/>(1 CPU, 1 Go)<br/>champion / challenger"]
    D -->|"above_floor == 'false' (< 0.70)"| E2["5b. mark_rejected<br/>(1 CPU, 1 Go)<br/>alias rejected"]
```

### Garanties scientifiques

- **Métrique principale** : **PR-AUC** (`average_precision_score`), jamais l'accuracy.
- **Découpage strictement chronologique** : tri stable par `Time`, frontières reculées au début des groupes de même `Time` pour éviter toute fuite temporelle (`max(train) < min(val) < min(test)`).
- **Aucune fuite du jeu de test** : `train_strategy` ne reçoit que `train` et `val`. Le jeu `test` n'est transmis qu'à `pick_and_register`, évalué une seule fois sur la stratégie gagnante.
- **SMOTE uniquement sur `train`** : `val` et `test` ne sont jamais rééchantillonnés.
- **Seuil versionné dans le modèle** : `pick_threshold` maximise le rappel sur `val` sous contrainte `précision >= 0.90` ; le seuil est embarqué dans un `mlflow.pyfunc.PythonModel` (`ThresholdedModel`).
- **Porte de promotion (`gate`)** : le modèle enregistré (`p04-fraud-clf`) devient `champion` s'il dépasse le plancher `0.70` et bat le champion actuel d'au moins `0.005` en `test_pr_auc`, sinon `challenger` (ou `rejected` sous `0.70`).

---

## 2. Prérequis et choix d'infrastructure

- **Pas de compte AWS / pas de S3 externe** :
  - Les artefacts MLflow passent par le serveur MLflow (Helm `mlflow-mlflow`, `--serve-artifacts`).
  - Les données intermédiaires (Parquet) transitent par le stockage interne de Kubeflow Pipelines.
  - Le fichier `creditcard.csv` est déposé une seule fois sur un **PVC Kubernetes** (`fraud-data`), monté uniquement dans `ingest_validate`.
- **Pas d'image GPU (`ml-torch`)** : ce projet utilise uniquement **LightGBM sur CPU** via l'image `ml-base`. Le dossier `images/ml-torch/` reste volontairement vide.
- **Port Kubeflow sur Windows (`8081` au lieu de `8080`)** : si le port `8080` est occupé (ex. par un service Windows comme `AgentService`), exposez l'interface Kubeflow sur le port `8081`.

---

## 3. Exécution pas à pas (Windows PowerShell + Docker Desktop)

### 3.1 Tests unitaires en local

```powershell
# Activer l'environnement virtuel
& "..\pipeline\mlops-env\Scripts\Activate.ps1"

# Lancer tous les tests (sans cluster)
python -m pytest -q
```

Validation du fichier réel `creditcard.csv` (à placer à la racine du dépôt, non versionné grâce à `.gitignore`) :

```powershell
python -m projects.p04_fraud.data creditcard.csv
```

### 3.2 Construire l'image Docker `ml-base`

Depuis la racine du dépôt :

```powershell
$sha = git rev-parse --short HEAD
docker build -f images/ml-base/Dockerfile `
  -t mlops/ml-base:1.0 `
  --build-arg GIT_SHA=$sha `
  --build-arg IMAGE_TAG=1.0 .
```

*(Avec un cluster distant, remplacez `mlops` par l'URL de votre registre privé et exécutez `docker push`.)*

Vérification rapide des imports dans le conteneur :

```powershell
docker run --rm mlops/ml-base:1.0 python -c "import mlops_common.tracking, mlops_common.registry, projects.p04_fraud.components; print('OK')"
```

### 3.3 Démarrer Kubernetes, Kubeflow Pipelines et MLflow

1. Activer Kubernetes dans **Docker Desktop → Settings → Kubernetes → Enable Kubernetes**.
2. Si Kubeflow Pipelines et MLflow ne sont pas encore installés sur ce cluster :
   ```powershell
   $v = "2.17.0"
   kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$v"
   kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
   kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$v"

   helm install mlflow oci://ghcr.io/mlflow/charts/mlflow --namespace mlflow --create-namespace `
     --set image.tag=v3.14.0-full `
     --set storage.enabled=true `
     --set "mlflow.backendStoreUri=sqlite:////mlflow/mlflow.db" `
     --set "mlflow.artifactsDestination=/mlflow/artifacts" `
     --set "server.flag_options={serve_artifacts}" `
     --set "server.value_options.allowed_hosts=localhost:*,127.0.0.1:*,mlflow-mlflow.mlflow.svc.cluster.local:*,mlflow-mlflow.mlflow:*,10.*"
   ```
3. Vérifier que les pods Kubeflow (`kubeflow`) et MLflow (`mlflow`) tournent :
   ```powershell
   kubectl get nodes
   kubectl get pods -n kubeflow
   kubectl get pods -n mlflow
   ```
4. Ouvrir deux terminaux pour les `port-forward` (port **8081** pour Kubeflow si `8080` est pris) :
   ```powershell
   # Terminal 1 : Kubeflow Pipelines UI/API
   kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8081:80

   # Terminal 2 : MLflow UI/API
   kubectl port-forward -n mlflow svc/mlflow-mlflow 5000:5000
   ```

### 3.4 Déposer `creditcard.csv` sur le PVC `fraud-data` (une seule fois)

```powershell
kubectl apply -f manifests/pvc-fraud-data.yaml
kubectl apply -f manifests/pod-data-loader.yaml
kubectl wait --for=condition=Ready pod/fraud-data-loader -n kubeflow --timeout=120s
kubectl cp creditcard.csv kubeflow/fraud-data-loader:/data/creditcard.csv
kubectl exec -n kubeflow fraud-data-loader -- ls -lh /data/creditcard.csv
kubectl delete -f manifests/pod-data-loader.yaml
```

*(Si votre Kubeflow utilise un namespace de profil comme `equipe-ml` au lieu de `kubeflow`, adaptez `namespace` dans `manifests/pvc-fraud-data.yaml` et `manifests/pod-data-loader.yaml`.)*

### 3.5 Compiler et lancer le pipeline

```powershell
$env:MLOPS_REGISTRY = "mlops"
$env:MLOPS_IMAGE_VERSION = "1.0"
$env:MLOPS_DATA_PVC = "fraud-data"
$env:MLFLOW_TRACKING_URI = "http://mlflow-mlflow.mlflow.svc.cluster.local:5000"
$env:KFP_HOST = "http://localhost:8081"
# Sur un poste local contraint (Docker Desktop ~5-6 Go alloués), ajouter :
# $env:MLOPS_RESOURCE_PROFILE = "local"

# Option 1 (recommandée) : compiler ET soumettre directement le run via run.py
# (inutile de charger manuellement le YAML dans l'interface)
python -m projects.p04_fraud.run --run-name p04-run-01

# Option 2 : compiler uniquement puis importer pipeline.yaml dans http://localhost:8081
python -m projects.p04_fraud.run --compile-only --output pipeline.yaml
```

---

## 4. Résultats attendus dans MLflow (`http://localhost:5000`)

- Expérience : `equipe-ml/p04-fraud`
- Deux runs par exécution (`class_weight` et `smote`) portant :
  - Tags standard : `project`, `kfp_run_id`, `dataset_name`, `dataset_version` (SHA-256 du CSV), `git_sha`, `image`, `strategy`, `selected` (`true`/`false`).
  - Artefacts : `splits_summary.json`, `val_pr_curve.png`, et sur le run sélectionné uniquement : `test_pr_curve.png` et `model/` (pyfunc `ThresholdedModel` avec signature et `input_example`).
- Registre de modèles : `p04-fraud-clf` avec alias `champion`, `challenger` ou `rejected` et tag `validated_by=kfp-pipeline`.

---

## 5. Choix techniques et limites connues

1. **Conservation de la colonne `Time`** : conservée selon la spécification (`FEATURES`), bien qu'en découpage chronologique ses valeurs en validation/test dépassent la plage vue à l'entraînement (LightGBM les place alors dans la dernière feuille).
2. **Faible nombre de fraudes en validation/test (56 et 52)** : la `test_pr_auc` est sensible à la variance statistique ; un écart `min_delta = 0.005` peut rester proche du bruit de mesure.
3. **Précision >= 0,90 et rappel** : avec peu de positifs, un seuil élevé peut satisfaire `précision >= 0,90` avec un rappel faible ; toujours inspecter `val_recall` / `test_recall` et les courbes PR dans MLflow.
4. **Reproductibilité de la version MLflow** : le client dans `ml-base` est figé à `3.14.0` dans `images/ml-base/requirements.txt` pour correspondre au serveur cible ; en cas de réinstallation du chart Helm MLflow, vérifier `/version` et aligner si nécessaire.
