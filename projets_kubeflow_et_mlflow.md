# KUBEFLOW + MLFLOW
## Projets d'orchestration de pipelines ML

---

## 1. Présentation du cahier des charges

Ce document décrit dix projets d'orchestration de pipelines de machine learning à réaliser avec **Kubeflow Pipelines (KFP v2)** pour l'orchestration et **MLflow** pour le suivi, le registre et la traçabilité. Chaque projet repose sur un jeu de données public différent et met l'accent sur une ou deux fonctionnalités précises des deux outils, de sorte que l'ensemble couvre progressivement tout le cycle de vie : ingestion, validation, entraînement (simple, distribué, GPU, optimisé), évaluation, promotion, déploiement et monitoring.

Pour chaque projet, le document fournit : la fiche d'identité, les objectifs, l'architecture du pipeline étape par étape, la configuration Kubernetes/Kubeflow nécessaire, le code de référence (composants KFP, manifests, journalisation MLflow), les critères d'acceptation, le plan de réalisation et des extensions.

### 1.1 Vue d'ensemble des dix projets

| $N^{\circ}$ | Projet | Jeu de données | Tâche | Focus Kubeflow | Focus MLflow |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Churn télécom | Telco Churn, $7\,043 \times 21$ | Classification binaire | Pipeline multi-étapes, validation | Comparaison de runs, alias champion |
| **2** | Images CIFAR-10 | CIFAR-10, 60 000 images | Classification d'images | GPU, quotas, tolérances | System metrics, figures |
| **3** | Sentiment de critiques | IMDb, 50 000 critiques | NLP, fine-tuning | Cache de tokenisation | Flavor transformers, KServe |
| **4** | Fraude bancaire | Credit Card Fraud, $284\,807 \times 31$ | Classes déséquilibrées | Porte de validation | pyfunc avec seuil, gate |
| **5** | Durée de course de taxi | NYC TLC, $\approx 9\text{ M}$ de courses | Régression, gros volume | ParallelFor, Collected | log_input, signature |
| **6** | Prévision de la demande | UCI Electricity, 370 clients | Séries temporelles | Recurring run | Comparaison au champion |
| **7** | Recommandation de films | MovieLens 1M, $1\text{ M}$ de notes | Filtrage collaboratif | KServe transformer | pyfunc personnalisé |

---

## 2. Socle technique commun

### 2.1 Prérequis

* Cluster Kubernetes avec Kubeflow 1.9 ou supérieur (KFP v2, Katib, Training Operator, KServe, Notebooks) et un profil utilisateur `equipe-ml`.
* Serveur MLflow 2.x accessible en interne à `http://mlflow.mlflow.svc.cluster.local:5000` (backend PostgreSQL, artefacts sur MinIO/S3, option `--serve-artifacts` activée).
* Registre d'images privé joignable par le cluster (exemple : `registry.example.com/mlops`).
* Stockage objet : un bucket `datasets` (jeux de données) et le bucket `mlflow-artifacts`.
* Pour les projets GPU : NVIDIA GPU Operator, au moins un nœud GPU étiqueté `workload=gpu` et teinté `nvidia.com/gpu=present:NoSchedule`.
* Accès sortant (egress) depuis les pods vers les sources de données, ou bien jeux de données pré-chargés dans le bucket `datasets` (recommandé en environnement fermé).
* Poste de travail : Python 3.11, `kfp 2.x`, `kfp-kubernetes`, `mlflow 2.x`, `kubectl`, `docker`.

### 2.2 Conventions de nommage

| Élément | Convention | Exemple |
| :--- | :--- | :--- |
| **Expérience MLflow** | `equipe-ml/<code-projet>` | `equipe-ml/p01-churn` |
| **Modèle enregistré** | `<code-projet>-<nom>` | `p01-churn-clf` |
| **Alias du registre** | `champion`, `challenger`, `rejected` | `models:/p01-churn-clf@champion` |
| **Run MLflow** | `<algo ou étape>-<run KFP court>` | `xgboost-3fa91c2d` |
| **Pipeline KFP** | `<code-projet>` | `p01-churn` |
| **Image** | `registry.example.com/mlops/ml-base:<version>` | `ml-base:1.0` |
| **Tags MLflow obligatoires** | `project`, `kfp_run_id`, `dataset_name`, `dataset_version`, `git_sha`, `image` | Voir 2.5 |

### 2.3 Structure du dépôt Git

```text
mlops-projects/
├── images/
│   ├── ml-base/                  # Dockerfile + requirements.txt (CPU)
│   └── ml-torch/                 # Dockerfile + requirements.txt (GPU, PyTorch)
├── mlops_common/
│   ├── tracking.py               # Initialisation MLflow et tags standard
│   ├── registry.py               # Promotion par alias
│   └── kfp_utils.py              # Décorateurs de composants, soumission de CR
├── projects/
│   ├── p01_churn/                # pipeline.py, components.py, README.md
│   ├── p02_housing/              # + manifests/katib.yaml
│   └── p03_mnist/                # + manifests/pytorchjob.yaml
├── manifests/                    # PVC, PodDefault, Secrets modèles, InferenceService
├── tests/                        # Tests unitaires des fonctions de features et métriques
└── .github/workflows/            # CI: tests, build d'images, compilation des pipelines
```

### 2.4 Images de base

Pour éviter l'installation de paquets à chaque exécution (lente, non reproductible, dépendante d'Internet), deux images sont construites une fois et versionnées. Les composants KFP les utilisent avec `install_kfp_package=False` : le paquet `kfp` doit donc être présent dans l'image.

#### Dockerfile de l'image CPU
```dockerfile
# images/ml-base/Dockerfile
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/mlops
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY mlops_common /opt/mlops/mlops_common
COPY projects /opt/mlops/projects
# jeux de données légers pré-chargés pour éviter les téléchargements concurrents
RUN python -c "from sklearn.datasets import fetch_california_housing as f, fetch_openml as o; \
    f(data_home='/opt/sk_data'); o('adult', version=2, data_home='/opt/sk_data', as_frame=True)"
ARG GIT_SHA=unknown
ARG IMAGE_TAG=dev
ENV GIT_SHA=$GIT_SHA IMAGE_TAG=$IMAGE_TAG
```

#### Dépendances de l'image CPU
```text
# images/ml-base/requirements.txt (versions à figer à la date de construction)
kfp==2.*
kfp-kubernetes==1.*
kubernetes
pyyaml
mlflow>=2.22.*
boto3
s3fs
pandas
pyarrow
numpy
scikit-learn
xgboost
lightgbm
imbalanced-learn
fairlearn
evidently==0.4.40
implicit
matplotlib
pandera
```

L'image `ml-torch` part d'une image PyTorch CUDA officielle (`pytorch/pytorch:<version>-cuda<version>-cudnn<version>-runtime`), ajoute `kfp`, `kubernetes`, `mlflow`, `torchvision`, `transformers`, `datasets`, `accelerate`, `scikit-learn`, `matplotlib`, `pynvml` et `psutil` (ces deux derniers pour les métriques système MLflow), puis copie `mlops_common` et `projects` comme ci-dessus.

### 2.5 Modules communs

#### Initialisation MLflow et tags standard (`mlops_common/tracking.py`)
```python
# mlops_common/tracking.py
import os, hashlib, mlflow

def init(experiment, project, kfp_run_id="", dataset_name="",
         dataset_version="", extra_tags=None):
    """Configure MLflow et renvoie les tags standard à passer à start_run()."""
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(experiment)
    tags = {
        "project": project,
        "kfp_run_id": kfp_run_id,
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "git_sha": os.environ.get("GIT_SHA", "unknown"),
        "image": os.environ.get("IMAGE_TAG", "unknown"),
    }
    tags.update(extra_tags or {})
    return {k: v for k, v in tags.items() if v}

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
```

#### Promotion par alias (`mlops_common/registry.py`)
```python
# mlops_common/registry.py
from mlflow import MlflowClient

def promote_if_better(model_name, run_id, metric, higher_is_better=True,
                      min_delta=0.0, floor=None):
    """Attribue l'alias champion/challenger/rejected à la version issue de run_id."""
    c = MlflowClient()
    mv = next(v for v in c.search_model_versions(f"name='{model_name}'") if v.run_id == run_id)
    new = c.get_run(run_id).data.metrics[metric]
    
    if floor is not None and ((new < floor) if higher_is_better else (new > floor)):
        try:
            c.set_registered_model_alias(model_name, "rejected", mv.version)
            return "rejected"
        except Exception:
            pass
            
    try:
        champ = c.get_model_version_by_alias(model_name, "champion")
        old = c.get_run(champ.run_id).data.metrics[metric]
        better = (new - old >= min_delta) if higher_is_better else (old - new >= min_delta)
    except Exception:
        better = True  # aucun champion pour l'instant
        
    alias = "champion" if better else "challenger"
    c.set_registered_model_alias(model_name, alias, mv.version)
    c.set_model_version_tag(model_name, mv.version, "validated_by", "kfp-pipeline")
    return alias
```

#### Décorateurs et utilitaires KFP (`mlops_common/kfp_utils.py`)
```python
# mlops_common/kfp_utils.py
from functools import partial
from kfp import dsl

REGISTRY = "registry.example.com/mlops"
MLFLOW_URI = "http://mlflow.mlflow.svc.cluster.local:5000"

cpu_component = partial(dsl.component, base_image=f"{REGISTRY}/ml-base:1.0", install_kfp_package=False)
gpu_component = partial(dsl.component, base_image=f"{REGISTRY}/ml-torch:1.0", install_kfp_package=False)

def with_mlflow(task):
    """Injecte l'adresse MLflow dans une tâche et désactive son cache."""
    task.set_env_variable("MLFLOW_TRACKING_URI", MLFLOW_URI)
    task.set_caching_options(False)
    return task
```

#### Composant générique : soumettre une ressource et attendre
Les projets 2 et 3 lancent des ressources Kubernetes personnalisées (Experiment Katib, PyTorchJob) depuis un pipeline. Le composant suivant les crée, attend leur fin et renvoie leur statut en JSON.

```python
# mlops_common/kfp_utils.py (suite)
@cpu_component
def submit_and_wait(manifest_yaml: str, group: str, version: str, plural: str,
                    namespace: str, substitutions: dict,
                    success: str = "Succeeded", failure: str = "Failed",
                    timeout_s: int = 7200, poll_s: int = 20) -> str:
    import json, time, yaml
    from kubernetes import client, config

    for key, val in substitutions.items():
        manifest_yaml = manifest_yaml.replace(key, str(val))
        
    config.load_incluster_config()
    api = client.CustomObjectsApi()
    created = api.create_namespaced_custom_object(
        group, version, namespace, plural, yaml.safe_load(manifest_yaml))
    name = created["metadata"]["name"]
    t0 = time.time()
    
    while time.time() - t0 < timeout_s:
        obj = api.get_namespaced_custom_object(group, version, namespace, plural, name)
        conds = {c["type"] for c in obj.get("status", {}).get("conditions", []) if c.get("status") == "True"}
        if success in conds:
            return json.dumps(obj.get("status", {}))
        if failure in conds:
            raise RuntimeError(f"{plural}/{name} en échec ({sorted(conds)})")
        time.sleep(poll_s)
        
    raise TimeoutError(f"{plural}/{name}: délai de {timeout_s}s dépassé")
```

Droits nécessaires : les pods de pipeline s'exécutent sous le compte de service `default-editor` du profil. Vérifiez qu'il peut créer les ressources voulues :
```bash
kubectl auth can-i create experiments.kubeflow.org \
  --as system:serviceaccount:equipe-ml:default-editor -n equipe-ml
kubectl auth can-i create pytorchjobs.kubeflow.org \
  --as system:serviceaccount:equipe-ml:default-editor -n equipe-ml
```

### 2.6 Gestion des jeux de données

Tous les jeux de données sont déposés une seule fois dans le bucket `datasets`, sous un chemin versionné, puis lus par les pipelines. Cela rend les exécutions reproductibles, évite de dépendre de sites externes à l'exécution et permet de tracer l'empreinte des données dans MLflow.

```bash
# Dépôt d'un jeu de données (exemple avec le client MinIO mc)
mc alias set lab http://minio.mlflow.svc.cluster.local:9000 "$MINIO_USER" "$MINIO_PASSWORD"
mc mb --ignore-existing lab/datasets
mc cp WA_Fn-UseC_-Telco-Customer-Churn.csv lab/datasets/telco-churn/2026-10/data.csv
sha256sum WA_Fn-UseC_-Telco-Customer-Churn.csv # à noter dans le README du projet
```

Secret d'accès au bucket pour les pipelines (à créer dans le namespace du profil) :
```yaml
apiVersion: v1
kind: Secret
metadata:
  name: datasets-s3
  namespace: equipe-ml
type: Opaque
stringData:
  AWS_ACCESS_KEY_ID: "<identifiant>"
  AWS_SECRET_ACCESS_KEY: "<secret>"
```

Infiltration des variables dans une tâche KFP :
```python
# Dans le pipeline
from kfp import kubernetes
kubernetes.use_secret_as_env(
    task, secret_name="datasets-s3",
    secret_key_to_env={"AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
                       "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY"})
task.set_env_variable("S3_ENDPOINT", "http://minio.mlflow.svc.cluster.local:9000")
```

### 2.7 Gabarit d'exécution d'un pipeline

```python
# projects/<projet>/run.py
import kfp
from kfp import compiler
from pipeline import pipeline_func # fonction décorée par @dsl.pipeline

compiler.Compiler().compile(pipeline_func, "pipeline.yaml")
client = kfp.Client()
run = client.create_run_from_pipeline_package(
    "pipeline.yaml",
    arguments={}, # surcharges de paramètres
    experiment_name="equipe-ml",
    run_name="manuel-test-01",
    enable_caching=True)
print(run.run_id)
```

### 2.8 Critères de qualité applicables à tous les projets

* Tous les runs MLflow portent les tags standard (2.2) et l'empreinte ou la version des données.
* Aucun mot de passe dans le code ou les manifests : tout passe par des Secrets.
* Chaque composant fixe ses `requests`/`limits` CPU et mémoire.
* Les versions des bibliothèques sont figées dans les images, jamais installées à l'exécution.
* La graine aléatoire est fixée et journalisée (`seed`).
* Le modèle enregistré possède une signature et un `input_example`.
* Un `README.md` par projet explique comment relancer le pipeline de bout en bout.
* Les fonctions de calcul (features, métriques) ont des tests unitaires exécutés en intégration continue.

---

## Projet 1 : Prédiction de churn télécom

Premier pipeline complet : validation des données, trois algorithmes candidats entraînés en parallèle, sélection du meilleur via MLflow et promotion par alias.

| Rubrique | Détail |
| :--- | :--- |
| **Jeu de données** | Telco Customer Churn (échantillon IBM, Kaggle `blastchar/telco-customer-churn`) : 7 043 clients, 21 colonnes, cible Churn (= 26,5% de « Yes »). |
| **Tâche** | Classification binaire tabulaire. |
| **Fonctionnalités Kubeflow** | Pipeline multi-étapes, artefacts Dataset, déroulement statique de tâches parallèles, étape de validation bloquante, cache sélectif. |
| **Fonctionnalités MLflow** | Comparaison de runs, `search_runs` filtré par `kfp_run_id`, registre, alias champion/challenger. |
| **Niveau et durée** | Base, environ 1 semaine pour une personne. |
| **Ressources** | 2 CPU et 4 Go par étape, aucune GPU. |

### 1.1 Objectifs
* Construire un pipeline de bout en bout reproductible, lancé depuis un notebook Kubeflow.
* Comparer logistique, forêt aléatoire et XGBoost avec une métrique commune (ROC-AUC de validation).
* N'enregistrer dans le registre que le meilleur candidat, et le promouvoir seulement s'il dépasse un seuil plancher.

### 1.2 Architecture du pipeline

| # | Étape / composant | Rôle, entrées et sorties | Ressources |
| :-: | :--- | :--- | :--- |
| **1** | `ingest` | Lit `s3://datasets/telco-churn/2026-10/data.csv`, vérifie le SHA-256, convertit `TotalCharges` en numérique (11 valeurs vides à imputer à 0), encode Churn en $0/1$. Sortie : Dataset CSV. Cache autorisé. | 1 CPU, 2 Go |
| **2** | `validate` | Contrôle du schéma (21 colonnes attendues), valeurs nulles, domaines des variables catégorielles, proportion de la classe positive entre 20% et 35%. Lève une exception en cas d'écart : le pipeline s'arrête. | 1 CPU, 2 Go |
| **3** | `split` | Découpage stratifié 70/15/15, graine 42. Sorties : train, val, test. | 1 CPU, 2 Go |
| **4** | `train_candidate` $\times 3$ | Une tâche par algorithme (`logreg`, `random_forest`, `xgboost`), exécutées en parallèle. Chaque tâche crée un run MLflow avec les métriques de validation et le modèle. | 2 CPU, 4 Go |
| **5** | `select_best` | Interroge MLflow (`tags.kfp_run_id`) et renvoie le run au meilleur `val_roc_auc`. MLflow est la source de vérité. | 1 CPU, 1 Go |
| **6** | `register_and_promote` | Enregistre le modèle du meilleur run, évalue sur test, applique `promote_if_better` avec un plancher de 0,80. | 1 CPU, 2 Go |

### 1.3 Code de référence

#### Composants principaux (`projects/p01_churn/components.py`)
```python
# projects/p01_churn/components.py
from typing import NamedTuple
from kfp import dsl
from mlops_common.kfp_utils import cpu_component

@cpu_component
def train_candidate(train: dsl.Input[dsl.Dataset], val: dsl.Input[dsl.Dataset],
                    algo: str, experiment: str, kfp_run_id: str,
                    dataset_version: str):
    import mlflow, mlflow.sklearn, pandas as pd
    from mlops_common.tracking import init
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, recall_score, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBClassifier

    tr, va = pd.read_csv(train.path), pd.read_csv(val.path)
    y_tr, y_va = tr.pop("Churn"), va.pop("Churn")
    num = tr.select_dtypes("number").columns.tolist()
    cat = [c for c in tr.columns if c not in num]

    pre = ColumnTransformer([("num", StandardScaler(), num),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    
    estimators = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=2, random_state=42),
        "xgboost": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, eval_metric="logloss", n_jobs=2),
    }

    pipe = Pipeline([("pre", pre), ("clf", estimators[algo])])
    tags = init(experiment, "p01-churn", kfp_run_id, "telco-churn", dataset_version)

    with mlflow.start_run(run_name=f"{algo}-{kfp_run_id[:8]}", tags=tags):
        mlflow.log_params({"algo": algo, "seed": 42, **{
            k: v for k, v in estimators[algo].get_params().items()
            if isinstance(v, (int, float, str, bool))}})
        pipe.fit(tr, y_tr)
        proba = pipe.predict_proba(va)[:, 1]
        mlflow.log_metrics({
            "val_roc_auc": roc_auc_score(y_va, proba),
            "val_f1": f1_score(y_va, proba > 0.5),
            "val_recall": recall_score(y_va, proba > 0.5)})
        mlflow.sklearn.log_model(pipe, "model", input_example=tr.head(3))

@cpu_component
def select_best(experiment: str, kfp_run_id: str) -> str:
    import mlflow
    mlflow.set_tracking_uri(_import_("os").environ["MLFLOW_TRACKING_URI"])
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.kfp_run_id = '{kfp_run_id}'",
        order_by=["metrics.val_roc_auc DESC"], max_results=1, output_format="list")
    if not runs:
        raise RuntimeError("Aucun run candidat trouvé")
    return runs[0].info.run_id

@cpu_component
def register_and_promote(run_id: str, model_name: str, test: dsl.Input[dsl.Dataset],
                         floor_auc: float) -> str:
    import mlflow, mlflow.sklearn, pandas as pd
    from mlops_common.registry import promote_if_better
    from sklearn.metrics import roc_auc_score

    mlflow.set_tracking_uri(_import_("os").environ["MLFLOW_TRACKING_URI"])
    te = pd.read_csv(test.path); y = te.pop("Churn")
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("test_roc_auc", roc_auc_score(y, model.predict_proba(te)[:, 1]))
        mlflow.register_model(f"runs:/{run_id}/model", model_name)

    return promote_if_better(model_name, run_id, "test_roc_auc", floor=floor_auc)
```

#### Définition du pipeline (`projects/p01_churn/pipeline.py`)
```python
# projects/p01_churn/pipeline.py
from kfp import dsl
from mlops_common.kfp_utils import with_mlflow
from components import ingest, validate, split, train_candidate, select_best, register_and_promote

ALGOS = ["logreg", "random_forest", "xgboost"]

@dsl.pipeline(name="p01-churn")
def pipeline_func(experiment: str = "equipe-ml/p01-churn",
                  model_name: str = "p01-churn-clf",
                  dataset_version: str = "2026-10",
                  floor_auc: float = 0.80):
    ing = ingest(dataset_version=dataset_version)
    val = validate(dataset=ing.outputs["dataset"])
    spl = split(dataset=ing.outputs["dataset"]).after(val)

    trainings = []
    for algo in ALGOS:
        # déroulement statique 3 tâches parallèles
        t = train_candidate(train=spl.outputs["train"], val=spl.outputs["val"],
                            algo=algo, experiment=experiment,
                            kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
                            dataset_version=dataset_version)
        with_mlflow(t).set_cpu_limit("2").set_memory_limit("4G")
        trainings.append(t)

    best = with_mlflow(select_best(experiment=experiment,
                                   kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER)).after(*trainings)
    with_mlflow(register_and_promote(run_id=best.output, model_name=model_name,
                                     test=spl.outputs["test"], floor_auc=floor_auc))
```

### 1.4 Critères d'acceptation

| Critère | Seuil ou preuve attendue |
| :--- | :--- |
| **Exécution de bout en bout** | Pipeline vert dans l'interface KFP, durée totale inférieure à 15 minutes. |
| **Traçabilité** | 3 runs candidats dans MLflow, tous porteurs du même `kfp_run_id` et des tags standard. |
| **Performance** | ROC-AUC de test supérieur à 0,80 (valeur indicative attendue : 0,83 à 0,85). |
| **Registre** | Un seul modèle enregistré par exécution, alias champion posé au premier passage, challenger aux suivants si non meilleur. |
| **Robustesse** | Un CSV volontairement corrompu (colonne manquante) arrête le pipeline à l'étape `validate`. |

---

## Projet 2 : Classification d'images CIFAR-10 sur GPU

Entraînement d'un ResNet-18 adapté aux petites images sur un nœud GPU, avec quotas de profil, tolérances, mémoire partagée et métriques système journalisées dans MLflow.

| Rubrique | Détail |
| :--- | :--- |
| **Jeu de données** | CIFAR-10 : 50 000 images d'entraînement et 10 000 de test, $32 \times 32$ pixels couleur, 10 classes ($\approx 163\text{ Mo}$). |
| **Tâche** | Classification d'images. |
| **Fonctionnalités Kubeflow** | Demande de GPU, `nodeSelector`, tolérances, `emptyDir` en mémoire pour `/dev/shm`, quota GPU du Profile. |
| **Fonctionnalités MLflow** | `enable_system_metrics_logging`, `log_figure` (matrice de confusion), `log_table` (précision par classe), `mlflow.pytorch.log_model`. |
| **Niveau et durée** | Avancé, 1 à 1,5 semaine. |
| **Ressources** | 1 GPU (16 Go de VRAM suffisent), 4 CPU, 16 Go de RAM, environ 20 à 40 minutes pour 30 époques (indicatif). |

### 4.1 Objectifs
* Configurer correctement l'accès aux GPU : quota, étiquettes, tolérances, mémoire partagée.
* Observer l'utilisation réelle du GPU (charge, mémoire) dans MLflow pour dimensionner les ressources.
* Produire des artefacts d'évaluation lisibles (matrice de confusion, précision par classe).

### 4.2 Configuration du cluster

```bash
# Quota GPU du profil (4 GPU maximum pour l'équipe)
kubectl patch profile equipe-ml --type merge -p \
  '{"spec":{"resourceQuotaSpec":{"hard":{"requests.nvidia.com/gpu":"4"}}}}'

# Étiquette et teinte du nœud GPU
kubectl label node <noeud-gpu> workload=gpu
kubectl taint node <noeud-gpu> nvidia.com/gpu=present:NoSchedule

# Vérification que le nœud annonce bien des GPU allouables
kubectl describe node <noeud-gpu> | grep -A2 "nvidia.com/gpu"
```

### 4.3 Architecture du pipeline

| # | Étape / composant | Rôle, entrées et sorties | Ressources |
| :-: | :--- | :--- | :--- |
| **1** | `prepare_data` | Télécharge CIFAR-10 (ou le copie depuis le bucket), vérifie les effectifs et le format, écrit les tenseurs dans un Dataset. Cache autorisé. | 2 CPU, 4 Go |
| **2** | `train_cifar` | Entraînement GPU avec précision mixte, augmentation (recadrage aléatoire, retournement), planificateur OneCycleLR. Métriques par époque et métriques système. | 1 GPU, 4 CPU, 16 Go |
| **3** | `evaluate` | Matrice de confusion, précision par classe, latence d'inférence par lot. Artefacts dans le run d'entraînement. | 1 GPU, 2 CPU |
| **4** | `promote` | `promote_if_better` sur `test_acc` avec un plancher de 0,90. | 1 CPU |

### 4.4 Paramétrage de la tâche GPU dans KFP

```python
from kfp import kubernetes

t = train_cifar(experiment=experiment, kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
                epochs=30, batch_size=256, lr=0.1)
with_mlflow(t)
t.set_accelerator_type("nvidia.com/gpu").set_accelerator_limit(1)
t.set_cpu_request("4").set_memory_request("16G").set_memory_limit("16G")
kubernetes.add_node_selector(t, label_key="workload", label_value="gpu")
kubernetes.add_toleration(t, key="nvidia.com/gpu", operator="Exists", effect="NoSchedule")

# /dev/shm trop petit par défaut: les DataLoader multi-processus plantent (« bus error »)
kubernetes.empty_dir_mount(t, volume_name="shm", mount_path="/dev/shm",
                           medium="Memory", size_limit="2Gi")
```

### 4.5 Code d'entraînement

```python
# projects/p04_cifar/train.py (cœur du composant train_cifar)
import mlflow, torch, torch.nn as nn, torchvision as tv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from mlops_common.tracking import init

CLASSES = ["avion", "auto", "oiseau", "chat", "cerf",
           "chien", "grenouille", "cheval", "bateau", "camion"]

def build_model():
    m = tv.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False) # adapté aux images 32 x 32
    m.maxpool = nn.Identity()
    return m

def run(experiment, kfp_run_id, epochs, batch_size, lr, train_loader, test_loader):
    dev = "cuda"
    tags = init(experiment, "p04-cifar", kfp_run_id, "cifar10", "v1")
    mlflow.enable_system_metrics_logging() # GPU, CPU, mémoire (pynvml, psutil)
    
    with mlflow.start_run(run_name=f"resnet18-{kfp_run_id[:8]}", tags=tags):
        mlflow.log_params({"epochs": epochs, "batch_size": batch_size, "lr": lr,
                           "arch": "resnet18-cifar", "amp": True, "seed": 42})
        model = build_model().to(dev)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))
        scaler = torch.cuda.amp.GradScaler()

        for epoch in range(epochs):
            model.train(); loss_sum = 0.0
            for x, y in train_loader:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = nn.functional.cross_entropy(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                loss_sum += loss.item()
            acc, _, _ = evaluate(model, test_loader, dev)
            mlflow.log_metrics({"train_loss": loss_sum / len(train_loader), "val_acc": acc}, step=epoch)

        acc, y_true, y_pred = evaluate(model, test_loader, dev)
        mlflow.log_metric("test_acc", acc)

        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, xticks_rotation=45)
        mlflow.log_figure(fig, "evaluation/confusion_matrix.png")

        per_class = pd.DataFrame({"classe": CLASSES,
                                 "precision": cm.diagonal() / cm.sum(axis=0),
                                 "rappel": cm.diagonal() / cm.sum(axis=1)})
        mlflow.log_table(per_class, "evaluation/per_class.json")
        mlflow.pytorch.log_model(model.cpu(), "model", registered_model_name="p04-cifar-resnet18")

def evaluate(model, loader, dev):
    model.eval(); ys, ps = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in loader:
            ps.append(model(x.to(dev)).argmax(1).cpu()); ys.append(y)
    y_true, y_pred = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return float((y_true == y_pred).mean()), y_true, y_pred
```

### 4.6 Critères d'acceptation

| Critère | Seuil ou preuve attendue |
| :--- | :--- |
| **Placement** | Le pod s'exécute sur le nœud GPU (vérifiable avec `kubectl get pod -o wide`). |
| **Quota** | Un deuxième job demandant plus de GPU que le quota reste `Pending` avec un événement de quota explicite (test négatif documenté). |
| **Performance** | Précision de test supérieure à 92% (valeur indicative : 93 à 95% avec ce schéma). |
| **Métriques système** | Courbes `system/gpu_0_utilization_percentage` et mémoire GPU visibles dans le run ; une recommandation de dimensionnement est rédigée à partir d'elles. |
| **Artefacts** | Matrice de confusion et tableau par classe consultables dans l'interface MLflow. |

---

## Projet 3 : Analyse de sentiment IMDb avec DistilBERT

Fine-tuning d'un transformeur sur des critiques de films, étape de tokenisation mise en cache dans KFP, journalisation Hugging Face vers MLflow et déploiement avec KServe.

| Rubrique | Détail |
| :--- | :--- |
| **Jeu de données** | IMDb Large Movie Review Dataset : 25 000 critiques d'entraînement et 25 000 de test, équilibrées (positif/négatif). Chargement par la bibliothèque datasets. Usage non commercial. |
| **Tâche** | Classification de texte (NLP). |
| **Fonctionnalités Kubeflow** | Cache KFP sur la tokenisation, GPU, accès aux modèles Hugging Face (miroir ou cache), `InferenceService` de type `huggingface`. |
| **Fonctionnalités MLflow** | `MLflowCallback` de Hugging Face dans un run existant, `mlflow.transformers.log_model`, export du modèle au format Hugging Face en artefact. |
| **Niveau et durée** | Avancé, 1,5 semaine. |
| **Ressources** | Entraînement : 1 GPU (type T4 ou supérieur), 8 Go de RAM. Variante CPU sur 2 000 exemples pour valider le pipeline. |

### 5.1 Objectifs
* Isoler la tokenisation dans une étape cachée : elle ne se ré-exécute que si le texte, le tokenizer ou la longueur maximale changent.
* Faire écrire le Trainer Hugging Face dans le run MLflow que vous créez, avec vos tags standard.
* Déployer le modèle et l'interroger en HTTP.

### 5.2 Architecture du pipeline

| # | Étape / composant | Rôle, entrées et sorties | Ressources |
| :-: | :--- | :--- | :--- |
| **1** | `tokenize` | Charge IMDb, tokenise avec `max_length=256` (paramètre), enregistre le résultat dans l'artefact Dataset (dossier `save_to_disk`). Cache activé : mêmes entrées, même sortie. | 2 CPU, 8 Go |
| **2** | `finetune` | Fine-tuning 2 époques, fp16, journalisation par le callback ; export du modèle HF et `mlflow.transformers.log_model`. | 1 GPU, 4 CPU, 12 Go |
| **3** | `evaluate` | Précision, F1 et matrice de confusion sur le test complet ; 20 erreurs types en tableau MLflow (`log_table`) pour l'analyse qualitative. | 1 GPU |
| **4** | `promote` | Promotion par alias avec plancher à 0,90. | 1 CPU |
| **5** | `deploy` | Crée ou met à jour l'InferenceService avec l'URI du modèle `hf_model/` du champion. | 1 CPU |

### 5.3 Code de référence

#### Tokenisation et fine-tuning (`projects/p05_imdb/components.py`)
```python
# projects/p05_imdb/components.py
@cpu_component
def tokenize(dataset_out: dsl.Output[dsl.Dataset], model_id: str = "distilbert-base-uncased",
             max_length: int = 256, sample: int = 0):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = load_dataset("imdb")
    if sample:
        # mode test rapide
        ds["train"] = ds["train"].shuffle(seed=42).select(range(sample))
        ds["test"] = ds["test"].shuffle(seed=42).select(range(sample))
        
    tok = AutoTokenizer.from_pretrained(model_id)
    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=max_length),
                batched=True, remove_columns=["text"])
    ds.save_to_disk(dataset_out.path) # dossier dans l'artefact

@gpu_component
def finetune(dataset: dsl.Input[dsl.Dataset], experiment: str, kfp_run_id: str,
             model_id: str, model_name: str, epochs: int = 2, lr: float = 2e-5) -> str:
    import mlflow, mlflow.transformers, numpy as np, os, torch
    from datasets import load_from_disk
    from mlops_common.tracking import init
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)

    ds = load_from_disk(dataset.path)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=2, id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1})

    def metrics(p):
        pred = np.argmax(p.predictions, axis=1)
        return {"accuracy": accuracy_score(p.label_ids, pred),
                "f1": f1_score(p.label_ids, pred)}

    args = TrainingArguments(
        output_dir="/tmp/out", num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=32, per_device_eval_batch_size=64,
        eval_strategy="epoch", # evaluation_strategy avant transformers 4.41
        save_strategy="no", logging_steps=50, seed=42,
        fp16=torch.cuda.is_available(), report_to=["mlflow"])

    tags = init(experiment, "p05-imdb", kfp_run_id, "imdb", "hf-datasets")
    os.environ["HF_MLFLOW_LOG_ARTIFACTS"] = "0" # nous journalisons nous-mêmes le modèle

    with mlflow.start_run(run_name=f"distilbert-{kfp_run_id[:8]}", tags=tags) as run:
        trainer = Trainer(model=model, args=args, train_dataset=ds["train"],
                          eval_dataset=ds["test"], tokenizer=tok,
                          data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
        trainer.train()
        res = trainer.evaluate()
        mlflow.log_metrics({"test_accuracy": res["eval_accuracy"], "test_f1": res["eval_f1"]})
        
        trainer.save_model("/tmp/hf_model"); tok.save_pretrained("/tmp/hf_model")
        mlflow.log_artifacts("/tmp/hf_model", artifact_path="hf_model") # pour KServe
        mlflow.transformers.log_model(
            transformers_model={"model": trainer.model, "tokenizer": tok},
            artifact_path="model", task="text-classification",
            registered_model_name=model_name)
        return run.info.run_id
```

### 5.4 Déploiement KServe

Le modèle est servi à partir du dossier `hf_model/` (format Hugging Face standard) avec le runtime `huggingface` de KServe, qui lit directement ce format. Le secret S3 et le compte de service sont ceux décrits au guide de configuration (annotations `serving.kserve.io/s3-*`).

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: imdb-sentiment
  namespace: equipe-ml
spec:
  predictor:
    serviceAccountName: sa-s3
    model:
      modelFormat:
        name: huggingface
      args:
        - --model_name=imdb-sentiment
      storageUri: s3://mlflow-artifacts/<exp_id>/<run_id>/artifacts/hf_model
      resources:
        requests: {cpu: "2", memory: 4Gi}
        limits: {cpu: "4", memory: 8Gi}
```

Exemple de test (accès interne au cluster, protocole OpenAI-compatible ou V1 selon la version) :
```bash
curl -s -H "Content-Type: application/json" \
  http://imdb-sentiment.equipe-ml.svc.cluster.local/v1/models/imdb-sentiment:predict \
  -d '{"instances": ["A moving film with superb acting.", "Two hours of my life wasted."]}'
```

---

## Projet 4 : Détection de fraude bancaire (classes très déséquilibrées)

Comparer deux traitements du déséquilibre (pondération des classes et SMOTE), choisir un seuil de décision selon une contrainte de précision, empaqueter ce seuil dans le modèle et valider la promotion contre le champion.

| Rubrique | Détail |
| :--- | :--- |
| **Jeu de données** | Credit Card Fraud Detection (ULB) : 284 807 transactions sur deux jours, 492 fraudes (0,172 %), variables V1 à V28 (composantes anonymisées), Time, Amount, cible Class. Disponible sur OpenML (identifiant 1597) ou Kaggle. |
| **Tâche** | Classification binaire à classes très déséquilibrées. |
| **Fonctionnalités Kubeflow** | Condition de validation (`dsl.If`) avant promotion, tâches comparatives, ressources mémoire dimensionnées. |
| **Fonctionnalités MLflow** | Modèle pyfunc personnalisé embarquant le seuil, métriques adaptées (PR-AUC), figures, gate de promotion contre le champion. |
| **Niveau et durée** | Avancé, 1 semaine. |
| **Ressources** | 4 CPU et 8 Go pour l'entraînement LightGBM. |

### 6.1 Objectifs
* Éviter le piège de l'exactitude (99,8% en prédisant toujours « légitime ») : travailler avec PR-AUC, précision et rappel.
* Respecter la chronologie : entraîner sur le passé, valider puis tester sur le futur.
* Ne jamais appliquer SMOTE hors du jeu d'entraînement (fuite de données).
* Faire du seuil de décision une propriété versionnée du modèle.

### 6.2 Architecture du pipeline

| # | Étape / composant | Rôle, entrées et sorties | Ressources |
| :-: | :--- | :--- | :--- |
| **1** | `ingest_validate` | Charge les données, vérifie 284 807 lignes et 492 fraudes, trie par Time. | 2 CPU, 4 Go |
| **2** | `temporal_split` | 70% les plus anciens en entraînement, 15% suivants en validation, 15% derniers en test. | 1 CPU, 2 Go |
| **3** | `train_strategy` $\times 2$ | Stratégies `class_weight` et `smote`. Chaque tâche entraîne LightGBM, calcule la PR-AUC de validation, choisit le seuil et crée un run. | 4 CPU, 8 Go |
| **4** | `pick_and_register` | Retient la stratégie de meilleure PR-AUC de validation, évalue sur le test, enregistre le modèle pyfunc avec seuil. | 1 CPU, 2 Go |
| **5** | `gate` | Si `test_pr_auc` dépasse celle du champion d'au moins 0,005 et le plancher de 0,70 : alias champion. Sinon challenger ou rejected. | 1 CPU |

### 6.3 Code de référence

#### Modèle pyfunc (`projects/p06_fraud/model.py`)
```python
# projects/p06_fraud/model.py
import mlflow.pyfunc, pandas as pd

class ThresholdedModel(mlflow.pyfunc.PythonModel):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def load_context(self, context):
        import joblib
        self.model = joblib.load(context.artifacts["model"])

    def predict(self, context, model_input, params=None):
        proba = self.model.predict_proba(model_input)[:, 1]
        return pd.DataFrame({"fraud_proba": proba, "is_fraud": (proba >= self.threshold).astype(int)})
```

#### Entraînement par stratégie, seuil et enregistrement (`projects/p06_fraud/components.py`)
```python
# projects/p06_fraud/components.py
import joblib, mlflow, numpy as np
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, precision_recall_curve
from projects.p06_fraud.model import ThresholdedModel

def pick_threshold(y_val, proba, min_precision=0.90):
    """Seuil maximisant le rappel sous contrainte de précision."""
    prec, rec, thr = precision_recall_curve(y_val, proba)
    ok = np.where(prec[:-1] >= min_precision)[0]
    return float(thr[ok[np.argmax(rec[ok])]]) if len(ok) else 0.5

def train(strategy, X_tr, y_tr, X_va, y_va, min_precision=0.90):
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31,
                  subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4)
    if strategy == "class_weight":
        params["scale_pos_weight"] = float((y_tr == 0).sum() / (y_tr == 1).sum())
    elif strategy == "smote":
        X_tr, y_tr = SMOTE(sampling_strategy=0.1, random_state=42).fit_resample(X_tr, y_tr)

    model = LGBMClassifier(**params).fit(X_tr, y_tr)
    proba = model.predict_proba(X_va)[:, 1]
    thr = pick_threshold(y_va, proba, min_precision)

    mlflow.log_params({"strategy": strategy, "min_precision": min_precision, "threshold": thr, **params})
    mlflow.log_metric("val_pr_auc", average_precision_score(y_va, proba))
    return model, thr

def log_final(model, thr, X_te, y_te, model_name):
    proba = model.predict_proba(X_te)[:, 1]
    mlflow.log_metric("test_pr_auc", average_precision_score(y_te, proba))
    joblib.dump(model, "/tmp/model.joblib")
    wrapper = ThresholdedModel(thr)

    mlflow.pyfunc.log_model(
        "model", python_model=wrapper, artifacts={"model": "/tmp/model.joblib"},
        input_example=X_te.head(3), registered_model_name=model_name,
        pip_requirements=["mlflow", "lightgbm", "joblib", "pandas", "scikit-learn"])
```

> **Signature :** Avec un `input_example`, MLflow déduit une signature d'entrée ; pour fixer aussi la sortie, passez `signature=infer_signature(X_te.head(5), wrapper.predict(None, X_te.head(5)))` après avoir chargé le contexte. L'important est que la signature figure bien dans le modèle enregistré.

#### Pipeline porte de validation avant promotion
```python
best = with_mlflow(pick_and_register(strategy_a=a.output, strategy_b=b.output, ...))

with dsl.If(best.outputs["above_floor"] == "true", name="plancher-atteint"):
    with_mlflow(gate(run_id=best.outputs["run_id"], model_name=model_name, min_delta=0.005, floor=0.70))

with dsl.If(best.outputs["above_floor"] == "false", name="plancher-non-atteint"):
    with_mlflow(mark_rejected(run_id=best.outputs["run_id"], model_name=model_name))
```

> **Version de kfp :** `dsl.If` est disponible dans les versions récentes de `kfp 2.x` ; sur les versions plus anciennes, utilisez `dsl.Condition` qui a la même syntaxe.

---

## Projet 5 : Durée de course de taxi sur gros volume (NYC TLC)

Nettoyage parallèle de plusieurs fichiers Parquet mensuels avec ParallelFor et Collected, entraînement sur le passé, évaluation sur le mois suivant et traçabilité des données avec l'API de dataset MLflow.

| Rubrique | Détail |
| :--- | :--- |
| **Jeu de données** | NYC TLC Yellow Taxi Trip Records, fichiers Parquet mensuels de janvier à mars 2024 (environ 3 millions de courses par mois). Données ouvertes de la ville de New York. Cible : durée de course en minutes, calculée à partir des heures de prise en charge et de dépose. |
| **Tâche** | Régression sur données volumineuses. |
| **Fonctionnalités Kubeflow** | `ParallelFor` avec `parallelism`, `dsl.Collected`, ressources mémoire élevées, secret S3. |
| **Fonctionnalités MLflow** | `mlflow.data.from_pandas` et `log_input`, signature, modèle de référence journalisé pour comparaison, tableau d'erreurs par heure. |
| **Niveau et durée** | Avancé, 1,5 semaine. |
| **Ressources** | Nettoyage : 2 CPU, 6 Go par mois ; entraînement : 8 CPU, 16 Go. |

### 7.1 Objectifs
* Paralléliser le nettoyage mois par mois et rassembler les résultats avec `dsl.Collected`.
* Valider dans le temps : entraînement sur les mois précédents, test sur le dernier mois.
* Enregistrer dans MLflow l'identité exacte des données utilisées (source, nombre de lignes, mois).

### 7.2 Architecture du pipeline

| # | Étape / composant | Rôle, entrées et sorties | Ressources |
| :-: | :--- | :--- | :--- |
| **1** | `clean_month` (`ParallelFor` $\times 3$) | Télécharge `yellow_tripdata_<mois>.parquet`, calcule `duration_min`, filtre : durée entre 1 et 180 min, distance $>0$, passagers $\ge 1$, tarif $>0$, dates dans le mois. Écrit `s3://datasets/taxi/clean/<mois>.parquet`. Renvoie le mois traité et son nombre de lignes. | 2 CPU, 6 Go |
| **2** | `build_features` | Prend la liste collectée, lit les fichiers nettoyés, crée heure, jour de semaine, week-end, zones de départ et d'arrivée, code tarif, distance, et écrit les jeux train/test (test = dernier mois). | 4 CPU, 12 Go |
| **3** | `baseline` | Médiane de durée par couple (zone de départ, heure) : référence à battre, journalisée dans son propre run. | 1 CPU, 4 Go |
| **4** | `train` | LightGBM, journalisation du dataset, signature, métriques globales et par tranche horaire. | 8 CPU, 16 Go |
| **5** | `promote` | Promotion si la MAE de test est inférieure d'au moins 10 % à la baseline et au champion. | 1 CPU |

### 7.3 Code de référence

#### Pipeline avec ParallelFor et Collected (`projects/p07_taxi/pipeline.py`)
```python
# projects/p07_taxi/pipeline.py
from typing import List
from kfp import dsl, kubernetes

MONTHS = ["2024-01", "2024-02", "2024-03"]

@dsl.pipeline(name="p07-taxi")
def pipeline_func(experiment: str = "equipe-ml/p07-taxi"):
    with dsl.ParallelFor(items=MONTHS, parallelism=3) as month:
        c = clean_month(month=month)
        c.set_cpu_limit("2").set_memory_limit("6G")
        kubernetes.use_secret_as_env(c, "datasets-s3",
                                     {"AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
                                      "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY"})
        c.set_env_variable("S3_ENDPOINT", "http://minio.mlflow.svc.cluster.local:9000")

    feats = build_features(months_done=dsl.Collected(c.output)) # attend les 3 mois
    feats.set_cpu_limit("4").set_memory_limit("12G")

    tr = with_mlflow(train(train=feats.outputs["train"], test=feats.outputs["test"],
                           experiment=experiment, kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER))
    tr.set_cpu_limit("8").set_memory_limit("16G")
```

#### Nettoyage et entraînement (`projects/p07_taxi/components.py`)
```python
# projects/p07_taxi/components.py
@cpu_component
def clean_month(month: str) -> str:
    import os, pandas as pd
    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID",
            "trip_distance", "passenger_count", "RatecodeID", "fare_amount"]
    df = pd.read_parquet(url, columns=cols)
    df["duration_min"] = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
    
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthBegin(1)
    
    df = df[(df.duration_min.between(1, 180)) & (df.trip_distance > 0)
            & (df.passenger_count >= 1) & (df.fare_amount > 0)
            & (df.tpep_pickup_datetime >= start) & (df.tpep_pickup_datetime < end)]
    
    df.to_parquet(f"s3://datasets/taxi/clean/{month}.parquet", index=False,
                  storage_options={"client_kwargs": {"endpoint_url": os.environ["S3_ENDPOINT"]}})
    return month

@cpu_component
def train(train: dsl.Input[dsl.Dataset], test: dsl.Input[dsl.Dataset],
          experiment: str, kfp_run_id: str):
    import mlflow, mlflow.lightgbm, pandas as pd
    from lightgbm import LGBMRegressor
    from mlflow.models import infer_signature
    from mlops_common.tracking import init
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    tr, te = pd.read_parquet(train.path), pd.read_parquet(test.path)
    target = "duration_min"; feats = [c for c in tr.columns if c != target]
    tags = init(experiment, "p07-taxi", kfp_run_id, "nyc-tlc-yellow", "2024-01..03")

    with mlflow.start_run(run_name=f"lgbm-{kfp_run_id[:8]}", tags=tags):
        mlflow.log_input(mlflow.data.from_pandas(
            tr.sample(100_000, random_state=42), source="s3://datasets/taxi/clean/",
            name="taxi-train-sample", targets=target), context="training")
        mlflow.log_params({"n_rows_train": len(tr), "n_rows_test": len(te),
                           "months": "2024-01, 2024-02 -> 2024-03"})

        model = LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=127,
                              subsample=0.8, colsample_bytree=0.8, n_jobs=8, random_state=42)
        model.fit(tr[feats], tr[target], categorical_feature=["PULocationID", "DOLocationID"])
        pred = model.predict(te[feats])

        mlflow.log_metrics({
            "test_mae": mean_absolute_error(te[target], pred),
            "test_rmse": mean_squared_error(te[target], pred) ** 0.5,
            "test_r2": r2_score(te[target], pred)})

        by_hour = (te.assign(abs_err=(te[target] - pred).abs())
                   .groupby("pickup_hour").abs_err.mean().reset_index())
        mlflow.log_table(by_hour, "evaluation/mae_by_hour.json")

        mlflow.lightgbm.log_model(model, "model",
                                  signature=infer_signature(te[feats].head(100), pred[:100]),
                                  registered_model_name="p07-taxi-duration")
```

> **Version de kfp :** `dsl.Collected` demande une version récente de `kfp 2.x` (2.7 ou plus est conseillé). Les sorties d'une tâche de `ParallelFor` s'obtiennent sous forme de liste dans la tâche aval ; le paramètre correspondant doit être typé `List[str]`.

### 7.4 Critères d'acceptation

| Critère | Seuil ou preuve attendue |
| :--- | :--- |
| **Parallélisme** | Les trois tâches de nettoyage s'exécutent simultanément (visible dans le graphe KFP) ; le temps total est proche de la durée d'un seul mois. |
| **Traçabilité des données** | Le run contient un dataset d'entrée (onglet « Datasets ») et les paramètres de volumétrie. |
| **Performance** | MAE de test inférieure d'au moins 10% à la baseline (indicatif : de l'ordre de 3 à 4 minutes de MAE pour cette tâche). |
| **Signature** | Le modèle enregistré porte une signature d'entrée à 7 colonnes et une sortie numérique. |
| **Mémoire** | Aucun pod `OOMKilled` ; les limites mémoire retenues sont justifiées par les mesures. |

---

## Projet 6 : Prévision de la demande électrique avec réentraînement planifié

Prévision multi-horizons de la consommation horaire, ré-exécutée chaque semaine par un recurring run. Chaque nouveau modèle est comparé au champion sur la même fenêtre de test avant promotion.

| Rubrique | Détail |
| :--- | :--- |
| **Jeu de données** | UCI Electricity Load Diagrams 2011-2014 : consommation de 370 clients au pas de 15 minutes. On agrège en une série horaire (somme des clients), soit environ 26 000 points. Licence CC BY 4.0. |
| **Tâche** | Prévision de séries temporelles, horizons 1 h, 24 h et 48 h. |
| **Fonctionnalités Kubeflow** | Recurring run (cron), `max_concurrency`, `no_catchup`, état persistant dans le stockage objet, placeholder de date d'exécution. |
| **Fonctionnalités MLflow** | Évaluation du champion sur la nouvelle fenêtre, métriques par horizon, modèle pyfunc multi-horizons, alias. |
| **Niveau et durée** | Avancé, 1,5 semaine. |
| **Ressources** | 4 CPU et 8 Go ; exécution de 5 à 10 minutes. |

### 8.1 Objectifs
* Simuler l'arrivée hebdomadaire de nouvelles données en avançant un curseur d'une semaine à chaque exécution.
* Comparer équitablement l'ancien et le nouveau modèle : même fenêtre, mêmes données, même métrique.
* Mettre en place une exécution planifiée sans doublons ni rattrapage involontaire.

### 8.2 Architecture du pipeline

| # | Étape / composant | Rôle, entrées et sorties | Ressources |
| :-: | :--- | :--- | :--- |
| **1** | `advance_cursor` | Lit `s3://datasets/electricity/state/cursor.json`, avance la date de coupure d'une semaine, renvoie `as_of`. Écrit le nouvel état seulement en fin de pipeline réussi. | 0,5 CPU |
| **2** | `load_series` | Charge la série horaire jusqu'à `as_of`. Aucune donnée postérieure n'est lisible : protection contre la fuite temporelle. | 1 CPU, 2 Go |
| **3** | `make_features` | Retards (1, 2, 3, 24, 48, 168 h), moyenne mobile 24 h, heure, jour de semaine, jour férié. Un jeu de variables par horizon (stratégie directe). | 2 CPU, 4 Go |
| **4** | `train_forecaster` | Un LightGBM par horizon (1, 24, 48). Fenêtre de test : les 4 dernières semaines avant `as_of`. Run MLflow avec `wape_h1`, `wape_h24`, `wape_h48`. | 4 CPU, 8 Go |
| **5** | `compare_to_champion` | Charge `models:/p08-demand-forecast@champion`, le rejoue sur la même fenêtre, journalise `champion_wape_h24`. Promeut si le WAPE à 24 h est amélioré d'au moins 1%. | 2 CPU, 4 Go |
| **6** | `commit_cursor` | Écrit le nouveau curseur. Si une étape précédente a échoué, le curseur n'avance pas et la semaine est rejouée. | 0,5 CPU |

### 8.3 Code de référence

#### Curseur de données et comparaison au champion (`projects/p08_demand/components.py`)
```python
# projects/p08_demand/components.py
@cpu_component
def advance_cursor(start: str = "2013-01-07", end: str = "2014-12-01") -> str:
    import json, os, boto3, pandas as pd
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"])
    key = "electricity/state/cursor.json"
    try:
        cur = json.loads(s3.get_object(Bucket="datasets", Key=key)["Body"].read())["as_of"]
    except s3.exceptions.NoSuchKey:
        cur = start
    nxt = min(pd.Timestamp(cur) + pd.Timedelta(weeks=1), pd.Timestamp(end))
    return nxt.strftime("%Y-%m-%d")

@cpu_component
def compare_to_champion(run_id: str, model_name: str, as_of: str,
                        tolerance: float = 0.01) -> str:
    import mlflow, numpy as np, pandas as pd
    from mlflow import MlflowClient
    from projects.p08_demand.features import backtest_frame

    mlflow.set_tracking_uri(_import_("os").environ["MLFLOW_TRACKING_URI"])
    c = MlflowClient()
    X, y = backtest_frame(as_of, weeks=4, horizon=24) # (X, y) de la fenêtre de test

    def wape(pred):
        return float(np.abs(y - pred).sum() / np.abs(y).sum())

    new = mlflow.pyfunc.load_model(f"runs:/{run_id}/model").predict(X)["h24"].values
    new_w = wape(new)

    try:
        champ = c.get_model_version_by_alias(model_name, "champion")
        old = mlflow.pyfunc.load_model(f"models:/{model_name}@champion").predict(X)["h24"].values
        old_w = wape(old)
    except Exception:
        champ, old_w = None, float("inf")

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"wape_h24_window": new_w,
                            "champion_wape_h24_window": old_w if champ else -1.0})

    mv = next(v for v in c.search_model_versions(f"name='{model_name}'") if v.run_id == run_id)
    alias = "champion" if new_w <= old_w * (1 - tolerance) else "challenger"
    c.set_registered_model_alias(model_name, alias, mv.version)
    return alias
```

#### Pipeline (`projects/p08_demand/pipeline.py`)
```python
# projects/p08_demand/pipeline.py
@dsl.pipeline(name="p08-demand")
def pipeline_func(experiment: str = "equipe-ml/p08-demand",
                  model_name: str = "p08-demand-forecast"):
    cur = advance_cursor()
    series = load_series(as_of=cur.output)
    feats = make_features(series=series.outputs["series"])

    tr = with_mlflow(train_forecaster(features=feats.outputs["features"],
                                      as_of=cur.output, experiment=experiment,
                                      kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER, model_name=model_name))

    cmp_ = with_mlflow(compare_to_champion(run_id=tr.output, model_name=model_name, as_of=cur.output))
    commit_cursor(as_of=cur.output).after(cmp_)
```

#### Planification
```python
import kfp

client = kfp.Client()
exp = client.create_experiment("equipe-ml-planifie")
job = client.create_recurring_run(
    experiment_id=exp.experiment_id,
    job_name="p08-demand-hebdo",
    pipeline_package_path="pipeline.yaml",
    cron_expression="0 0 3 * * 1", # lundi 03:00, format à 6 champs (secondes comprises)
    max_concurrency=1,             # jamais deux exécutions en parallèle
    no_catchup=True,               # pas de rattrapage des exécutions manquées
    enable_caching=False,
    params={"experiment": "equipe-ml/p08-demand"})
print(job.recurring_run_id)
```

#### Pyfunc multi-horizons
```python
class MultiHorizonForecaster(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import joblib
        self.models = {h: joblib.load(context.artifacts[f"h{h}"]) for h in (1, 24, 48)}

    def predict(self, context, model_input, params=None):
        return pd.DataFrame({f"h{h}": m.predict(model_input[m.feature_names_in_])
                             for h, m in self.models.items()}, index=model_input.index)
```

### 8.4 Critères d'acceptation

| Critère | Seuil ou preuve attendue |
| :--- | :--- |
| **Planification** | Au moins 4 exécutions hebdomadaires consécutives (accélérées en test par un cron toutes les 15 minutes), sans chevauchement. |
| **Comparaison loyale** | Le run candidat contient `wape_h24_window` et `champion_wape_h24_window` calculés sur la même fenêtre. |
| **Historique** | Chaque promotion ou refus est lisible dans le registre (versions successives, alias, tag `validated_by`). |
| **Reprise** | Si `train_forecaster` échoue volontairement, le curseur n'avance pas et l'exécution suivante rejoue la même semaine. |
| **Performance** | WAPE à 24 h inférieur à 8% (valeur indicative sur la série agrégée : 3 à 6%). |

---

## Projet 7 : Recommandation de films et service en ligne

Système de recommandation par factorisation matricielle (ALS), empaqueté comme modèle pyfunc personnalisé, puis exposé via KServe avec un transformer qui enrichit la réponse avec les titres de films.

| Rubrique | Détail |
| :--- | :--- |
| **Jeu de données** | MovieLens 1M (GroupLens) : 1 000 209 notes de 6 040 utilisateurs sur 3 706 films, fichiers `ratings.dat`, `movies.dat`, `users.dat`. Usage de recherche et non commercial. |
| **Tâche** | Recommandation top-N par filtrage collaboratif implicite. |
| **Fonctionnalités Kubeflow** | Pipeline d'évaluation hors ligne, InferenceService avec transformer. |
| **Fonctionnalités MLflow** | Modèle pyfunc avec plusieurs artefacts (facteurs, index, films populaires), métriques de classement, chargement par alias. |
| **Niveau et durée** | Avancé, 1,5 semaine. |
| **Ressources** | Entraînement : 4 CPU, 8 Go, quelques minutes. Service : 1 CPU, 2 Go par pod. |

### 9.1 Objectifs
* Évaluer un recommandeur avec des métriques de classement et une séparation temporelle.
* Empaqueter modèle, index et solution de repli (films populaires pour les nouveaux utilisateurs) dans un seul objet versionné.
* Séparer la logique d'enrichissement (titres) de celle du modèle grâce au transformer KServe.

### 9.2 Architecture du pipeline

| # | Étape / composant | Rôle, entrées et sorties | Ressources |
| :-: | :--- | :--- | :--- |
| **1** | `ingest` | Télécharge `https://files.grouplens.org/datasets/movielens/ml-1m.zip` (ou lit le bucket), convertit en Parquet. Note $\ge 4$ considérée comme interaction positive. | 1 CPU, 2 Go |
| **2** | `split_leave_last` | Pour chaque utilisateur, la dernière interaction positive (par horodatage) va au test, les autres à l'entraînement. | 1 CPU, 4 Go |
| **3** | `train_als` | ALS implicite : 64 facteurs, régularisation 0,01, 20 itérations, confiance = $1 + 40 \times \text{note}$. Grille réduite sur facteurs et régularisation (4 runs). | 4 CPU, 8 Go |
| **4** | `evaluate` | HitRate@10, NDCG@10 et couverture du catalogue ; comparaison avec la baseline « films les plus populaires ». | 2 CPU, 4 Go |
| **5** | `package_and_register` | Construit le pyfunc et l'enregistre, puis `promote_if_better` sur `ndcg_at_10`. | 1 CPU, 2 Go |

### 9.3 Code de référence

#### Modèle pyfunc personnalisé (`projects/p09_recsys/model.py`)
```python
# projects/p09_recsys/model.py
import json, mlflow.pyfunc, numpy as np, pandas as pd

class ALSRecommender(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.U = np.load(context.artifacts["user_factors"])
        self.V = np.load(context.artifacts["item_factors"])
        self.users = json.load(open(context.artifacts["user_index"])) # id utilisateur -> ligne
        self.items = json.load(open(context.artifacts["item_ids"]))   # ligne -> id film
        self.seen = json.load(open(context.artifacts["seen"]))        # id utilisateur -> lignes vues
        self.popular = json.load(open(context.artifacts["popular"]))  # repli: ids populaires

    def predict(self, context, model_input, params=None):
        out = []
        for _, row in model_input.iterrows():
            k = int(row["k"]) if "k" in model_input.columns else 10
            u = self.users.get(str(int(row["user_id"])))
            
            if u is None:
                # nouvel utilisateur
                ids = self.popular[:k]
            else:
                scores = self.V @ self.U[u]
                scores[self.seen.get(str(int(row["user_id"])), [])] = -np.inf
                top = np.argpartition(-scores, k)[:k]
                top = top[np.argsort(-scores[top])]
                ids = [self.items[i] for i in top]
                
            out.append(",".join(str(int(i)) for i in ids))
        return pd.DataFrame({"user_id": model_input["user_id"].values, "movie_ids": out})
```

#### Entraînement et empaquetage (`projects/p09_recsys/components.py`)
```python
# projects/p09_recsys/components.py (extraits de train_als et package)
import implicit, scipy.sparse as sp

model = implicit.als.AlternatingLeastSquares(
    factors=64, regularization=0.01, iterations=20, random_state=42, use_gpu=False)

conf = sp.csr_matrix((1 + 40 * ratings, (user_rows, item_rows))) # utilisateurs x films
model.fit(conf)

np.save("/tmp/user_factors.npy", model.user_factors)
np.save("/tmp/item_factors.npy", model.item_factors)
# + user_index.json, item_ids.json, seen.json, popular.json

mlflow.pyfunc.log_model(
    "model", python_model=ALSRecommender(),
    artifacts={"user_factors": "/tmp/user_factors.npy", "item_factors": "/tmp/item_factors.npy",
               "user_index": "/tmp/user_index.json", "item_ids": "/tmp/item_ids.json",
               "seen": "/tmp/seen.json", "popular": "/tmp/popular.json"},
    input_example=pd.DataFrame({"user_id": [1, 2], "k": [10, 10]}),
    registered_model_name="p09-recommender",
    pip_requirements=["mlflow", "numpy", "pandas"])
```

### 9.4 Déploiement avec transformer

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: p09-recommender
  namespace: equipe-ml
spec:
  transformer:
    containers:
      - name: kserve-container
        image: registry.example.com/mlops/movie-transformer:1.0
        args: ["--model_name=p09-recommender", "--predictor_protocol=v2"]
  predictor:
    serviceAccountName: sa-s3
    model:
      modelFormat:
        name: mlflow
      protocolVersion: v2
      storageUri: s3://mlflow-artifacts/<exp_id>/<run_id>/artifacts/model
```

#### Transformer KServe (`transformer/app.py`)
```python
# transformer/app.py
import json
from kserve import Model, ModelServer, model_server

class MovieTransformer(Model):
    def __init__(self, name, predictor_host, protocol):
        super().__init__(name)
        self.predictor_host = predictor_host
        self.protocol = protocol
        self.titles = json.load(open("/app/titles.json")) # id film -> titre
        self.ready = True

    def preprocess(self, payload, headers=None):
        # entrée simple {"user_id": 42, "k": 5} -> tenseurs V2 attendus par MLServer
        return {"inputs": [
            {"name": "user_id", "shape": [1], "datatype": "INT64", "data": [payload["user_id"]]},
            {"name": "k", "shape": [1], "datatype": "INT64", "data": [payload.get("k", 10)]}
        ]}

    def postprocess(self, response, headers=None):
        ids = response["outputs"][[o["name"] for o in response["outputs"]].index("movie_ids")]["data"][0]
        return {"recommendations": [{"movie_id": int(i), "title": self.titles.get(i, "?")}
                                   for i in ids.split(",")]}

if __name__ == "__main__":
    parser = model_server.parser
    parser.add_argument("--predictor_protocol", default="v2")
    args, _ = parser.parse_known_args()
    ModelServer().start([MovieTransformer(args.model_name, args.predictor_host, args.predictor_protocol)])
```

### 9.5 Critères d'acceptation

| Critère | Seuil ou preuve attendue |
| :--- | :--- |
| **Évaluation** | HitRate@10 et NDCG@10 supérieurs d'au moins 20% (relatif) à la baseline de popularité. |
| **Solution de repli** | Un `user_id` inconnu renvoie les films populaires sans erreur. |
| **Filtrage** | Aucun film déjà noté par l'utilisateur n'apparaît dans ses recommandations. |
| **Service** | `curl` sur le service renvoie 10 titres lisibles en moins de 300 ms (p95 sur 100 requêtes). |
| **Versionnage** | Changer l'alias champion puis relancer le déploiement met à jour le service sans modifier le code. |

---

## Annexe A. Grille d'évaluation commune

Chaque projet est évalué sur **100 points** avec la grille suivante.

| Domaine | Points | Éléments évalués |
| :--- | :-: | :--- |
| **Fonctionnement** | 25 | Pipeline exécutable de bout en bout par un tiers à partir du README ; échecs gérés proprement. |
| **Traçabilité MLflow** | 20 | Tags standard, paramètres, métriques, versions de données, signature, registre cohérent. |
| **Configuration Kubeflow** | 15 | Ressources, secrets, tolérances ou quotas, absence de valeurs en dur. |
| **Qualité scientifique** | 20 | Découpage correct (pas de fuite), métrique adaptée, baseline, analyse des erreurs. |
| **Qualité logicielle** | 10 | Tests unitaires, images versionnées, structure du dépôt, intégration continue. |
| **Documentation** | 10 | README, schéma du pipeline, justification des choix, limites connues. |

---

## Annexe B. Commandes de diagnostic fréquentes

```bash
# État d'un pipeline : pods de l'exécution
kubectl get pods -n equipe-ml -l pipeline/runid=<run_id>
kubectl logs -n equipe-ml <pod> -c main

# Katib : essais et statut
kubectl get experiment,trial -n equipe-ml
kubectl describe experiment <nom> -n equipe-ml

# PyTorchJob : état et journaux du maître
kubectl get pytorchjob -n equipe-ml
kubectl logs -n equipe-ml <job>-master-0

# Quotas et GPU
kubectl describe resourcequota -n equipe-ml
kubectl describe node <noeud-gpu> | grep -A8 Allocated

# KServe
kubectl get inferenceservice -n equipe-ml
kubectl describe inferenceservice <nom> -n equipe-ml
kubectl logs -n equipe-ml <pod-predicteur> -c kserve-container

# MLflow : santé du serveur
kubectl -n mlflow port-forward svc/mlflow 5000:5000 &
curl -s http://localhost:5000/health
```

### Problèmes fréquents

| Symptôme | Cause probable | Remède |
| :--- | :--- | :--- |
| Aucun nouveau run MLflow malgré un pipeline vert | Étape servie depuis le cache KFP | `set_caching_options(False)` sur les étapes qui journalisent |
| `MLFLOW_TRACKING_URI` introuvable dans un composant | Variable non injectée dans la tâche | `with_mlflow(task)` ou PodDefault avec le label correspondant |
| Essai Katib ou PyTorchJob qui ne se termine jamais | Sidecar Istio actif sur le pod | Annotation `sidecar.istio.io/inject: "false"` dans le gabarit de pod |
| Bus error pendant l'entraînement GPU | `/dev/shm` trop petit avec des DataLoader multi-processus | Monter un `emptyDir` en mémoire ou `num_workers=0` |
| Pod GPU en Pending | Quota atteint, tolérance manquante ou plus de GPU libre | `kubectl describe pod`, ajuster quota et tolérance |
| Artefacts non écrits dans MinIO | Mauvais point d'accès S3 ou identifiants | Utiliser `--serve-artifacts` côté serveur MLflow, vérifier `S3_ENDPOINT` |
| OOMKilled sur un gros fichier | Limite mémoire trop basse | Mesurer, augmenter la limite, lire par colonnes ou par blocs |
| Le champion est écrasé à chaque exécution | Absence de comparaison avant promotion | Passer par `promote_if_better` ou un gate explicite |