# AVANCEMENT COMPLET — Projet 4 « Détection de fraude bancaire » (Kubeflow + MLflow)

> **Dernière mise à jour** : 2026-12-01 · **Étapes terminées** : **1 à 8 (100 % complètes et validées)** · **Tests** : **97/97 tests verts** sous Windows (`pytest -q`) · **Pipeline cluster** : `p04-fraud-kqnmc` (**Succeeded**), modèle `p04-fraud-clf` v1 promu **`champion`**.
> **Ce fichier remplace** `etape_01_socle_commun.md`, `etape_02_donnees.md` et `decision_01_stockage_sans_aws.md` : il est **autosuffisant**. Il sera mis à jour à chaque étape (un seul fichier vivant).

---

## 0. Mode d'emploi pour un agent qui reprend le travail

1. Lire les sections 1 à 9 (≈ 10 min), puis le code (section 11).
2. **Méthode convenue avec l'utilisateur** : avancer **pas à pas**, **expliquer** chaque choix en français, **poser une question dès qu'une information manque** (une seule question par message de préférence), et **mettre à jour ce fichier à chaque avancement** avec tout le code et les informations critiques.
3. L'utilisateur est sur **Windows + PyCharm**, en **PowerShell** ; il copie lui-même les fichiers dans son dépôt. Les fichiers sont fournis sous forme de pièces jointes **et** (si besoin) de code à copier-coller. Il a eu du mal à repérer une pièce jointe : en cas de doute, donner le code en clair.
4. Toujours exécuter les tests avant de livrer (`python -m pytest -q`). Les tests ont déjà détecté 2 vrais bugs dans le code du cahier des charges.
5. Langue : **français**.

## 1. Projet et objectif

- **Cahier des charges** : `projets_kubeflow_et_mlflow.md` (fourni par l'utilisateur) — sections « 2. Socle technique commun » et « Projet 4 : Détection de fraude bancaire ».
- **Jeu de données** : ULB Credit Card Fraud Detection — 284 807 transactions sur 2 jours, **492 fraudes (0,172 %)**, colonnes `Time`, `V1`..`V28`, `Amount`, cible `Class` (Kaggle ou OpenML id 1597).
- **Pipeline cible (KFP v2 + MLflow 2.x)** :

| # | Composant | Rôle | Ressources |
| :-: | :--- | :--- | :--- |
| 1 | `ingest_validate` | Charge, vérifie 284 807 lignes / 492 fraudes, trie par `Time` | 2 CPU, 4 Go |
| 2 | `temporal_split` | 70 % passé → train, 15 % → validation, 15 % futur → test | 1 CPU, 2 Go |
| 3 | `train_strategy` ×2 | Stratégies `class_weight` et `smote` ; LightGBM ; PR-AUC de validation ; choix du seuil ; 1 run MLflow chacune | 4 CPU, 8 Go |
| 4 | `pick_and_register` | Retient la meilleure PR-AUC de validation, évalue sur test, enregistre le modèle **pyfunc avec seuil embarqué** | 1 CPU, 2 Go |
| 5 | `gate` (`dsl.If`) | Si `test_pr_auc` ≥ champion + 0,005 **et** ≥ 0,70 → alias `champion` ; sinon `challenger` / `rejected` (composant `mark_rejected` si sous le plancher) | 1 CPU |

- **Règles scientifiques non négociables** : métrique **PR-AUC** (jamais l'exactitude) ; découpage **chronologique** ; **SMOTE uniquement sur le train** ; seuil choisi sur la validation (précision ≥ 0,90, rappel maximal) et **versionné dans le modèle**.
- **Critères d'acceptation** (cahier §6 + annexe A, 100 points) : traçabilité MLflow (tags standard, paramètres, métriques, signature + `input_example`), configuration Kubeflow (ressources déclarées, pas de valeur en dur), qualité scientifique, tests unitaires + CI, README.

## 2. Tableau d'avancement

| Étape | Contenu | Statut |
| :-: | :--- | :-: |
| 1 | Socle commun `mlops_common` (`tracking.py`, `registry.py`, `kfp_utils.py`) + tests | ✅ validé sous Windows (10 tests) |
| 2 | Données `projects/p04_fraud/data.py` + tests (16) | ✅ **validé sur le vrai `creditcard.csv`** (284 807 lignes, 492 fraudes ; découpage 384/56/52 fraudes, aucune fuite temporelle) ; ⏳ `pytest` complet sous Windows non rapporté |
| D01 | Décision « stockage sans compte AWS » (suppression de `with_s3`) | ✅ code mis à jour |
| 3 | `model.py` (pyfunc `ThresholdedModel`), `training.py` (`pick_threshold`, `train`, `log_final`) + tests (18) | ✅ **validé sous Windows** (44 tests verts) |
| 4 | Composants KFP `projects/p04_fraud/components.py` (`ingest_validate`, `temporal_split`, `train_strategy`, `pick_and_register`, `gate`, `mark_rejected`) + tests (18) | ✅ validé sous Windows |
| 5 | Pipeline (`dsl.If` porte de validation), compilation, `run.py` + tests (25) | ✅ validé sous Windows (`KFP_COOKIE`, `mlflow-mlflow`, profil `standard`/`local` via `MLOPS_RESOURCE_PROFILE`) |
| 6 | Image `ml-base` (Dockerfile + requirements + `.dockerignore`) + tests (10) | ✅ validé sous Windows (tests + build Docker `mlops/ml-base:1.0`) |
| 7 | Manifests (`manifests/pvc-fraud-data.yaml`, `manifests/pod-data-loader.yaml`), dépôt du dataset, exécution sur le cluster | ✅ **validé sur le cluster** (KFP 2.17.0 port `8081` + MLflow 3.14.0 `--allowed-hosts`) : run `p04-run-02` / workflow `p04-fraud-kqnmc` **Succeeded**, `smote` retenu (`val_pr_auc=0.8524`, `test_pr_auc=0.7756`), `p04-fraud-clf` v1 **`champion`** |
| 8 | CI GitHub Actions (`.github/workflows/ci.yml`), `projects/p04_fraud/README.md`, `.gitignore` | ✅ **validé et livré** (97/97 tests verts, README + CI + `.gitignore` poussés sur GitHub `master`) |

## 3. Environnement : connu et inconnu

**Connu**
- Poste Windows, PyCharm, dépôt `project_mlops_cc` (environnement virtuel `.env`, réutilisé d'un autre projet `iris-mlop`). Les 10 tests de l'étape 1 passent chez l'utilisateur (un avertissement `SADeprecationWarning noload` venant de MLflow est **sans conséquence**).
- L'utilisateur dispose d'un **cluster Kubeflow + serveur MLflow + registre d'images**.
- Le **pod MLflow s'appelle `mlflow-mlflow`**.
- **Pas de compte AWS** et l'utilisateur **n'en créera pas** (voir décision S1).
- L'utilisateur a choisi le **projet 4** (pas le 3).
- Dossier de travail : `D:\cours 5e annee\MLOPS\pipeline\mlops_cc1` (environnement virtuel `mlops-env`). **`creditcard.csv` obtenu**, à la racine du dépôt ; **SHA-256 = `76274B691B16A6C49D3F159C883398E03CCD6D1EE12D9D8EE38F4B4B98551A89`** (= `dataset_version`). Source (Kaggle ou OpenML) non précisée.
- Validation réelle (2026-11-03) : `validate` OK ; découpage : train 199 364 lignes / 384 fraudes (`Time` 0 → 132 928), val 42 719 / 56 (132 929 → 151 327), test 42 724 / 52 (151 328 → 172 792).

**Inconnu — à obtenir avant les étapes 6-7**
- Namespace, **nom du Service** et **port** de MLflow → pour `MLFLOW_TRACKING_URI` (forme `http://<service>.<namespace>.svc.cluster.local:<port>`). Le défaut du code (`http://mlflow.mlflow.svc.cluster.local:5000`) est **très probablement faux** pour ce cluster.
- Arguments de démarrage du serveur MLflow (proxy d'artefacts `--serve-artifacts` actif ?), version du serveur.
- URL du **registre d'images** ; namespace du profil Kubeflow (défaut `equipe-ml`) ; version de Kubeflow/KFP ; méthode d'authentification du client KFP depuis le poste.
- StorageClass disponible (pour le PVC du dataset) ?

## 4. Actions en attente côté utilisateur

| # | Action | Pourquoi |
| :-: | :--- | :--- |
| U1 | ~~Créer `data.py` et `test_p04_data.py`~~ **fait** (fichiers reçus, identiques au code de la section 11). Reste à confirmer : `python -m pytest -q` → attendu **26 passed** avant l'étape 3 | Étape 2 |
| U2 | Remplacer `mlops_common/kfp_utils.py` et `tests/test_kfp_utils.py` par les versions de la section 11 (sans S3) | Décision S1 |
| U3 | `kubectl get pods,svc -A \| findstr mlflow` puis `kubectl describe pod -n <NAMESPACE> <POD>` ; coller les sorties (masquer les mots de passe) | URI MLflow + proxy d'artefacts |
| U4 | ~~Valider `creditcard.csv`~~ **fait** (voir section 3) | Valider les vraies données ; SHA-256 = `dataset_version` |
| U5 | Confirmer le nom `p04_fraud` (décision D1) — *de fait adopté : l'utilisateur a créé `projects/p04_fraud/`* | Cohérence |
| U6 | ~~Étape 3~~ **faite : 44 tests verts sous Windows.** Reste : ajouter `creditcard.csv` au `.gitignore` ; **`pip show mlflow`** et coller la version (voir section 7, piège « version de MLflow » — *question posée, sans réponse à ce jour*) | Étape 3 |
| U7 | Copier `projects/p04_fraud/components.py` et `tests/test_p04_components.py` (section 11) ; `pip install pyarrow` ; `python -m pytest -q` → attendu **62 passed** (44 + 18) | Étape 4 |

## 5. Décisions et écarts par rapport au cahier des charges

### 5.1 Socle commun (étape 1)

| # | Sujet | Décision | Raison |
| :-: | :--- | :--- | :--- |
| D1 | Numérotation | Le cahier titre « Projet 4 » mais son code utilise `p06_fraud` (ancienne numérotation). **Retenu : `p04_fraud`** (dossiers/imports) et `p04-fraud` (noms MLflow/KFP). | Cohérence avec la convention 2.2. ⚠️ *Non confirmé par l'utilisateur.* |
| D2 | `promote_if_better` | **Bug du cahier corrigé** : l'alias `rejected` était posé dans un `try/except: pass` ; si l'écriture échouait, le code continuait et pouvait faire d'un modèle **sous le plancher** le champion. L'exception remonte maintenant. | Sécurité du gate. |
| D3 | Alias champion absent | Le cahier avait un `except Exception` (masque pannes réseau/droits). On attrape `MlflowException` et on ne conclut « pas de champion » que si l'alias est absent. **Constat testé** : MLflow 2.22 renvoie `INVALID_PARAMETER_VALUE` (pas `RESOURCE_DOES_NOT_EXIST`) → détection par message (`alias` + `not found`). | Ne pas masquer de vraies erreurs. |
| D4 | Idempotence | Relancer le gate sur la version déjà champion renvoie `"champion"` (pas de rétrogradation en challenger). | Relances KFP. |
| D5 | `mark_rejected` | **Ajouté** dans `registry.py` (le pipeline du cahier l'appelle sans fournir son code). | Étape 4. |
| D6 | `kfp_utils.py` | Registre, version d'image, URI MLflow lus dans l'environnement ; ajout de `with_resources` (requests = limits). `submit_and_wait` **omis** (projets 2 et 3 seulement). | Critère 2.8. |
| D7 | Dépendances | `mlflow>=2.22.*` du cahier n'est **pas une syntaxe pip valide** → `mlflow>=2.22,<3`. Avec MLflow 2.22, épingler `sqlalchemy>=2.0,<2.1` (sinon `ImportError: FallbackAsyncAdaptedQueuePool`). | Constaté lors des tests. |
| D8 | Dockerfile du cahier | Pré-télécharge `california_housing` et `adult`, **inutiles** ici : à retirer à l'étape 6. | Image plus légère. |

### 5.2 Données (étape 2)

| # | Sujet | Décision | Raison |
| :-: | :--- | :--- | :--- |
| E1 | Fonctions pures | `data.py` ne dépend ni de KFP ni de MLflow. | Testable en local, réutilisable dans les composants. |
| E2 | Frontières sans égalités | `Time` est en secondes entières (beaucoup d'égalités). `temporal_split` recule chaque frontière au début du groupe de même `Time` → `max(train) < min(val)` et `max(val) < min(test)` (strict). Proportions donc approximatives (≈ 70/15/15). | Aucune fuite temporelle. |
| E3 | Tri stable | `kind="stable"`. | Reproductibilité. |
| E4 | Garde-fou PR-AUC | `ValueError` si un jeu est vide ou a < `min_positives` (1) fraude. | La PR-AUC n'est pas définie sans positif. |
| E5 | Validation | `validate` liste **tous** les problèmes en une erreur ; attendus paramétrables (défaut 284 807 / 492). | Diagnostic rapide, tests sur petits jeux. |
| E6 | Cible | `load_csv` convertit `Class` en `int8` (OpenML peut la livrer en texte). | Robustesse. |
| E7 | Pas de pandera | Contrôles en pandas simple. | Moins de dépendances, messages en français. |
| E8 | Frontières | `int(n*0.70)` et `int(n*0.85)` sur le jeu trié, puis ajustement E2. | Déterministe. |

### 5.3 Stockage sans AWS (décision S1)

**Contrainte** : l'utilisateur n'a pas de compte AWS et n'en créera pas ; il a demandé une autre solution ou un autre projet (sauf le 3).

**Analyse** : le cahier parle de « S3 » mais prévoit **MinIO** (stockage compatible S3 **auto-hébergé dans le cluster**, gratuit). Les noms `AWS_ACCESS_KEY_ID` sont une simple convention du protocole. Changer de projet ne sert à rien (les 7 projets partagent le même socle) et le projet 4 n'a aucune dépendance AWS.

| Besoin | Solution retenue | Identifiants à gérer |
| :--- | :--- | :--- |
| Artefacts MLflow (modèle, figures) | **Proxy du serveur MLflow** (`mlflow-artifacts:/`, `--serve-artifacts`) : le client envoie les fichiers au serveur MLflow. *(à vérifier : action U3)* | Aucun |
| Données entre étapes KFP | Stockage interne de Kubeflow Pipelines (MinIO ou SeaweedFS selon la version), géré par la plateforme. | Aucun |
| `creditcard.csv` (≈ 144 Mo) | **Option A (défaut)** : volume **PVC** monté (`kfp.kubernetes.mount_pvc`) uniquement dans `ingest_validate` ; fichier déposé une fois (Notebook Kubeflow ou `kubectl cp`). **Option B (repli)** : fichier copié dans l'image `ml-base`. Option C écartée : téléchargement à l'exécution (dépend d'Internet). | Aucun |

Conséquences : `with_s3`, `S3_ENDPOINT`, `DATASETS_SECRET` **supprimés** de `kfp_utils.py` ; le Secret `datasets-s3` du cahier (§2.6) est **à ne pas créer** ; le choix A/B sera tranché aux étapes 6-7 selon le cluster.

**Interprétation de la vérification U3** (arguments du serveur MLflow) :
- `--default-artifact-root mlflow-artifacts:/` (ou `--serve-artifacts` avec destination interne) → proxy actif, rien à faire.
- `--default-artifact-root s3://...` sans proxy → les pods auraient besoin d'identifiants du stockage **du cluster** (MinIO, pas AWS), ou demander à l'administrateur d'activer le proxy.
- Artefacts sur un volume local du pod → fonctionne via proxy ; vérifier la persistance (PVC).

### 5.4 Entraînement et modèle (étape 3)

| # | Sujet | Décision | Raison |
| :-: | :--- | :--- | :--- |
| T1 | Variable `Time` | **Conservée** dans les variables d'entraînement (choix de l'utilisateur, 2026-11-03, conforme au cahier). `training.xy(df, features=FEATURES)` permet de changer plus tard. | Question de la section 7 tranchée. Point à rappeler dans le README : en val/test, `Time` sort de la plage vue à l'entraînement. |
| T2 | `pick_threshold` | Renvoie **`(seuil, contrainte_respectée)`** et émet un `UserWarning` si la précision demandée est inatteignable (repli 0.5). Le cahier renvoyait 0.5 **en silence**. Lève `ValueError` s'il n'y a aucune fraude en validation. Le drapeau est journalisé (`threshold_constraint_met`). | Un seuil de repli ne doit pas passer pour un seuil optimisé. |
| T3 | **Bug LightGBM du cahier** | `subsample=0.8` était **sans effet** sans `subsample_freq` ; ajout de `subsample_freq=1` (vérifié : prédictions identiques à l'absence de bagging sans ce paramètre). | Le bagging prévu n'était pas appliqué. |
| T4 | **Bug de portabilité du cahier** | `ThresholdedModel` est sérialisé par référence : sans `code_paths`, recharger le modèle hors du dépôt échoue (`ModuleNotFoundError: projects`). `log_final` passe `code_paths=[dossier projects/]`. Testé en sous-processus sans le dépôt. | Un modèle servi ailleurs doit se recharger seul. |
| T5 | Fichier temporaire | `/tmp/model.joblib` (cahier) remplacé par `tempfile.TemporaryDirectory()`. | `/tmp` n'existe pas sous Windows. |
| T6 | Signature | `infer_signature(entrée, sortie)` explicite, la sortie venant de `ThresholdedModel.to_frame` (une seule définition du format). `is_fraud` en `int64` explicite. | Critère de traçabilité ; `astype(int)` dépend de l'OS. |
| T7 | `pip_requirements` | Versions **épinglées** (`mlflow`, `lightgbm`, `scikit-learn`, `pandas`, `numpy`, `joblib`) lues dans l'environnement d'entraînement. | Reproductibilité du modèle enregistré. |
| T8 | Journalisation | Paramètres : `strategy`, `min_precision`, `threshold`, `threshold_constraint_met`, `n_features`, `fit_rows`, `fit_frauds`, `smote_sampling_strategy` (smote), hyperparamètres LightGBM. Métriques : `val_pr_auc`, `val_precision`, `val_recall` ; puis `test_pr_auc`, `test_precision`, `test_recall`. Figures : `val_pr_curve.png`, `test_pr_curve.png` (le cahier cite « figures »). | Traçabilité (critère §6 / annexe A). |
| T9 | Run MLflow actif | `train` et `log_final` **lèvent `RuntimeError` hors run actif** (sinon MLflow en crée un silencieusement). | Éviter des runs fantômes. |
| T10 | Lien modèle ↔ run | `log_final` doit être appelée **dans le run de la stratégie retenue** (le rouvrir avec `mlflow.start_run(run_id=...)`) : la version enregistrée et `test_pr_auc` sont ainsi sur le même run, que `registry.promote_if_better` retrouve. Testé. | Le gate lit `test_pr_auc` sur le run de la version. |
| T11 | Paramétrage | `n_jobs` (défaut 4 = ressources déclarées), `smote_ratio` (0.1), `params_override` (tests rapides ; journalisé). `verbose=-1`. | Pas de valeur en dur ; tests rapides. |

**Mesure de dimensionnement** (jeu synthétique de taille réelle, 600 arbres, 1 cœur) : 16 s (`class_weight`) et 21 s (`smote`) ; pic mémoire ≈ 0,8 Go (ressources déclarées : 4 CPU / 8 Go).

### 5.5 Composants KFP (étape 4)

| # | Sujet | Décision | Raison |
| :-: | :--- | :--- | :--- |
| K1 | Échange des jeux | **Parquet** entre composants (`pyarrow` requis, y compris dans l'image `ml-base`). Choix de l'agent, la question n'ayant pas reçu de réponse. | Types conservés (`Class` en `int8`, `Time` en float), lecture rapide. |
| K2 | Pas de fuite par construction | `train_strategy` ne reçoit **pas** le jeu de test (test automatique sur sa signature). Seul `pick_and_register` le reçoit. | Le test ne peut servir ni à entraîner ni à choisir le seuil. |
| K3 | Sorties de `train_strategy` | Un JSON `result` = `{strategy, run_id, val_pr_auc, threshold, threshold_met}` + artefact `Model` (joblib LightGBM). Le run MLflow est **terminé** à la fin du composant. | Passage compact au composant suivant (`a.outputs["result"]`). |
| K4 | `pick_and_register` | Choisit la meilleure `val_pr_auc` (à égalité : la première, `class_weight`) ; **rouvre le run retenu** (T10) ; évalue sur le test **une seule fois** ; tags `selected=true/false` sur les deux runs. Le run perdant n'a jamais de `test_pr_auc`. | Honnêteté de la comparaison ; le gate trouve la métrique sur le run de la version. |
| K5 | `above_floor` | Chaîne `"true"`/`"false"` (`test_pr_auc >= floor`, cohérent avec `promote_if_better` qui rejette si `< floor`). | Condition `dsl.If` du pipeline. |
| K6 | `gate` / `mark_rejected` | Appellent `tracking.init(experiment, project)` : sans `MLFLOW_TRACKING_URI`, `RuntimeError` (sinon MLflow écrirait **en silence** dans `./mlruns`). D'où les paramètres `experiment` et `project`. | Sécurité du gate ; test dédié. |
| K7 | `ingest_validate` | Lit un chemin **local** (`csv_path`) : volume monté ou fichier de l'image, décision repoussée aux étapes 5-7. Renvoie `dataset_sha256`, `rows`, `frauds`. | Le composant ne dépend pas du mode de livraison du CSV. |
| K8 | Résumé du découpage | `temporal_split` renvoie `splits_summary` (JSON) ; `train_strategy` le journalise (`splits_summary.json`). | Traçabilité des tailles et des fraudes par jeu. |
| K9 | Imports | Tous **dans le corps** des fonctions (KFP n'embarque que le source de la fonction) ; seul `NamedTuple` est importé au niveau module (annotations). | Exigence des composants « légers ». |
| K10 | Tests | `composant.python_func(...)` en processus (sans cluster) + compilation de chaque composant. **Vérification supplémentaire (hors suite, côté agent)** : chaîne complète exécutée avec `kfp.local.SubprocessRunner` dans un pipeline local, qui lance le **code source généré** par KFP (smote retenu 0,864 vs 0,863 en validation, test 0,949 sur synthétique, champion posé). Non incluse dans la suite : non vérifiée sous Windows. | `python_func` seul ne détecterait pas un import oublié. |

## 6. Contrats d'interface (à respecter dans les étapes suivantes)

| Élément | Valeur / signature |
| :--- | :--- |
| Expérience MLflow | `equipe-ml/p04-fraud` |
| Modèle enregistré | `p04-fraud-clf` |
| Métrique du gate | `test_pr_auc` ; `min_delta=0.005` ; `floor=0.70` |
| Alias | `champion`, `challenger`, `rejected` |
| Tags standard | `project`, `kfp_run_id`, `dataset_name`, `dataset_version`, `git_sha`, `image` (valeurs vides retirées) |
| `tracking.init(experiment, project, kfp_run_id="", dataset_name="", dataset_version="", extra_tags=None) -> dict` | Configure MLflow, renvoie les tags. `RuntimeError` si `MLFLOW_TRACKING_URI` absent. |
| `tracking.sha256_file(path) -> str` | Empreinte du fichier de données. |
| `registry.promote_if_better(model_name, run_id, metric, higher_is_better=True, min_delta=0.0, floor=None) -> "champion"\|"challenger"\|"rejected"` | Compare au champion actuel. |
| `registry.mark_rejected(model_name, run_id) -> "rejected"` | Pose l'alias `rejected`. |
| `kfp_utils.cpu_component` | Décorateur ; image `{REGISTRY}/ml-base:{IMAGE_VERSION}`, `install_kfp_package=False`. |
| `kfp_utils.with_mlflow(task)` | Injecte `MLFLOW_TRACKING_URI` + désactive le cache. |
| `kfp_utils.with_resources(task, cpu, memory)` | requests = limits (ex. `"4"`, `"8G"`). |
| Variables d'environnement | `MLOPS_REGISTRY` (déf. `registry.example.com/mlops`), `MLOPS_IMAGE_VERSION` (déf. `1.0`), `MLFLOW_TRACKING_URI`, `GIT_SHA`, `IMAGE_TAG`. |
| `data.load_csv(path, storage_options=None) -> DataFrame` | Chemin **local** (PVC monté ou fichier dans l'image). |
| `data.validate(df, expected_rows=284807, expected_frauds=492) -> dict` | `{"rows","frauds","fraud_rate"}` ou `ValueError`. |
| `data.sort_by_time(df)` | Tri stable, index réinitialisé. |
| `data.temporal_split(df, train_frac=0.70, val_frac=0.15, min_positives=1) -> (train, val, test)` | Trie en interne ; index réinitialisés. |
| `data.summarize_splits(train, val, test) -> dict` | Par jeu : `rows`, `frauds`, `fraud_rate`, `time_min`, `time_max` (à journaliser dans MLflow). |
| `model.ThresholdedModel(threshold)` | pyfunc ; sortie DataFrame `fraud_proba` (float64), `is_fraud` (int64, `proba >= seuil`). `ThresholdedModel.to_frame(proba, threshold)` (statique). `ValueError` si seuil hors [0, 1]. |
| `training.STRATEGIES` | `("class_weight", "smote")` |
| `training.xy(df, features=FEATURES) -> (X, y)` | Garde `Time` (T1). |
| `training.pick_threshold(y_val, proba, min_precision=0.90) -> (float, bool)` | Voir T2. |
| `training.train(strategy, X_tr, y_tr, X_va, y_va, min_precision=0.90, n_jobs=4, smote_ratio=0.1, params_override=None) -> TrainResult` | `TrainResult(model, threshold, val_pr_auc, threshold_met)` ; journalise dans le run actif. |
| `training.log_final(model, thr, X_te, y_te, model_name) -> float` | Renvoie `test_pr_auc` ; enregistre le modèle pyfunc (voir T10). |
| `training.pr_curve_figure(y, proba, threshold, title)` | Figure matplotlib (sans pyplot). |
| `components.ingest_validate(csv_path, expected_rows, expected_frauds, dataset: Output[Dataset]) -> (dataset_sha256, rows, frauds)` | Parquet trié par `Time`. |
| `components.temporal_split(dataset: Input[Dataset], train, val, test: Output[Dataset], train_frac=0.70, val_frac=0.15) -> (splits_summary)` | JSON. |
| `components.train_strategy(strategy, train, val: Input[Dataset], model_out: Output[Model], experiment, project, splits_summary, kfp_run_id="", dataset_name="", dataset_version="", min_precision=0.90, n_jobs=4) -> (result)` | `result` = JSON (K3). Run nommé d'après la stratégie, tag `strategy`. |
| `components.pick_and_register(result_a, result_b, model_a, model_b: Input[Model], test: Input[Dataset], experiment, project, model_name, floor=0.70) -> (run_id, test_pr_auc, above_floor, strategy)` | Voir K4/K5. |
| `components.gate(run_id, model_name, experiment, project, min_delta=0.005, floor=0.70) -> str` | Alias attribué. |
| `components.mark_rejected(run_id, model_name, experiment, project) -> str` | `"rejected"`. |
| Constantes `data` | `FEATURES` (30 colonnes : `Time`, `V1..V28`, `Amount`), `TARGET="Class"`, `TIME="Time"`. |

## 7. Pièges connus

- Un pipeline vert sans nouveau run MLflow = étape servie par le **cache KFP** → toujours `with_mlflow(task)`.
- `mlops_common` et `projects` doivent être **dans l'image** (`PYTHONPATH=/opt/mlops`) : tout changement exige de reconstruire/re-tagger `ml-base`.
- `registry` n'a été testé que sur un MLflow SQLite local ; le comportement du serveur distant (version inconnue) est à vérifier à l'étape 7.
- Tests de l'agent exécutés sous Linux/Python 3.12 (`mlflow 2.22.5`, `kfp 2.18.0`, `kfp-kubernetes 2.18.0`, `SQLAlchemy 2.0.55`) ; sous Windows seul l'étape 1 est confirmée.
- Les URI SQLite des tests utilisent `tmp_path.as_posix()` (compatibilité Windows).
- Tests sur **données synthétiques** : le vrai jeu est inaccessible depuis l'environnement de l'agent (Kaggle/OpenML bloqués) ; la répartition réelle des fraudes entre train/val/test reste à vérifier (U4).
- **`Time` conservé** (T1, choix de l'utilisateur) : en val/test, `Time` prend des valeurs jamais vues à l'entraînement ; LightGBM les traite comme « au-delà de la dernière coupure » (peu informatif, sans gravité). À mentionner dans le README.
- **Peu de fraudes en validation/test (56 et 52)** : la PR-AUC est bruitée ; l'écart de 0,005 du gate est probablement dans le bruit statistique. À signaler dans le README (étape 8).
- **Contrainte de précision « trivialement » respectée** : avec peu de fraudes, un seuil très haut peut atteindre 90 % de précision en ne détectant que quelques cas (rappel minuscule). `threshold_constraint_met = True` ne garantit donc pas un rappel utile : regarder `val_recall` / `test_recall` dans MLflow.
- **Variables du pod** : `tracking.init` lit `GIT_SHA` et `IMAGE_TAG` ; sans elles les tags valent `unknown`. À fournir par l'image (étape 6) ou par `set_env_variable` (étape 5). `kfp_run_id` doit être passé par le pipeline (`dsl.PIPELINE_JOB_ID_PLACEHOLDER`, étape 5).
- **`kfp.local`** : un composant ne peut pas recevoir l'artefact d'un autre appel direct (« Input artifacts are not supported ») : il faut un `@dsl.pipeline` ; les pipelines locaux ne gèrent pas `dsl.If` (à vérifier à l'étape 5 ; sinon compiler seulement).
- **Ne pas committer `creditcard.csv`** (≈ 144 Mo) : l'ajouter au `.gitignore`.
- **Version de MLflow chez l'utilisateur probablement ≥ 3.0** : ses journaux affichent `artifact_path is deprecated. Please use name instead` (message de MLflow 3.x), alors que le socle est épinglé `mlflow>=2.22,<3` (D7) et testé côté agent en 2.22.5. Les 43 autres tests passent quand même. **Risque réel à l'étape 7** : un client MLflow 3.x face à un serveur 2.x peut échouer (nouvelles API de « logged models »). À trancher : aligner le poste sur `mlflow>=2.22,<3`, ou s'aligner sur la version du serveur (action U3). Version du serveur toujours inconnue.
- Sous Windows, MLflow **télécharge** le modèle `runs:/…` dans un dossier temporaire au chargement (chemins parfois en notation courte `LEUKEF~1`) : ne jamais tester un chemin absolu d'artefact, seulement sa fin.
- Tests de l'étape 3 : `pip` doit installer `lightgbm`, `imbalanced-learn`, `scikit-learn`, `matplotlib`, `joblib` (versions testées côté agent : lightgbm 4.7.0, imbalanced-learn 0.14.2, scikit-learn 1.8.0, matplotlib 3.10.8, pandas 2.3.3, numpy 2.4.4).

## 8. Installation et tests

```bash
pip install "mlflow>=2.22,<3" "kfp>=2.7,<3" kfp-kubernetes "sqlalchemy>=2.0,<2.1" pytest
pip install lightgbm imbalanced-learn scikit-learn matplotlib joblib pyarrow
python -m pytest -q        # attendu : 62 passed (26 + 18 de l'étape 3 + 18 de l'étape 4)
```

## 9. Prochaine étape — Étape 5 (pipeline)

Créer `projects/p04_fraud/pipeline.py` (+ tests de compilation) et `run.py` :
- Pipeline `p04-fraud` : paramètres `experiment` (déf. `equipe-ml/p04-fraud`), `model_name` (`p04-fraud-clf`), `csv_path`, `expected_rows`/`expected_frauds` (284 807 / 492), `floor` (0.70), `min_delta` (0.005), `min_precision` (0.90).
- Enchaînement : `ingest_validate` → `temporal_split` → `train_strategy` ×2 (`class_weight`, `smote`) → `pick_and_register` → `dsl.If(above_floor == "true")` : `gate` ; `dsl.If(above_floor == "false")` : `mark_rejected`.
- Sur **chaque** tâche : `with_mlflow` ; `with_resources` selon le tableau section 1 (2 CPU/4 Go ; 1/2 ; 4/8 ×2 ; 1/2 ; 1) ; `kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER` ; `dataset_version` = `dataset_sha256`.
- `run.py` : soumission au cluster (`kfp.Client`) — dépend de l'URL/authentification KFP (inconnues).
- Mode de livraison du CSV (PVC `kfp.kubernetes.mount_pvc` ou fichier dans l'image) à fixer ici ou à l'étape 7 : dépend de U3 et de la StorageClass.
- À tester : compilation du pipeline complet ; présence des deux `dsl.If` ; ressources déclarées sur tous les composants ; aucun secret S3 (décision S1).

**À demander à l'utilisateur** : `pip show mlflow` (U6, toujours en attente) ; URL du Kubeflow Pipelines et mode d'authentification depuis le poste.
Ordre ensuite : image (6) → cluster (7) → CI/README (8).

---

## 10. Arborescence

```text
project_mlops_cc/
├── .github/workflows/        # vide (étape 8)
├── docs/                     # AVANCEMENT_COMPLET.md (ce fichier)
├── images/ml-base/           # vide (étape 6)
├── images/ml-torch/          # inutile pour le projet 4 (pas de GPU)
├── manifests/                # vide (étape 7)
├── mlops_common/             # __init__.py, tracking.py, registry.py, kfp_utils.py
├── projects/
│   ├── __init__.py
│   └── p04_fraud/            # __init__.py, data.py, model.py, training.py, components.py   (pipeline.py, run.py : à venir)
├── tests/                    # __init__.py, test_tracking.py, test_registry.py, test_kfp_utils.py, test_p04_data.py, test_p04_training.py, test_p04_components.py
├── creditcard.csv            # NON versionné (.gitignore) — SHA-256 en section 3
└── pytest.ini
```
Fichiers `__init__.py` : **vides** (`mlops_common/`, `tests/`, `projects/`, `projects/p04_fraud/`).

---

## 11. Code complet (versions à jour, testées)

### `pytest.ini`
```ini
[pytest]
pythonpath = .
testpaths = tests
```

### `mlops_common/tracking.py`
```python
# mlops_common/tracking.py
"""Initialisation MLflow et tags standard (convention 2.2 du cahier des charges)."""
import hashlib
import os

import mlflow


def init(experiment, project, kfp_run_id="", dataset_name="",
         dataset_version="", extra_tags=None):
    """Configure MLflow et renvoie les tags standard à passer à start_run(tags=...).

    Les tags dont la valeur est vide sont retirés (ex. kfp_run_id en local).
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI n'est pas défini. Dans un pipeline KFP, "
            "appliquer with_mlflow(task) ; en local, exporter la variable.")
    mlflow.set_tracking_uri(uri)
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
    """Empreinte SHA-256 d'un fichier (lecture par blocs, mémoire constante)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
```

### `mlops_common/registry.py`
```python
# mlops_common/registry.py
"""Promotion de modèles par alias (champion / challenger / rejected)."""
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


def _version_of_run(client, model_name, run_id):
    for v in client.search_model_versions(f"name='{model_name}'"):
        if v.run_id == run_id:
            return v
    raise ValueError(
        f"Aucune version du modèle '{model_name}' n'est issue du run {run_id}.")


def _current_champion(client, model_name):
    """Renvoie la version champion, ou None s'il n'y en a pas encore."""
    try:
        return client.get_model_version_by_alias(model_name, "champion")
    except MlflowException as e:
        msg = str(e).lower()
        # MLflow 2.22 renvoie INVALID_PARAMETER_VALUE (et non RESOURCE_DOES_NOT_EXIST)
        # pour un alias absent : on se fie donc au message, pas au code d'erreur.
        if e.error_code == "RESOURCE_DOES_NOT_EXIST" or ("alias" in msg and "not found" in msg):
            return None  # l'alias n'existe pas encore
        raise  # vraie erreur (réseau, droits...) : ne pas la masquer


def mark_rejected(model_name, run_id):
    """Pose l'alias 'rejected' sur la version issue de run_id."""
    c = MlflowClient()
    mv = _version_of_run(c, model_name, run_id)
    c.set_registered_model_alias(model_name, "rejected", mv.version)
    c.set_model_version_tag(model_name, mv.version, "validated_by", "kfp-pipeline")
    return "rejected"


def promote_if_better(model_name, run_id, metric, higher_is_better=True,
                      min_delta=0.0, floor=None):
    """Attribue l'alias champion/challenger/rejected à la version issue de run_id.

    - sous le plancher (floor)            -> 'rejected'
    - aucun champion, ou meilleur d'au
      moins min_delta que le champion     -> 'champion'
    - sinon                               -> 'challenger'
    """
    c = MlflowClient()
    mv = _version_of_run(c, model_name, run_id)
    new = c.get_run(run_id).data.metrics[metric]

    if floor is not None and ((new < floor) if higher_is_better else (new > floor)):
        return mark_rejected(model_name, run_id)

    champ = _current_champion(c, model_name)
    if champ is None:
        better = True  # aucun champion pour l'instant
    elif str(champ.version) == str(mv.version):
        return "champion"  # relance du gate sur le champion actuel : rien à faire
    else:
        old = c.get_run(champ.run_id).data.metrics[metric]
        better = (new - old >= min_delta) if higher_is_better else (old - new >= min_delta)

    alias = "champion" if better else "challenger"
    c.set_registered_model_alias(model_name, alias, mv.version)
    c.set_model_version_tag(model_name, mv.version, "validated_by", "kfp-pipeline")
    return alias
```

### `mlops_common/kfp_utils.py`
```python
# mlops_common/kfp_utils.py
"""Décorateurs de composants KFP et helpers de configuration de tâches."""
import os
from functools import partial

from kfp import dsl

# Valeurs lues dans l'environnement du poste qui COMPILE le pipeline
# (pas de valeur en dur : critère 2.8). Les valeurs par défaut sont celles du cahier des charges.
REGISTRY = os.environ.get("MLOPS_REGISTRY", "registry.example.com/mlops")
IMAGE_VERSION = os.environ.get("MLOPS_IMAGE_VERSION", "1.0")
MLFLOW_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", "http://mlflow.mlflow.svc.cluster.local:5000")

cpu_component = partial(
    dsl.component, base_image=f"{REGISTRY}/ml-base:{IMAGE_VERSION}",
    install_kfp_package=False)
gpu_component = partial(
    dsl.component, base_image=f"{REGISTRY}/ml-torch:{IMAGE_VERSION}",
    install_kfp_package=False)


def with_mlflow(task):
    """Injecte l'adresse MLflow dans une tâche et désactive son cache."""
    task.set_env_variable("MLFLOW_TRACKING_URI", MLFLOW_URI)
    task.set_caching_options(False)
    return task


def with_resources(task, cpu, memory):
    """Fixe requests = limits (CPU et mémoire) : chaque composant doit les déclarer (2.8).

    cpu : "2" ou "500m" ; memory : "4G", "512M", "2Gi"...
    """
    task.set_cpu_request(cpu).set_cpu_limit(cpu)
    task.set_memory_request(memory).set_memory_limit(memory)
    return task
```

### `projects/p04_fraud/data.py`
```python
# projects/p04_fraud/data.py
"""Chargement, validation et découpage temporel du jeu ULB Credit Card Fraud.

Fonctions pures (pas de dépendance à KFP ni à MLflow) : elles sont testables
localement et réutilisées telles quelles dans les composants KFP (étape 4).
"""
import argparse
import json

import numpy as np
import pandas as pd

TARGET = "Class"
TIME = "Time"
FEATURES = [TIME] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492


def load_csv(path, storage_options=None):
    """Lit le CSV (chemin local ou s3://...). La cible est convertie en entier :
    selon la source (Kaggle / OpenML), `Class` peut arriver sous forme de texte."""
    df = pd.read_csv(path, storage_options=storage_options)
    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype("int8")
    return df


def validate(df, expected_rows=EXPECTED_ROWS, expected_frauds=EXPECTED_FRAUDS):
    """Vérifie la conformité du jeu de données ; lève ValueError listant TOUS les problèmes."""
    needed = FEATURES + [TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    problems = []
    if len(df) != expected_rows:
        problems.append(f"{len(df)} lignes au lieu de {expected_rows}")
    bad_labels = sorted(set(df[TARGET].unique()) - {0, 1})
    if bad_labels:
        problems.append(f"valeurs de {TARGET} invalides : {bad_labels}")
    n_null = int(df[needed].isna().sum().sum())
    if n_null:
        problems.append(f"{n_null} valeurs manquantes")
    elif not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        problems.append("valeurs infinies dans les variables")
    frauds = int((df[TARGET] == 1).sum())
    if frauds != expected_frauds:
        problems.append(f"{frauds} fraudes au lieu de {expected_frauds}")
    if problems:
        raise ValueError("Validation échouée : " + " ; ".join(problems))
    return {"rows": len(df), "frauds": frauds, "fraud_rate": frauds / len(df)}


def sort_by_time(df):
    """Tri chronologique STABLE (l'ordre initial est conservé à temps égal)."""
    return df.sort_values(TIME, kind="stable").reset_index(drop=True)


def _tie_safe_boundary(times, idx):
    """Recule la frontière au début du groupe de transactions de même `Time`,
    pour qu'aucune seconde ne soit partagée entre deux jeux (pas de fuite)."""
    if idx <= 0 or idx >= len(times):
        return idx
    return int(np.searchsorted(times, times[idx], side="left"))


def temporal_split(df, train_frac=0.70, val_frac=0.15, min_positives=1):
    """Découpe chronologique : le passé entraîne, puis valide, puis teste sur le futur.

    Aucun mélange. Les frontières sont ajustées pour ne pas couper un groupe de
    transactions simultanées. Lève ValueError si un jeu est vide ou contient moins
    de `min_positives` fraudes (la PR-AUC n'y serait pas définie).
    """
    if not (train_frac > 0 and val_frac > 0 and train_frac + val_frac < 1):
        raise ValueError("Il faut train_frac > 0, val_frac > 0 et train_frac + val_frac < 1")
    df = sort_by_time(df)
    times = df[TIME].to_numpy()
    n = len(df)
    i1 = _tie_safe_boundary(times, int(n * train_frac))
    i2 = _tie_safe_boundary(times, int(n * (train_frac + val_frac)))
    parts = {"train": df.iloc[:i1], "val": df.iloc[i1:i2], "test": df.iloc[i2:]}
    for name, part in parts.items():
        if len(part) == 0:
            raise ValueError(f"Le jeu '{name}' est vide")
        pos = int((part[TARGET] == 1).sum())
        if pos < min_positives:
            raise ValueError(f"Le jeu '{name}' contient {pos} fraude(s) (minimum {min_positives})")
    return tuple(p.reset_index(drop=True) for p in parts.values())


def summarize_splits(train, val, test):
    """Résumé (tailles, fraudes, bornes de Time) à journaliser dans MLflow."""
    out = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        out[name] = {
            "rows": len(part),
            "frauds": int((part[TARGET] == 1).sum()),
            "fraud_rate": float((part[TARGET] == 1).mean()),
            "time_min": float(part[TIME].min()),
            "time_max": float(part[TIME].max()),
        }
    return out


if __name__ == "__main__":
    # Contrôle du VRAI fichier : python -m projects.p04_fraud.data creditcard.csv
    ap = argparse.ArgumentParser(description="Valide creditcard.csv et affiche le découpage temporel")
    ap.add_argument("csv_path")
    args = ap.parse_args()
    data = load_csv(args.csv_path)
    print("Validation :", json.dumps(validate(data)))
    print("Découpage  :", json.dumps(summarize_splits(*temporal_split(data)), indent=2))
```

### `tests/test_tracking.py`
```python
# tests/test_tracking.py
import pytest
from mlops_common import tracking


def test_init_requires_tracking_uri(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"):
        tracking.init("equipe-ml/p04-fraud", "p04-fraud")


def test_init_returns_standard_tags_without_empty_values(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path.as_posix()}/mlflow.db")
    monkeypatch.setenv("GIT_SHA", "abc123")
    monkeypatch.delenv("IMAGE_TAG", raising=False)
    tags = tracking.init("equipe-ml/p04-fraud", "p04-fraud",
                         dataset_name="creditcard-fraud", dataset_version="2026-10")
    assert tags["project"] == "p04-fraud"
    assert tags["git_sha"] == "abc123"
    assert tags["dataset_version"] == "2026-10"
    assert "kfp_run_id" not in tags  # vide -> retiré


def test_sha256_file(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert tracking.sha256_file(str(f)) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
```

### `tests/test_registry.py`
```python
# tests/test_registry.py
"""Teste la promotion par alias contre un vrai serveur MLflow local (SQLite)."""
import mlflow
import pytest
from mlflow import MlflowClient

from mlops_common.registry import promote_if_better, mark_rejected

MODEL = "p04-fraud-clf"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path.as_posix()}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("test")
    c = MlflowClient()
    c.create_registered_model(MODEL)
    return c


def _register(client, metric_value):
    """Crée un run avec test_pr_auc et une version de modèle liée à ce run."""
    with mlflow.start_run() as run:
        mlflow.log_metric("test_pr_auc", metric_value)
    client.create_model_version(MODEL, source=f"runs:/{run.info.run_id}/model",
                                run_id=run.info.run_id)
    return run.info.run_id


def _alias_version(client, alias):
    return str(client.get_model_version_by_alias(MODEL, alias).version)


def test_first_model_above_floor_becomes_champion(client):
    r1 = _register(client, 0.80)
    assert promote_if_better(MODEL, r1, "test_pr_auc", min_delta=0.005, floor=0.70) == "champion"
    assert _alias_version(client, "champion") == "1"


def test_below_floor_is_rejected_and_never_champion(client):
    r1 = _register(client, 0.60)
    assert promote_if_better(MODEL, r1, "test_pr_auc", min_delta=0.005, floor=0.70) == "rejected"
    assert _alias_version(client, "rejected") == "1"
    with pytest.raises(Exception):
        client.get_model_version_by_alias(MODEL, "champion")


def test_better_by_delta_replaces_champion(client):
    r1 = _register(client, 0.80)
    promote_if_better(MODEL, r1, "test_pr_auc", min_delta=0.005, floor=0.70)
    r2 = _register(client, 0.82)
    assert promote_if_better(MODEL, r2, "test_pr_auc", min_delta=0.005, floor=0.70) == "champion"
    assert _alias_version(client, "champion") == "2"


def test_not_better_enough_becomes_challenger(client):
    r1 = _register(client, 0.80)
    promote_if_better(MODEL, r1, "test_pr_auc", min_delta=0.005, floor=0.70)
    r2 = _register(client, 0.802)  # +0.002 < min_delta 0.005
    assert promote_if_better(MODEL, r2, "test_pr_auc", min_delta=0.005, floor=0.70) == "challenger"
    assert _alias_version(client, "champion") == "1"
    assert _alias_version(client, "challenger") == "2"


def test_rerun_on_current_champion_is_idempotent(client):
    r1 = _register(client, 0.80)
    promote_if_better(MODEL, r1, "test_pr_auc", floor=0.70)
    assert promote_if_better(MODEL, r1, "test_pr_auc", min_delta=0.005, floor=0.70) == "champion"


def test_unknown_run_raises_clear_error(client):
    with pytest.raises(ValueError, match="Aucune version"):
        mark_rejected(MODEL, "inexistant")
```

### `tests/test_kfp_utils.py`
```python
# tests/test_kfp_utils.py
"""Vérifie que les helpers produisent un pipeline KFP compilable (sans cluster)."""
from kfp import dsl, compiler

from mlops_common.kfp_utils import cpu_component, with_mlflow, with_resources


@cpu_component
def hello() -> str:
    return "ok"


def test_helpers_compile(tmp_path):
    @dsl.pipeline(name="p04-test")
    def pipe():
        t = hello()
        with_resources(t, cpu="2", memory="4G")
        with_mlflow(t)

    out = tmp_path / "pipeline.yaml"
    compiler.Compiler().compile(pipe, str(out))
    text = out.read_text()
    assert "MLFLOW_TRACKING_URI" in text
    assert "datasets-s3" not in text  # plus de Secret S3 (decision_01)
    assert "ml-base:" in text
```

### `tests/test_p04_data.py`
```python
# tests/test_p04_data.py
import numpy as np
import pandas as pd
import pytest

from projects.p04_fraud.data import (
    FEATURES, TARGET, TIME, load_csv, sort_by_time, summarize_splits,
    temporal_split, validate)

N, FRAUDS = 1000, 60


def make_df(n=N, frauds=FRAUDS, seed=0, max_time=172_800):
    """Jeu synthétique au même schéma que creditcard.csv (Time avec des égalités possibles)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df[TIME] = np.sort(rng.integers(0, max_time, size=n)).astype(float)
    df["Amount"] = rng.exponential(50, size=n)
    y = np.zeros(n, dtype="int8")
    y[rng.choice(n, frauds, replace=False)] = 1
    df[TARGET] = y
    return df[FEATURES + [TARGET]]


# ---------- validate ----------
def test_validate_ok():
    info = validate(make_df(), expected_rows=N, expected_frauds=FRAUDS)
    assert info == {"rows": N, "frauds": FRAUDS, "fraud_rate": FRAUDS / N}


def test_validate_reports_all_problems_at_once():
    df = make_df()
    with pytest.raises(ValueError) as e:
        validate(df, expected_rows=N + 1, expected_frauds=FRAUDS + 1)
    assert "lignes" in str(e.value) and "fraudes" in str(e.value)


def test_validate_missing_column():
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        validate(make_df().drop(columns=["V7"]), expected_rows=N, expected_frauds=FRAUDS)


def test_validate_bad_label():
    df = make_df()
    df.loc[0, TARGET] = 2
    with pytest.raises(ValueError, match="invalides"):
        validate(df, expected_rows=N, expected_frauds=FRAUDS)


def test_validate_nan_and_inf():
    df = make_df()
    df.loc[3, "V1"] = np.nan
    with pytest.raises(ValueError, match="manquantes"):
        validate(df, expected_rows=N, expected_frauds=FRAUDS)
    df = make_df()
    df.loc[3, "Amount"] = np.inf
    with pytest.raises(ValueError, match="infinies"):
        validate(df, expected_rows=N, expected_frauds=FRAUDS)


# ---------- tri ----------
def test_sort_by_time_is_chronological_and_stable():
    df = make_df(max_time=50)  # beaucoup d'égalités
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    out = sort_by_time(shuffled)
    assert out[TIME].is_monotonic_increasing
    assert sort_by_time(out).equals(out)  # idempotent


# ---------- découpage ----------
def test_split_proportions_and_partition():
    tr, va, te = temporal_split(make_df())
    assert len(tr) + len(va) + len(te) == N
    assert abs(len(tr) / N - 0.70) < 0.02
    assert abs(len(va) / N - 0.15) < 0.02
    assert abs(len(te) / N - 0.15) < 0.02


def test_split_no_temporal_leakage_even_with_many_ties():
    tr, va, te = temporal_split(make_df(max_time=40))  # ~25 transactions par seconde
    assert tr[TIME].max() < va[TIME].min()
    assert va[TIME].max() < te[TIME].min()


def test_split_ignores_input_order():
    df = make_df()
    shuffled = df.sample(frac=1, random_state=3).reset_index(drop=True)
    a = temporal_split(df)
    b = temporal_split(shuffled)
    for x, y in zip(a, b):
        assert x[TIME].tolist() == y[TIME].tolist()


def test_split_raises_when_test_has_no_fraud():
    df = make_df()
    df[TARGET] = 0
    df.loc[0:840:20, TARGET] = 1  # fraudes dans train et val seulement (lignes < 850)
    with pytest.raises(ValueError, match="'test'"):
        temporal_split(df)


@pytest.mark.parametrize("tr,va", [(0.9, 0.2), (0, 0.15), (0.7, 0)])
def test_split_rejects_bad_fractions(tr, va):
    with pytest.raises(ValueError, match="train_frac"):
        temporal_split(make_df(), train_frac=tr, val_frac=va)


def test_split_raises_when_all_times_equal():
    df = make_df()
    df[TIME] = 5.0
    with pytest.raises(ValueError, match="vide"):
        temporal_split(df)


# ---------- chargement / résumé ----------
def test_load_csv_casts_string_labels(tmp_path):
    df = make_df(n=50, frauds=5)
    df[TARGET] = df[TARGET].astype(str)
    p = tmp_path / "cc.csv"
    df.to_csv(p, index=False, quoting=1)  # tout entre guillemets, comme certaines sources
    out = load_csv(str(p))
    assert out[TARGET].dtype == np.dtype("int8")
    assert int(out[TARGET].sum()) == 5


def test_summarize_splits_counts():
    tr, va, te = temporal_split(make_df())
    s = summarize_splits(tr, va, te)
    assert sum(s[k]["rows"] for k in s) == N
    assert sum(s[k]["frauds"] for k in s) == FRAUDS
    assert s["train"]["time_max"] < s["val"]["time_min"]
```

### `projects/p04_fraud/model.py`
```python
# projects/p04_fraud/model.py
"""Modèle pyfunc MLflow qui embarque le seuil de décision (propriété versionnée du modèle)."""
import mlflow.pyfunc
import numpy as np
import pandas as pd


class ThresholdedModel(mlflow.pyfunc.PythonModel):
    """Enveloppe un classifieur (predict_proba) et applique un seuil fixé à l'entraînement.

    Sortie : DataFrame à deux colonnes
      - fraud_proba : probabilité de fraude ;
      - is_fraud    : 1 si fraud_proba >= seuil, sinon 0.
    """

    def __init__(self, threshold: float):
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Le seuil doit être dans [0, 1] (reçu : {threshold})")
        self.threshold = threshold

    def load_context(self, context):
        import joblib  # import tardif : seulement nécessaire au chargement
        self.model = joblib.load(context.artifacts["model"])

    @staticmethod
    def to_frame(proba, threshold):
        """Construit la sortie du modèle. Partagé avec `training.log_final`, qui s'en sert
        pour déduire la signature : une seule définition du format de sortie."""
        proba = np.asarray(proba, dtype="float64")
        return pd.DataFrame({
            "fraud_proba": proba,
            "is_fraud": (proba >= threshold).astype("int64"),  # int64 explicite (Windows : int32 sinon)
        })

    def predict(self, context, model_input, params=None):
        # Colonnes réordonnées comme à l'entraînement (LightGBM s'appuie sur leur nom).
        cols = list(self.model.feature_name_)
        proba = self.model.predict_proba(model_input[cols])[:, 1]
        return self.to_frame(proba, self.threshold)
```

### `projects/p04_fraud/training.py`
```python
# projects/p04_fraud/training.py
"""Entraînement LightGBM par stratégie (class_weight / smote), choix du seuil sous contrainte
de précision, et journalisation finale du modèle pyfunc dans MLflow.

Pas de dépendance à KFP : les composants de l'étape 4 appellent ces fonctions telles quelles.
`train` et `log_final` doivent être appelées DANS un run MLflow actif (mlflow.start_run).
"""
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import joblib
import mlflow
import numpy as np
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from mlflow.models import infer_signature
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score)

from projects.p04_fraud.data import FEATURES, TARGET
from projects.p04_fraud.model import ThresholdedModel

STRATEGIES = ("class_weight", "smote")
DEFAULT_THRESHOLD = 0.5  # valeur de repli si la contrainte de précision est inatteignable
PROJECTS_DIR = Path(__file__).resolve().parents[1]  # dossier `projects/`, embarqué dans le modèle


class TrainResult(NamedTuple):
    model: LGBMClassifier
    threshold: float
    val_pr_auc: float
    threshold_met: bool  # la contrainte de précision a-t-elle pu être respectée ?


def xy(df, features=FEATURES):
    """Sépare variables et cible. `Time` reste dans FEATURES (décision de l'utilisateur)."""
    return df[list(features)], df[TARGET]


def pick_threshold(y_val, proba, min_precision=0.90):
    """Seuil maximisant le rappel sous contrainte de précision, sur la validation.

    Renvoie (seuil, contrainte_respectée). Si aucun seuil n'atteint `min_precision`, renvoie
    (0.5, False) ET émet un UserWarning : le cahier des charges renvoyait 0.5 en silence.
    """
    y_val = np.asarray(y_val)
    if not (y_val == 1).any():
        raise ValueError("Impossible de choisir un seuil : aucune fraude dans la validation")
    prec, rec, thr = precision_recall_curve(y_val, proba)
    # prec et rec ont un élément de plus que thr (point final precision=1, rappel=0) : on l'écarte.
    ok = np.where(prec[:-1] >= min_precision)[0]
    if len(ok) == 0:
        warnings.warn(
            f"Aucun seuil n'atteint la précision {min_precision} sur la validation : "
            f"seuil de repli {DEFAULT_THRESHOLD}", UserWarning, stacklevel=2)
        return DEFAULT_THRESHOLD, False
    return float(thr[ok[np.argmax(rec[ok])]]), True


def pr_curve_figure(y_true, proba, threshold, title):
    """Courbe précision-rappel avec le point correspondant au seuil retenu."""
    prec, rec, _ = precision_recall_curve(y_true, proba)
    pred = np.asarray(proba) >= threshold
    fig = Figure(figsize=(5, 4))
    ax = fig.subplots()
    ax.plot(rec, prec, label=f"PR-AUC = {average_precision_score(y_true, proba):.3f}")
    ax.scatter([recall_score(y_true, pred)], [precision_score(y_true, pred, zero_division=0)],
               color="red", zorder=3, label=f"seuil = {threshold:.3f}")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def train(strategy, X_tr, y_tr, X_va, y_va, min_precision=0.90, n_jobs=4,
          smote_ratio=0.1, params_override=None):
    """Entraîne LightGBM selon la stratégie, choisit le seuil sur la validation et journalise.

    - class_weight : `scale_pos_weight` = négatifs / positifs du jeu d'entraînement ;
    - smote        : suréchantillonnage des fraudes UNIQUEMENT sur le jeu d'entraînement
                     (validation et test ne sont jamais rééchantillonnés : pas de fuite).
    `params_override` (ex. {"n_estimators": 50}) sert aux tests rapides ; il est journalisé.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Stratégie inconnue : {strategy!r} (attendu : {STRATEGIES})")
    if mlflow.active_run() is None:
        raise RuntimeError("train() doit être appelée dans un run MLflow actif (mlflow.start_run)")

    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31,
                  subsample=0.8, subsample_freq=1,  # sans subsample_freq, subsample est IGNORÉ
                  colsample_bytree=0.8, random_state=42, n_jobs=n_jobs, verbose=-1)
    params.update(params_override or {})

    X_fit, y_fit = X_tr, y_tr
    extra = {}
    if strategy == "class_weight":
        params["scale_pos_weight"] = float((y_tr == 0).sum() / (y_tr == 1).sum())
    else:  # smote
        X_fit, y_fit = SMOTE(sampling_strategy=smote_ratio, random_state=42).fit_resample(X_tr, y_tr)
        extra["smote_sampling_strategy"] = smote_ratio

    model = LGBMClassifier(**params).fit(X_fit, y_fit)
    proba = model.predict_proba(X_va)[:, 1]
    thr, met = pick_threshold(y_va, proba, min_precision)
    pred = proba >= thr
    val_pr_auc = float(average_precision_score(y_va, proba))

    mlflow.log_params({"strategy": strategy, "min_precision": min_precision, "threshold": thr,
                       "threshold_constraint_met": met, "n_features": X_tr.shape[1],
                       "fit_rows": len(y_fit), "fit_frauds": int((y_fit == 1).sum()),
                       **extra, **params})
    mlflow.log_metrics({"val_pr_auc": val_pr_auc,
                        "val_precision": float(precision_score(y_va, pred, zero_division=0)),
                        "val_recall": float(recall_score(y_va, pred))})
    mlflow.log_figure(pr_curve_figure(y_va, proba, thr, f"Validation - {strategy}"),
                      "val_pr_curve.png")
    return TrainResult(model, thr, val_pr_auc, met)


def _pinned_requirements():
    """Versions exactes des bibliothèques utilisées : le modèle reste rechargeable à l'identique."""
    return [f"{p}=={version(p)}" for p in
            ("mlflow", "lightgbm", "scikit-learn", "pandas", "numpy", "joblib")]


def log_final(model, thr, X_te, y_te, model_name):
    """Évalue sur le test, journalise la métrique et la figure, enregistre le modèle pyfunc.

    À appeler dans le run de la stratégie retenue : la version du modèle et `test_pr_auc` sont
    alors rattachées au même run, que `registry.promote_if_better` retrouve par son run_id.
    Renvoie test_pr_auc (float).
    """
    if mlflow.active_run() is None:
        raise RuntimeError("log_final() doit être appelée dans un run MLflow actif")
    proba = model.predict_proba(X_te)[:, 1]
    pred = proba >= thr
    test_pr_auc = float(average_precision_score(y_te, proba))
    mlflow.log_metrics({"test_pr_auc": test_pr_auc,
                        "test_precision": float(precision_score(y_te, pred, zero_division=0)),
                        "test_recall": float(recall_score(y_te, pred))})
    mlflow.log_figure(pr_curve_figure(y_te, proba, thr, "Test - modèle retenu"), "test_pr_curve.png")

    head = X_te.head(5)
    signature = infer_signature(
        head, ThresholdedModel.to_frame(model.predict_proba(head)[:, 1], thr))
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "model.joblib")
        joblib.dump(model, path)
        mlflow.pyfunc.log_model(
            "model", python_model=ThresholdedModel(thr), artifacts={"model": path},
            signature=signature, input_example=X_te.head(3),
            registered_model_name=model_name,
            # La classe ThresholdedModel est sérialisée PAR RÉFÉRENCE (module importable) :
            # sans code_paths, recharger le modèle ailleurs échouerait (ModuleNotFoundError).
            code_paths=[str(PROJECTS_DIR)],
            pip_requirements=_pinned_requirements())
    return test_pr_auc
```

### `tests/test_p04_training.py`
```python
# tests/test_p04_training.py
"""Tests de l'étape 3 : seuil, stratégies d'entraînement, modèle pyfunc (MLflow SQLite local)."""
import os
import subprocess
import sys

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from pandas.testing import assert_frame_equal

from mlops_common.registry import promote_if_better
from projects.p04_fraud import training
from projects.p04_fraud.data import FEATURES, TARGET, temporal_split
from projects.p04_fraud.model import ThresholdedModel
from projects.p04_fraud.training import (STRATEGIES, log_final, pick_threshold, train, xy)

MODEL = "p04-fraud-clf"
FAST = {"n_estimators": 40}  # tests rapides


# ---------- données et environnement ----------
def make_fraud_data(n=8000, seed=0):
    """Jeu synthétique (même schéma que creditcard.csv) où la fraude dépend de V1 et V2 (~5 %)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.sort(rng.integers(0, 172_800, size=n)).astype(float)
    df["Amount"] = rng.exponential(50, size=n)
    score = df["V1"] + df["V2"] + rng.normal(scale=0.3, size=n)
    df[TARGET] = (score >= np.quantile(score, 0.95)).astype("int8")
    return df[FEATURES + [TARGET]]


@pytest.fixture(scope="module")
def splits():
    tr, va, te = temporal_split(make_fraud_data())
    return xy(tr) + xy(va) + xy(te)  # X_tr, y_tr, X_va, y_va, X_te, y_te


@pytest.fixture()
def mlflow_env(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path.as_posix()}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    exp_id = mlflow.create_experiment("test-p04", artifact_location=(tmp_path / "art").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    return MlflowClient(), uri


# ---------- pick_threshold ----------
def _recall_precision(y, proba, t):
    pred = proba >= t
    tp = int((pred & (y == 1)).sum())
    return tp / (y == 1).sum(), (tp / pred.sum() if pred.any() else 0.0)


def test_pick_threshold_maximizes_recall_under_precision_constraint():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(int)
    proba = np.clip(0.55 * y + rng.normal(0.25, 0.15, size=2000), 0, 1)
    thr, met = pick_threshold(y, proba, min_precision=0.90)
    assert met is True
    recall, precision = _recall_precision(y, proba, thr)
    assert precision >= 0.90
    # Recherche exhaustive : aucun autre seuil respectant la contrainte n'a un meilleur rappel.
    best = max(r for r, p in (_recall_precision(y, proba, t) for t in np.unique(proba)) if p >= 0.90)
    assert recall == pytest.approx(best)


def test_pick_threshold_warns_and_flags_when_constraint_unreachable():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.9, 0.8, 0.7, 0.2, 0.1])  # les fraudes ont les scores les plus bas
    with pytest.warns(UserWarning, match="Aucun seuil"):
        thr, met = pick_threshold(y, proba, min_precision=0.90)
    assert (thr, met) == (0.5, False)


def test_pick_threshold_rejects_validation_without_fraud():
    with pytest.raises(ValueError, match="aucune fraude"):
        pick_threshold(np.zeros(10, dtype=int), np.linspace(0, 1, 10))


# ---------- xy ----------
def test_xy_keeps_time_and_excludes_target():
    X, y = xy(make_fraud_data(n=50))
    assert list(X.columns) == FEATURES and "Time" in X.columns and TARGET not in X.columns
    assert y.name == TARGET


# ---------- train ----------
def test_train_rejects_unknown_strategy(splits, mlflow_env):
    X_tr, y_tr, X_va, y_va, *_ = splits
    with mlflow.start_run():
        with pytest.raises(ValueError, match="Stratégie inconnue"):
            train("undersampling", X_tr, y_tr, X_va, y_va)


def test_train_requires_active_run(splits, mlflow_env):
    X_tr, y_tr, X_va, y_va, *_ = splits
    with pytest.raises(RuntimeError, match="run MLflow actif"):
        train("class_weight", X_tr, y_tr, X_va, y_va, params_override=FAST)


def test_class_weight_uses_scale_pos_weight_and_never_smote(splits, mlflow_env, monkeypatch):
    X_tr, y_tr, X_va, y_va, *_ = splits

    class ForbiddenSMOTE:
        def __init__(self, *a, **k):
            raise AssertionError("SMOTE ne doit pas être appelé avec class_weight")

    monkeypatch.setattr(training, "SMOTE", ForbiddenSMOTE)
    client, _ = mlflow_env
    with mlflow.start_run() as run:
        res = train("class_weight", X_tr, y_tr, X_va, y_va, params_override=FAST)
    expected = (y_tr == 0).sum() / (y_tr == 1).sum()
    assert res.model.get_params()["scale_pos_weight"] == pytest.approx(expected)
    params = client.get_run(run.info.run_id).data.params
    assert int(params["fit_rows"]) == len(y_tr)  # aucune ligne ajoutée


def test_smote_resamples_the_training_set_only(splits, mlflow_env, monkeypatch):
    X_tr, y_tr, X_va, y_va, *_ = splits
    X_va_before, y_va_before = X_va.copy(), y_va.copy()
    X_tr_before = X_tr.copy()
    seen = {"smote": [], "fit": []}

    class SpySMOTE(training.SMOTE):
        def fit_resample(self, X, y):
            seen["smote"].append(len(y))
            return super().fit_resample(X, y)

    class SpyLGBM(training.LGBMClassifier):
        def fit(self, X, y, *a, **k):
            seen["fit"].append((len(y), int((y == 1).sum()), int((y == 0).sum())))
            return super().fit(X, y, *a, **k)

    monkeypatch.setattr(training, "SMOTE", SpySMOTE)
    monkeypatch.setattr(training, "LGBMClassifier", SpyLGBM)
    client, _ = mlflow_env
    with mlflow.start_run() as run:
        train("smote", X_tr, y_tr, X_va, y_va, params_override=FAST)

    assert seen["smote"] == [len(y_tr)]  # appelé UNE fois, sur le train uniquement
    rows, pos, neg = seen["fit"][0]
    assert rows > len(y_tr) and pos / neg == pytest.approx(0.1, abs=0.01)
    assert_frame_equal(X_va, X_va_before)  # validation intacte
    assert_frame_equal(X_tr, X_tr_before)  # le train d'origine n'est pas modifié non plus
    assert y_va.equals(y_va_before)
    assert int(client.get_run(run.info.run_id).data.params["fit_rows"]) == rows


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_train_logs_params_metrics_and_figure(splits, mlflow_env, strategy):
    X_tr, y_tr, X_va, y_va, *_ = splits
    client, _ = mlflow_env
    with mlflow.start_run() as run:
        res = train(strategy, X_tr, y_tr, X_va, y_va, min_precision=0.90, params_override=FAST)
    data = client.get_run(run.info.run_id).data
    assert data.params["strategy"] == strategy
    assert data.params["subsample_freq"] == "1"  # sinon subsample est ignoré par LightGBM
    assert data.params["threshold_constraint_met"] == "True"
    assert float(data.params["threshold"]) == pytest.approx(res.threshold)
    assert data.metrics["val_pr_auc"] == pytest.approx(res.val_pr_auc)
    assert res.val_pr_auc > 0.5  # le signal V1 + V2 est appris
    assert data.metrics["val_precision"] >= 0.90  # la contrainte tient sur la validation
    assert any(a.path == "val_pr_curve.png" for a in client.list_artifacts(run.info.run_id))


# ---------- ThresholdedModel ----------
def test_thresholded_model_rejects_invalid_threshold():
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="seuil"):
            ThresholdedModel(bad)


def test_to_frame_applies_threshold_inclusively_with_stable_dtypes():
    out = ThresholdedModel.to_frame([0.1, 0.5, 0.9], 0.5)
    assert out["is_fraud"].tolist() == [0, 1, 1]  # proba == seuil -> fraude (>=)
    assert out["fraud_proba"].dtype == "float64" and out["is_fraud"].dtype == "int64"


# ---------- log_final : aller-retour MLflow ----------
@pytest.fixture()
def logged_model(splits, mlflow_env):
    X_tr, y_tr, X_va, y_va, X_te, y_te = splits
    with mlflow.start_run() as run:
        res = train("class_weight", X_tr, y_tr, X_va, y_va, params_override=FAST)
        test_pr_auc = log_final(res.model, res.threshold, X_te, y_te, MODEL)
    return run.info.run_id, res, test_pr_auc


def test_log_final_roundtrip_predictions_match(splits, mlflow_env, logged_model):
    *_, X_te, y_te = splits
    run_id, res, _ = logged_model
    loaded = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    out = loaded.predict(X_te)
    assert list(out.columns) == ["fraud_proba", "is_fraud"]
    np.testing.assert_allclose(out["fraud_proba"], res.model.predict_proba(X_te)[:, 1])
    assert (out["is_fraud"] == (out["fraud_proba"] >= res.threshold).astype(int)).all()
    assert loaded.predict(X_te[list(reversed(FEATURES))]).equals(out)  # ordre des colonnes sans effet


def test_log_final_saves_signature_and_input_example(mlflow_env, logged_model):
    run_id, *_ = logged_model
    info = mlflow.models.Model.load(f"runs:/{run_id}/model")
    assert info.signature is not None
    assert [c.name for c in info.signature.inputs.inputs] == FEATURES
    assert [c.name for c in info.signature.outputs.inputs] == ["fraud_proba", "is_fraud"]
    assert info.saved_input_example_info is not None


def test_log_final_metrics_figure_and_registry_link(mlflow_env, logged_model):
    client, _ = mlflow_env
    run_id, _, test_pr_auc = logged_model
    data = client.get_run(run_id).data
    assert data.metrics["test_pr_auc"] == pytest.approx(test_pr_auc)
    assert {"test_precision", "test_recall", "val_pr_auc"} <= set(data.metrics)
    assert any(a.path == "test_pr_curve.png" for a in client.list_artifacts(run_id))
    # La version enregistrée est liée au run qui porte test_pr_auc : le gate peut donc la juger.
    assert [v.run_id for v in client.search_model_versions(f"name='{MODEL}'")] == [run_id]
    assert promote_if_better(MODEL, run_id, "test_pr_auc", min_delta=0.005, floor=0.0) == "champion"


def test_log_final_requires_active_run(splits, mlflow_env):
    X_tr, y_tr, X_va, y_va, X_te, y_te = splits
    with mlflow.start_run():
        res = train("class_weight", X_tr, y_tr, X_va, y_va, params_override=FAST)
    with pytest.raises(RuntimeError, match="run MLflow actif"):
        log_final(res.model, res.threshold, X_te, y_te, MODEL)


def test_pinned_requirements_are_exact_versions():
    reqs = training._pinned_requirements()
    assert all("==" in r for r in reqs) and any(r.startswith("lightgbm==") for r in reqs)


def test_model_reloads_without_the_repository(splits, mlflow_env, logged_model, tmp_path):
    """Le modèle embarque son code (code_paths) : il se recharge dans un processus où le
    dépôt n'est PAS importable, comme sur un serveur de modèles."""
    *_, X_te, _ = splits
    _, uri = mlflow_env
    run_id, res, _ = logged_model
    X_te.head(5).to_csv(tmp_path / "x.csv", index=False)
    script = (
        "import sys, mlflow, pandas as pd\n"
        f"mlflow.set_tracking_uri({uri!r})\n"
        f"m = mlflow.pyfunc.load_model('runs:/{run_id}/model')\n"
        f"print('COLS', list(m.predict(pd.read_csv({str(tmp_path / 'x.csv')!r})).columns))\n"
        "print('MODULE', sys.modules['projects.p04_fraud.model'].__file__)\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    proc = subprocess.run([sys.executable, "-c", script], cwd=elsewhere, env=env,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "COLS ['fraud_proba', 'is_fraud']" in proc.stdout
    module_line = [l for l in proc.stdout.splitlines() if l.startswith("MODULE")][0]
    # Chargé depuis le code EMBARQUÉ dans le modèle (dossier `code/`), pas depuis le dépôt.
    # Selon l'OS, MLflow lit les artefacts sur place ou les télécharge dans un dossier temporaire :
    # on ne teste donc que la fin du chemin (normalisée, `\\` -> `/`).
    assert "/code/projects/p04_fraud/model.py" in module_line.replace("\\", "/")
```

### `projects/p04_fraud/components.py`
```python
# projects/p04_fraud/components.py
"""Composants KFP v2 du projet 4 (détection de fraude).

Chaque composant est une fonction Python légère : KFP en extrait le SOURCE, donc tous les
imports (`projects`, `mlops_common`, `mlflow`...) sont faits DANS le corps de la fonction, et
le code métier est dans `data.py` / `training.py` (testés sans KFP). L'image `ml-base` doit
contenir `mlops_common` et `projects` (PYTHONPATH=/opt/mlops).

Les ressources (CPU/mémoire), `with_mlflow` et les conditions `dsl.If` sont posées dans le
pipeline (étape 5), pas ici. Pour tester une fonction sans cluster : `composant.python_func(...)`.
"""
from typing import NamedTuple

from kfp import dsl

from mlops_common.kfp_utils import cpu_component


@cpu_component
def ingest_validate(
    csv_path: str,
    expected_rows: int,
    expected_frauds: int,
    dataset: dsl.Output[dsl.Dataset],
) -> NamedTuple("Outputs", [("dataset_sha256", str), ("rows", int), ("frauds", int)]):
    """Charge le CSV (chemin LOCAL : volume monté ou fichier de l'image), vérifie le contenu,
    trie par `Time` et écrit le jeu au format Parquet. Renvoie l'empreinte SHA-256 du CSV
    (= `dataset_version` dans MLflow)."""
    from collections import namedtuple

    from mlops_common.tracking import sha256_file
    from projects.p04_fraud import data

    df = data.load_csv(csv_path)
    info = data.validate(df, expected_rows=expected_rows, expected_frauds=expected_frauds)
    data.sort_by_time(df).to_parquet(dataset.path, index=False)
    dataset.metadata.update(info)

    Outputs = namedtuple("Outputs", ["dataset_sha256", "rows", "frauds"])
    return Outputs(sha256_file(csv_path), info["rows"], info["frauds"])


@cpu_component
def temporal_split(
    dataset: dsl.Input[dsl.Dataset],
    train: dsl.Output[dsl.Dataset],
    val: dsl.Output[dsl.Dataset],
    test: dsl.Output[dsl.Dataset],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> NamedTuple("Outputs", [("splits_summary", str)]):
    """Découpage chronologique : le passé entraîne, puis valide, puis teste sur le futur.
    Renvoie un résumé JSON (tailles, fraudes, bornes de `Time`) journalisé ensuite dans MLflow."""
    import json
    from collections import namedtuple

    import pandas as pd

    from projects.p04_fraud import data

    parts = data.temporal_split(pd.read_parquet(dataset.path),
                                train_frac=train_frac, val_frac=val_frac)
    for part, out in zip(parts, (train, val, test)):
        part.to_parquet(out.path, index=False)
        out.metadata["rows"] = len(part)
    summary = data.summarize_splits(*parts)

    Outputs = namedtuple("Outputs", ["splits_summary"])
    return Outputs(json.dumps(summary))


@cpu_component
def train_strategy(
    strategy: str,
    train: dsl.Input[dsl.Dataset],
    val: dsl.Input[dsl.Dataset],
    model_out: dsl.Output[dsl.Model],
    experiment: str,
    project: str,
    splits_summary: str,
    kfp_run_id: str = "",
    dataset_name: str = "",
    dataset_version: str = "",
    min_precision: float = 0.90,
    n_jobs: int = 4,
) -> NamedTuple("Outputs", [("result", str)]):
    """Entraîne LightGBM avec UNE stratégie (`class_weight` ou `smote`) dans son propre run MLflow.

    Ce composant ne reçoit PAS le jeu de test : il ne peut pas l'utiliser, ni pour entraîner
    ni pour choisir le seuil (aucune fuite par construction). Renvoie un JSON
    {strategy, run_id, val_pr_auc, threshold, threshold_met}."""
    import json
    from collections import namedtuple

    import joblib
    import mlflow
    import pandas as pd

    from mlops_common import tracking
    from projects.p04_fraud import training

    tags = tracking.init(experiment, project, kfp_run_id=kfp_run_id, dataset_name=dataset_name,
                         dataset_version=dataset_version, extra_tags={"strategy": strategy})
    X_tr, y_tr = training.xy(pd.read_parquet(train.path))
    X_va, y_va = training.xy(pd.read_parquet(val.path))

    with mlflow.start_run(run_name=strategy, tags=tags) as run:
        mlflow.log_dict(json.loads(splits_summary), "splits_summary.json")
        res = training.train(strategy, X_tr, y_tr, X_va, y_va,
                             min_precision=min_precision, n_jobs=n_jobs)
        joblib.dump(res.model, model_out.path)
    model_out.metadata.update({"framework": "lightgbm", "strategy": strategy})

    Outputs = namedtuple("Outputs", ["result"])
    return Outputs(json.dumps({
        "strategy": strategy, "run_id": run.info.run_id, "val_pr_auc": res.val_pr_auc,
        "threshold": res.threshold, "threshold_met": res.threshold_met}))


@cpu_component
def pick_and_register(
    result_a: str,
    result_b: str,
    model_a: dsl.Input[dsl.Model],
    model_b: dsl.Input[dsl.Model],
    test: dsl.Input[dsl.Dataset],
    experiment: str,
    project: str,
    model_name: str,
    floor: float = 0.70,
) -> NamedTuple("Outputs", [("run_id", str), ("test_pr_auc", float),
                            ("above_floor", str), ("strategy", str)]):
    """Retient la stratégie de meilleure PR-AUC de VALIDATION (à égalité : la première), l'évalue
    UNE fois sur le test et enregistre le modèle pyfunc (seuil embarqué) dans le run retenu.
    `above_floor` vaut "true" / "false" (chaîne, pour les `dsl.If` du pipeline)."""
    import json
    from collections import namedtuple

    import joblib
    import mlflow
    import pandas as pd
    from mlflow import MlflowClient

    from mlops_common import tracking
    from projects.p04_fraud import training

    tracking.init(experiment, project)
    candidates = [(json.loads(result_a), model_a), (json.loads(result_b), model_b)]
    best, best_model = max(candidates, key=lambda c: c[0]["val_pr_auc"])
    other = next(c[0] for c in candidates if c[0]["run_id"] != best["run_id"])

    model = joblib.load(best_model.path)
    X_te, y_te = training.xy(pd.read_parquet(test.path))
    # On rouvre le run retenu : la version enregistrée et `test_pr_auc` sont ainsi sur le même
    # run, que registry.promote_if_better retrouve par son run_id.
    with mlflow.start_run(run_id=best["run_id"]):
        test_pr_auc = training.log_final(model, best["threshold"], X_te, y_te, model_name)
    client = MlflowClient()
    client.set_tag(best["run_id"], "selected", "true")
    client.set_tag(other["run_id"], "selected", "false")

    Outputs = namedtuple("Outputs", ["run_id", "test_pr_auc", "above_floor", "strategy"])
    return Outputs(best["run_id"], float(test_pr_auc),
                   "true" if test_pr_auc >= floor else "false", best["strategy"])


@cpu_component
def gate(
    run_id: str,
    model_name: str,
    experiment: str,
    project: str,
    min_delta: float = 0.005,
    floor: float = 0.70,
) -> str:
    """Porte de validation : alias `champion` si le modèle bat le champion d'au moins `min_delta`
    et dépasse `floor`, sinon `challenger` (ou `rejected` sous le plancher)."""
    from mlops_common import tracking
    from mlops_common.registry import promote_if_better

    tracking.init(experiment, project)  # vérifie MLFLOW_TRACKING_URI (sinon : RuntimeError)
    return promote_if_better(model_name, run_id, "test_pr_auc", higher_is_better=True,
                             min_delta=min_delta, floor=floor)


@cpu_component
def mark_rejected(run_id: str, model_name: str, experiment: str, project: str) -> str:
    """Pose l'alias `rejected` sur la version issue du run (modèle sous le plancher)."""
    from mlops_common import tracking
    from mlops_common.registry import mark_rejected as _mark_rejected

    tracking.init(experiment, project)
    return _mark_rejected(model_name, run_id)
```

### `tests/test_p04_components.py`
```python
# tests/test_p04_components.py
"""Tests de l'étape 4 : on exécute le code réel de chaque composant (`.python_func`, sans cluster,
sur MLflow SQLite local), puis on vérifie que chacun se compile en spécification KFP."""
import inspect
import json
from types import SimpleNamespace

import joblib
import mlflow
import pandas as pd
import pytest
from kfp import compiler, dsl
from mlflow import MlflowClient

from mlops_common import tracking
from projects.p04_fraud import components as C
from projects.p04_fraud.data import TARGET, TIME
from tests.test_p04_training import make_fraud_data

MODEL = "p04-fraud-clf"
EXPERIMENT = "test-p04-components"
PROJECT = "p04-fraud"
COMPONENTS = ["ingest_validate", "temporal_split", "train_strategy",
              "pick_and_register", "gate", "mark_rejected"]


def _ds(tmp, name):
    return dsl.Dataset(name=name, uri=str(tmp / f"{name}.parquet"))


def _model(tmp, name):
    return dsl.Model(name=name, uri=str(tmp / f"{name}.joblib"))


def _train_both(tmp, tr, va, summary, dataset_version="v-test", tag=""):
    """Exécute `train_strategy` pour les deux stratégies ; renvoie (result_a, result_b, model_a, model_b)."""
    out = []
    for strategy in ("class_weight", "smote"):
        m = _model(tmp, f"model_{strategy}{tag}")
        r = C.train_strategy.python_func(
            strategy=strategy, train=tr, val=va, model_out=m, experiment=EXPERIMENT,
            project=PROJECT, splits_summary=summary, kfp_run_id="kfp-run-123",
            dataset_name="synthetic-fraud", dataset_version=dataset_version, n_jobs=2)
        out.append((r.result, m))
    return out[0][0], out[1][0], out[0][1], out[1][1]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """MLflow SQLite local + expérience dont les artefacts vont dans le dossier temporaire."""
    tmp = tmp_path_factory.mktemp("p04")
    uri = f"sqlite:///{tmp.as_posix()}/mlflow.db"
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(EXPERIMENT, artifact_location=(tmp / "art").as_uri())
    yield SimpleNamespace(tmp=tmp, client=MlflowClient())
    mp.undo()


@pytest.fixture(scope="module")
def chain(env):
    """Enchaîne ingest -> split -> train x2 -> pick_and_register, comme le fera le pipeline."""
    tmp = env.tmp
    df = make_fraud_data(n=6000)
    csv = tmp / "creditcard.csv"
    df.to_csv(csv, index=False)
    frauds = int(df[TARGET].sum())

    dataset, tr, va, te = (_ds(tmp, n) for n in ("dataset", "train", "val", "test"))
    ing = C.ingest_validate.python_func(csv_path=str(csv), expected_rows=len(df),
                                        expected_frauds=frauds, dataset=dataset)
    split = C.temporal_split.python_func(dataset=dataset, train=tr, val=va, test=te)
    ra, rb, ma, mb = _train_both(tmp, tr, va, split.splits_summary, dataset_version=ing.dataset_sha256)
    best = C.pick_and_register.python_func(
        result_a=ra, result_b=rb, model_a=ma, model_b=mb, test=te, experiment=EXPERIMENT,
        project=PROJECT, model_name=MODEL, floor=0.0)
    return SimpleNamespace(df=df, csv=csv, frauds=frauds, dataset=dataset, tr=tr, va=va, te=te,
                           ing=ing, split=split, ra=json.loads(ra), rb=json.loads(rb),
                           ma=ma, mb=mb, best=best)


# ---------- ingest_validate ----------
def test_ingest_validate_outputs(chain):
    assert chain.ing.rows == len(chain.df) and chain.ing.frauds == chain.frauds
    assert chain.ing.dataset_sha256 == tracking.sha256_file(chain.csv)
    out = pd.read_parquet(chain.dataset.path)
    assert len(out) == len(chain.df) and out[TIME].is_monotonic_increasing


def test_ingest_validate_rejects_wrong_dataset(tmp_path):
    df = make_fraud_data(n=300)
    csv = tmp_path / "cc.csv"
    df.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="fraudes"):
        C.ingest_validate.python_func(csv_path=str(csv), expected_rows=len(df),
                                      expected_frauds=int(df[TARGET].sum()) + 1,
                                      dataset=_ds(tmp_path, "dataset"))


# ---------- temporal_split ----------
def test_temporal_split_outputs(chain):
    tr, va, te = (pd.read_parquet(a.path) for a in (chain.tr, chain.va, chain.te))
    assert len(tr) + len(va) + len(te) == len(chain.df)
    assert tr[TIME].max() < va[TIME].min() and va[TIME].max() < te[TIME].min()
    summary = json.loads(chain.split.splits_summary)
    assert set(summary) == {"train", "val", "test"}
    assert sum(s["frauds"] for s in summary.values()) == chain.frauds


# ---------- train_strategy ----------
def test_train_strategy_never_receives_the_test_set():
    assert "test" not in inspect.signature(C.train_strategy.python_func).parameters


@pytest.mark.parametrize("which,strategy", [("ra", "class_weight"), ("rb", "smote")])
def test_train_strategy_run_is_fully_traced(env, chain, which, strategy):
    res = getattr(chain, which)
    run = env.client.get_run(res["run_id"])
    assert res["strategy"] == strategy and run.info.status == "FINISHED"
    tags = run.data.tags
    assert tags["project"] == PROJECT and tags["strategy"] == strategy
    assert tags["kfp_run_id"] == "kfp-run-123"
    assert tags["dataset_version"] == chain.ing.dataset_sha256 and tags["dataset_name"] == "synthetic-fraud"
    assert run.data.metrics["val_pr_auc"] == pytest.approx(res["val_pr_auc"])
    assert float(run.data.params["threshold"]) == pytest.approx(res["threshold"])
    assert any(a.path == "splits_summary.json" for a in env.client.list_artifacts(res["run_id"]))
    model_artifact = getattr(chain, "ma" if which == "ra" else "mb")
    assert hasattr(joblib.load(model_artifact.path), "predict_proba")


# ---------- pick_and_register ----------
def test_pick_and_register_retains_best_validation_strategy(env, chain):
    better = max((chain.ra, chain.rb), key=lambda r: r["val_pr_auc"])
    worse = chain.rb if better is chain.ra else chain.ra
    assert chain.best.run_id == better["run_id"] and chain.best.strategy == better["strategy"]
    assert chain.best.above_floor == "true"
    tags = lambda r: env.client.get_run(r["run_id"]).data.tags  # noqa: E731
    assert tags(better)["selected"] == "true" and tags(worse)["selected"] == "false"


def test_pick_and_register_evaluates_test_once_on_the_winner_and_registers_it(env, chain):
    winner = env.client.get_run(chain.best.run_id)
    loser_id = chain.rb["run_id"] if chain.best.run_id == chain.ra["run_id"] else chain.ra["run_id"]
    assert winner.data.metrics["test_pr_auc"] == pytest.approx(chain.best.test_pr_auc)
    assert "test_pr_auc" not in env.client.get_run(loser_id).data.metrics  # perdant : jamais évalué
    versions = env.client.search_model_versions(f"name='{MODEL}'")
    assert [v.run_id for v in versions] == [chain.best.run_id]


def test_above_floor_is_false_below_the_floor(env, chain):
    tmp = env.tmp / "below"
    tmp.mkdir()
    ra, rb, ma, mb = _train_both(tmp, chain.tr, chain.va, chain.split.splits_summary, tag="2")
    best = C.pick_and_register.python_func(
        result_a=ra, result_b=rb, model_a=ma, model_b=mb, test=chain.te, experiment=EXPERIMENT,
        project=PROJECT, model_name=MODEL, floor=1.01)  # plancher impossible
    assert best.above_floor == "false"
    # Branche « plancher non atteint » du pipeline : le modèle est alors marqué rejected.
    assert C.mark_rejected.python_func(run_id=best.run_id, model_name=MODEL,
                                       experiment=EXPERIMENT, project=PROJECT) == "rejected"
    rejected = env.client.get_model_version_by_alias(MODEL, "rejected")
    assert rejected.run_id == best.run_id


# ---------- gate ----------
def test_gate_promotes_to_champion_and_is_idempotent(env, chain):
    kwargs = dict(run_id=chain.best.run_id, model_name=MODEL, experiment=EXPERIMENT,
                  project=PROJECT, min_delta=0.005, floor=0.0)
    assert C.gate.python_func(**kwargs) == "champion"
    assert env.client.get_model_version_by_alias(MODEL, "champion").run_id == chain.best.run_id
    assert C.gate.python_func(**kwargs) == "champion"  # relance KFP : rien ne change


@pytest.mark.parametrize("name", ["gate", "mark_rejected"])
def test_registry_components_refuse_to_run_without_tracking_uri(monkeypatch, name):
    """Sans MLFLOW_TRACKING_URI, MLflow écrirait en silence dans ./mlruns : on exige l'erreur."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    fn = getattr(C, name).python_func
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"):
        fn(run_id="x", model_name=MODEL, experiment=EXPERIMENT, project=PROJECT)


# ---------- compilation KFP ----------
@pytest.mark.parametrize("name", COMPONENTS)
def test_component_compiles_with_the_ml_base_image(tmp_path, name):
    out = tmp_path / f"{name}.yaml"
    compiler.Compiler().compile(getattr(C, name), str(out))
    text = out.read_text(encoding="utf-8")
    assert f"comp-{name.replace('_', '-')}" in text and "ml-base:" in text
```

---

## 12. Journal des échanges

1. Lecture du cahier ; l'utilisateur choisit le **projet 4** et fournit l'arborescence vide.
2. **Étape 1** livrée ; l'utilisateur répond : cluster Kubeflow + MLflow + registre disponibles.
3. **Étape 2** livrée (données + découpage temporel).
4. L'utilisateur : pas de compte AWS, pod MLflow = `mlflow-mlflow` → **décision S1** (stockage sans S3), `with_s3` supprimé.
5. L'utilisateur confirme 10 tests verts (étape 1 sous Windows) mais n'a pas `data.py` → code fourni en clair.
6. L'utilisateur demande **un seul fichier** d'avancement → ce document.
7. L'utilisateur n'avait encore rien vérifié de l'étape 2 : checklist fournie ; ses `data.py` et `test_p04_data.py` reçus (16 tests verts côté agent) ; il n'avait pas `creditcard.csv` → procédure Kaggle / OpenML.
8. **Étape 2 validée sur les vraies données** : 284 807 lignes, 492 fraudes, découpage 384/56/52 fraudes sans fuite temporelle ; SHA-256 relevé (section 3).
9. Question `Time` posée ; **réponse : la garder** (T1).
10. **Étape 3 livrée** : `model.py`, `training.py`, `tests/test_p04_training.py` ; 44 tests verts côté agent ; 3 écarts au cahier détectés par les tests et mesures (T2, T3, T4) ; dimensionnement vérifié à taille réelle.
11. **Retour Windows de l'étape 3** : 43/44 passent. Le seul échec (`test_model_reloads_without_the_repository`) venait d'une assertion trop stricte sur le chemin du module (MLflow télécharge le modèle dans un dossier temporaire sous Windows) ; le rechargement hors dépôt, lui, fonctionnait. Assertion corrigée (`/code/projects/p04_fraud/model.py` en fin de chemin). Observation : le poste semble utiliser MLflow 3.x (voir section 7).
12. L'utilisateur confirme : **tous les tests passent sous Windows (44)** → étape 3 validée. Il n'a pas répondu à la question `pip show mlflow` (voir U6).
13. **Étape 4 livrée** : `components.py` (6 composants) et `tests/test_p04_components.py` (18 tests) ; 62 tests verts côté agent ; chaîne complète exécutée via `kfp.local` (code source généré par KFP).
14. **Reprise sur le poste Windows actuel (2026-11-30)** : les étapes 5 (`pipeline.py`, `run.py`, `test_p04_pipeline.py`) et 6 (`images/ml-base/Dockerfile`, `requirements.txt`, `.dockerignore`, `test_p04_image.py`) étaient déjà commitées depuis un autre PC. Dépendances manquantes installées dans `pipeline\mlops-env` (`pytest`, `lightgbm`, `imbalanced-learn`, `kfp-kubernetes`) → **94/94 tests verts**. Corrections pour ce poste : `.gitignore` créé, ligne parasite retirée de `pipeline.py`, URI MLflow par défaut corrigée vers `http://mlflow-mlflow.mlflow.svc.cluster.local:5000` dans `kfp_utils.py`, fallback `KFP_COOKIE` ajouté à `run.py`, port Kubeflow documenté sur `8081` (`8080` occupé par `AgentService`). Manifests (`manifests/pvc-fraud-data.yaml`, `manifests/pod-data-loader.yaml`), CI (`.github/workflows/ci.yml`) et `projects/p04_fraud/README.md` livrés.
15. **Exécution cluster & validation finale (2026-11-30 → 2026-12-01)** :
    - **Cluster Kubernetes Docker Desktop** : Kubeflow Pipelines `2.17.0` (`namespace: kubeflow`, UI/API exposé sur `http://localhost:8081`) et MLflow `3.14.0` (`namespace: mlflow`, `--serve-artifacts` + `helm upgrade` avec `--allowed-hosts` incluant `mlflow-mlflow.mlflow.svc.cluster.local:*` pour corriger le 403 DNS rebinding rencontré sur `p04-run-01`).
    - **Données sur PVC** : `fraud-data` (1 Go, Bound) chargé avec `creditcard.csv` (143,8 Mo) via `pod-data-loader` (`alpine:3.23`).
    - **Profil de ressources `local`** ajouté dans `projects/p04_fraud/pipeline.py` (`MLOPS_RESOURCE_PROFILE=local`, `train_strategy` à 2 CPU / 1200M tout en conservant `standard` 4 CPU / 8G par défaut) + 2 tests unitaires ajoutés.
    - **Fix test `mlflow_env`** dans `tests/test_p04_training.py` (`yield` + reset `mlflow.set_tracking_uri("")`) → suite complète **`97 passed, 0 failed`** en 3m32s.
    - **Exécution pipeline KFP `p04-run-02`** (workflow `p04-fraud-kqnmc`, `kfp_run_id=05882375-d3f9-48f5-b937-39729c2135b2`) : **`Succeeded`** en ~7m47s (`ingest-validate` → `temporal-split` → `train-strategy` ×2 → `pick-and-register` → `gate`).
    - **Résultats MLflow (`equipe-ml/p04-fraud`)** :
      - `smote` (`17a07531c3f642c6a164bb6561dbf5cc`, `selected=true`) : `val_pr_auc = 0.8524` (seuil `0.5621`, `val_precision = 0.9000`, `val_recall = 0.8036`), `test_pr_auc = 0.7756` (`test_precision = 0.8125`, `test_recall = 0.7500`), artefacts `splits_summary.json`, `val_pr_curve.png`, `test_pr_curve.png`.
      - `class_weight` (`36c0ee161f8a4be6aeb9a077a0b60a2c`, `selected=false`) : `val_pr_auc = 0.0064` (pas de `test_pr_auc`).
      - Modèle `p04-fraud-clf` version `1` promu **`champion`** (`validated_by=kfp-pipeline`), rechargement `models:/p04-fraud-clf@champion` vérifié.
    - **GitHub** : tout commité et poussé sur `origin/master`.
