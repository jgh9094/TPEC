##########################################################################################
#
# CASH (Combined Algorithm Selection and Hyperparameter optimization) EA 4 AutoML.
#
# Evolves a full scikit-learn pipeline:
# feature scaling -> feature engineering -> feature selection -> predictor.
#
# Each of the four nodes is an evolved decision (which component, plus its hyperparameters).
# EA executes the following workflow:
# - tournament selection
# - per-offspring random mutation/crossover
# - TPE-guided selection of the best candidate offspring against an evaluated archive.
#
# Things to note:
#   * the genotype is a nested pipeline candidate (see Source/CASH/individual.py)
#   * variation acts on both the component CHOICE at a node (structural) and that
#     component's parameters (parametric);
#   * TPE is the pipeline-aware CASH_TPE (Source/CASH/tpe.py), which scores per-node component
#     evidence, a joint-architecture correction, and architecture-conditioned parameter evidence
#     (falling back to component-level parameter models pooled across architectures);
#   * evaluation builds a real scikit-learn pipeline, skipping any node whose component is
#     "passthrough".
#
##########################################################################################

import numpy as np
import copy as cp
import os
import time
import json
from datetime import datetime
import pandas as pd
import ray

from typeguard import typechecked
from typing import Any, Dict, List, Optional, Tuple

from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, r2_score, log_loss, root_mean_squared_error
from sklearn.preprocessing import (
    MinMaxScaler, RobustScaler, StandardScaler, MaxAbsScaler, Normalizer,
    KBinsDiscretizer, Binarizer, QuantileTransformer, PowerTransformer,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, FastICA
from sklearn.cluster import FeatureAgglomeration
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.feature_selection import SelectFwe, SelectPercentile, VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVC, SVR, LinearSVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.linear_model import (
    LogisticRegression, PassiveAggressiveClassifier, SGDClassifier,
    SGDRegressor, Ridge, Lasso, ElasticNet, Lars, LassoLars, BayesianRidge, ARDRegression, TheilSenRegressor,
)
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
    AdaBoostRegressor, BaggingRegressor, HistGradientBoostingRegressor,
)
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBRegressor

from Source.Base.base_ea import BaseEA, write_text_atomic
from Source.Base.individual import Individual
from Source.Base.model_param_space import DataContext
from Source.CASH.individual import CASHIndividual
from Source.CASH.tpe import CASH_TPE, PipelineSpace, Candidate
from Source.CASH.archive import CASHArchive
from Source.Base.archive import (
    ArchiveEntry,
    RANDOM_CONSTRUCTION, TPE_CONSTRUCTION,
    MUTATION_OPERATION, CROSSOVER_OPERATION, CROSSOVER_MUTATION_OPERATION,
)

from Source.ML.scaler import SCALERS
from Source.ML.transformer import TRANSFORMERS
from Source.ML.selector import SELECTORS
from Source.ML.classifiers import CLASSIFIERS, AnyLabelXGBClassifier
from Source.ML.regressor import REGRESSORS, FractionalLars, FractionalOMP
from Source.ML.complexity import calculate_model_complexity

# Component available at a node when its step is skipped. Represented as a literal string
# with an empty parameter space (matches the Source/ML registries' convention).
PASSTHROUGH = "passthrough"
# Ordered pipeline nodes: (node_name, ModelParams-class registry, whether "passthrough" is
# an allowed component). Order defines the pipeline execution order and the architecture-key
# order used by CASH_TPE. The predictor node is mandatory, so it does not allow passthrough.
PIPELINE_NODES = (
    ("feature_scaling", SCALERS, True),
    ("feature_engineering", TRANSFORMERS, True),
    ("feature_selection", SELECTORS, True),
    ("predictor", CLASSIFIERS, False),
)


# Feature-preprocessing components (scaling / engineering / selection) shared by both task
# types. Maps each component's identifier (its ModelParams.get_model_type()) to the scikit-learn
# estimator class it builds. Keys must stay in sync with the get_model_type() strings of the
# Source/ML registries.
PREPROCESSING_CLASSES = {
    # feature scaling
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
    "StandardScaler": StandardScaler,
    "MaxAbsScaler": MaxAbsScaler,
    "Normalizer": Normalizer,
    # feature engineering
    "KBinsDiscretizer": KBinsDiscretizer,
    "Binarizer": Binarizer,
    "PCA": PCA,
    "FastICA": FastICA,
    "FeatureAgglomeration": FeatureAgglomeration,
    "Nystroem": Nystroem,
    "RBFSampler": RBFSampler,
    "QuantileTransformer": QuantileTransformer,
    "PowerTransformer": PowerTransformer,
    # feature selection
    "SelectFwe": SelectFwe,
    "SelectPercentile": SelectPercentile,
    "VarianceThreshold": VarianceThreshold,
}

# Predictor-node component -> scikit-learn estimator, one table per task type. The preprocessing
# components are shared; only the predictor family differs (classifiers vs. regressors). Note the
# kernel-SVM identifier differs by task -- "KSVC" (classification) vs. "SVR" (regression) -- and the linear
# models differ too (the regression ids are RIDGE, LASSO, ...), so the two tables share the tree, boosting, KNN,
# MLP, SGD, bagging and decision-tree identifiers only.
COMPONENT_CLASSES = {
    **PREPROCESSING_CLASSES,
    "RF": RandomForestClassifier,
    "ET": ExtraTreesClassifier,
    "KSVC": SVC,
    "GB": GradientBoostingClassifier,
    "KNN": KNeighborsClassifier,
    "MLP": MLPClassifier,
    "XGB": AnyLabelXGBClassifier,
    "LR": LogisticRegression,
    "BAG": BaggingClassifier,
    "DT": DecisionTreeClassifier,
    "LSVC": LinearSVC,
    "SGD": SGDClassifier,
    "GNB": GaussianNB,
    "BNB": BernoulliNB,
    "MNB": MultinomialNB,
    "ADA": AdaBoostClassifier,
    "QDA": QuadraticDiscriminantAnalysis,
    "PA": PassiveAggressiveClassifier,
    "LDA": LinearDiscriminantAnalysis,
    "HGB": HistGradientBoostingClassifier,
    "LGBM": LGBMClassifier,
    "GPC": GaussianProcessClassifier,
}
COMPONENT_CLASSES_REGRESSION = {
    **PREPROCESSING_CLASSES,
    "RF": RandomForestRegressor,
    "ET": ExtraTreesRegressor,
    "SVR": SVR,
    "GB": GradientBoostingRegressor,
    "KNN": KNeighborsRegressor,
    "MLP": MLPRegressor,
    "XGB": XGBRegressor,
    "SGD": SGDRegressor,
    "BAG": BaggingRegressor,
    "DT": DecisionTreeRegressor,
    "LSVR": LinearSVR,
    "ADA": AdaBoostRegressor,
    "HGB": HistGradientBoostingRegressor,
    "LGBM": LGBMRegressor,
    "GPR": GaussianProcessRegressor,
    "RIDGE": Ridge,
    "LASSO": Lasso,
    "EN": ElasticNet,
    "LARS": FractionalLars,
    "LLARS": LassoLars,
    "OMP": FractionalOMP,
    "BR": BayesianRidge,
    "ARD": ARDRegression,
    "TS": TheilSenRegressor,
}

# Predictors that take an n_jobs argument and would otherwise use every core of the node. Each fold is already
# one Ray task, so each of these runs single-threaded. SGDRegressor has no n_jobs, so the regression set leaves it out.
SINGLE_JOB_CLASSIFIERS = ("XGB", "BAG", "LR", "SGD", "LGBM")
SINGLE_JOB_REGRESSORS = ("XGB", "BAG", "LGBM", "TS")


def build_estimator(component_name: str, eval_kwargs: Dict[str, Any], classification: bool):
    """
    Instantiate the scikit-learn estimator for a single pipeline node from its component name
    and the kwargs produced by that component's ``eval_parameters``.

    The predictor family is chosen by ``classification`` (classifier vs. regressor table); the
    shared preprocessing components resolve identically in either table. A few components need
    light post-processing that their ``eval_parameters`` leaves for the construction site
    (mirroring how Source/HPO/cv_evaluation.py builds the HPO estimators):
      * ``MLP`` -- ``eval_parameters`` already returns ``hidden_layer_sizes`` (the first ``n_hidden_layers``
        widths), so it is built like any other component (MLPClassifier or MLPRegressor).
      * ``KSVC`` -- ``probability=True`` is required so the classification pipeline predictor can
        expose ``predict_proba`` for ROC-AUC scoring.
      * ``SVR`` -- the regression kernel-SVM predictor, built directly from its kwargs.
      * ``XGB`` -- ``n_jobs=1``, since each candidate fold is one Ray task; xgboost would otherwise
        use every core on the node. The classifier also accepts any label coding (see
        AnyLabelXGBClassifier).
      * ``BAG``, ``LR``, ``SGD``, ``LGBM`` (classification) and ``BAG``, ``LGBM``, ``TS`` (regression) -- ``n_jobs=1``
        for the same reason as ``XGB``: each fold is already one Ray task, and these estimators would otherwise fan
        out over every core on the node. The sets are in SINGLE_JOB_CLASSIFIERS and SINGLE_JOB_REGRESSORS.
      * ``LSVC``, ``PA`` -- built as plain LinearSVC / PassiveAggressiveClassifier. Neither has ``predict_proba``,
        so a classification run cannot score them; ``_build_pipeline_space`` leaves them out (NO_PROBA_CLASSIFIERS).

    Args:
        component_name (str): The component identifier (its ModelParams.get_model_type()).
        eval_kwargs (Dict[str, Any]): The scikit-learn kwargs from ``eval_parameters``.
        classification (bool): Whether this pipeline is a classification (True) or regression
            (False) task; selects the predictor estimator table.

    Returns:
        A ready-to-fit scikit-learn estimator instance.
    """
    kwargs = dict(eval_kwargs)
    single_job = SINGLE_JOB_CLASSIFIERS if classification else SINGLE_JOB_REGRESSORS
    if component_name in single_job:
        kwargs["n_jobs"] = 1
    if component_name == "KSVC":
        return SVC(**kwargs, probability=True)
    if component_name == "SVR":
        return SVR(**kwargs)
    table = COMPONENT_CLASSES if classification else COMPONENT_CLASSES_REGRESSION
    return table[component_name](**kwargs)


# Classifiers without predict_proba. The classification objectives (log loss, ROC-AUC) need probabilities, so these
# are left out of the default (empty) predictor allow-list, and naming one in the allow-list is an error.
NO_PROBA_CLASSIFIERS = frozenset({"LSVC", "PA"})


# Node whose evolved scaler must respect the numeric/categorical split (School-B scaling).
SCALING_NODE = PIPELINE_NODES[0][0]  # "feature_scaling"
# Predictor node -- the mandatory final step. Its component registry is task-dependent
# (CLASSIFIERS for classification, REGRESSORS for regression); see _build_pipeline_space.
PREDICTOR_NODE = PIPELINE_NODES[-1][0]  # "predictor"


def assemble_steps(
    pipeline_steps: List[Tuple[str, str, Dict[str, Any]]],
    scale_cols: Optional[List[int]],
    classification: bool,
) -> List[Tuple[str, Any]]:
    """
    Turn a candidate's resolved ``(node_name, component_name, eval_kwargs)`` triples into concrete
    ``(name, estimator)`` scikit-learn Pipeline steps, dropping any node whose component is
    ``PASSTHROUGH`` (no identity step inserted).

    The ``feature_scaling`` node gets School-B handling so a scaler never distorts one-hot dummies:
      * ``scale_cols is None`` -- the base-preprocessed matrix is entirely numeric, so the evolved
        scaler is applied bare to the whole matrix.
      * ``scale_cols`` is a non-empty index list -- the matrix also holds columns that must NOT be
        scaled (one-hot dummies / unlisted passthrough columns), so the scaler is wrapped in a
        ColumnTransformer that scales ONLY those numeric indices and passes the rest through
        untouched, preserving their information.
      * ``scale_cols`` is empty -- there are no numeric columns to scale, so the scaling step is
        skipped entirely.

    Args:
        pipeline_steps: Ordered (node_name, component_name, eval_kwargs) per node.
        scale_cols: Numeric column indices the scaler may touch (see above), or None for an
            all-numeric matrix.
        classification: Whether the pipeline is a classification (True) or regression (False)
            task; forwarded to ``build_estimator`` to pick the predictor estimator table.

    Returns:
        List[Tuple[str, Any]]: The concrete (name, estimator) Pipeline steps.
    """
    steps: List[Tuple[str, Any]] = []
    for node_name, component_name, eval_kwargs in pipeline_steps:
        if component_name == PASSTHROUGH:
            continue
        estimator = build_estimator(component_name, eval_kwargs, classification)
        if node_name == SCALING_NODE and scale_cols is not None:
            if len(scale_cols) == 0:
                continue  # no numeric columns exist -> nothing for the scaler to do
            # scale only the numeric columns; leave one-hot dummies (and any other columns) as-is
            estimator = ColumnTransformer(
                [("scale", estimator, scale_cols)], remainder="passthrough"
            )
        steps.append((node_name, estimator))
    return steps


# Classification objectives the EA can maximize. "roc_auc" is the original behaviour (the default).
# "log_loss" maximizes the NEGATIVE mean log loss, so higher is better for both.
OBJECTIVES = ("roc_auc", "log_loss")
# Regression objectives. "rmse" maximizes the NEGATIVE RMSE (AMLB's regression metric); "r2" maximizes R^2
# (the original regression behaviour). Both are maximized, so higher is better.
REGRESSION_OBJECTIVES = ("rmse", "r2")


def classification_score(y_true, proba, objective: str, binary_class: bool, labels) -> float:
    """
    The maximized classification score for one set of predicted probabilities.

    ``roc_auc``: ROC-AUC (positive-class column for binary; one-vs-one over ``labels`` for multi-class).
    ``log_loss``: the NEGATIVE log loss, so higher is better.

    Log loss is always computed with ``labels`` so that a fold missing a rare class does not change the
    column count; the full ``predict_proba`` matrix is passed (both columns for binary).

    Args:
        y_true: The true labels of the scored rows.
        proba: The predicted class probabilities, columns ordered as ``labels``.
        objective (str): One of OBJECTIVES.
        binary_class (bool): Whether the task has exactly two classes.
        labels: All possible class labels.

    Returns:
        float: The score (higher is better).
    """
    if objective == "roc_auc":
        if binary_class:
            return float(roc_auc_score(y_true, proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class="ovo", labels=labels))
    if objective == "log_loss":
        return -float(log_loss(y_true, proba, labels=labels))
    raise ValueError(f"unknown objective {objective!r}")


def regression_score(y_true, y_pred, objective: str) -> float:
    """
    The maximized regression score for one set of predictions (higher is better).

    ``r2``: R^2 (sklearn ``r2_score``). ``rmse``: the NEGATIVE root mean squared error.

    Args:
        y_true: The true target values of the scored rows.
        y_pred: The predicted values, aligned with ``y_true``.
        objective (str): One of REGRESSION_OBJECTIVES.

    Returns:
        float: The score (higher is better).
    """
    if objective == "r2":
        return float(r2_score(y_true, y_pred))
    if objective == "rmse":
        return -float(root_mean_squared_error(y_true, y_pred))
    raise ValueError(f"unknown regression objective {objective!r}")


@ray.remote
def cv_pipeline_classification(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validate: np.ndarray,
    y_validate: np.ndarray,
    pipeline_steps: List[Tuple[str, str, Dict[str, Any]]],
    scale_cols: Optional[List[int]],
    id: int,
    binary_class: bool,
    labels: np.ndarray,
    objective: str = "roc_auc",
) -> Tuple[int, float, float, float]:
    """
    Build a scikit-learn Pipeline from a candidate's resolved genotype and evaluate one CV fold
    for a CLASSIFICATION task (scored by ``objective``: ROC-AUC, or negative log loss).

    ``pipeline_steps`` is the candidate processed into an ordered list of
    ``(node_name, component_name, eval_kwargs)`` -- one entry per pipeline node, in execution
    order. As the steps are processed, any node whose component is ``"passthrough"`` is simply
    OMITTED (no identity step is inserted); every other node contributes a real estimator built
    via ``build_estimator``. The predictor node is mandatory, so the assembled pipeline always
    ends in a classifier exposing ``predict_proba``.

    Called once per (candidate, fold) pair -- i.e. 5 times per candidate under 5-fold CV -- with
    that fold's preprocessed train/validation arrays.

    Args:
        X_train, y_train: The fold's training partition (preprocessed upstream).
        X_validate, y_validate: The fold's validation partition (preprocessed upstream).
        pipeline_steps: Ordered (node_name, component_name, eval_kwargs) per node.
        scale_cols: Numeric column indices the feature_scaling scaler may touch (School-B
            scaling), or None when the matrix is entirely numeric. See ``assemble_steps``.
        id: Identifier of the candidate this fold belongs to (echoed back for accumulation).
        binary_class: True for binary classification (ROC-AUC on the positive column),
            False for multi-class (one-vs-one ROC-AUC over ``labels``).
        labels: All possible class labels (used for the multi-class ROC-AUC and for log loss).
        objective (str): The score to compute on each split: "roc_auc" (default) or "log_loss"
            (negative mean log loss). See ``classification_score``.

    Returns:
        Tuple[int, float, float, float]: (id, training_score, validation_score, status) where
        status is 1.0 on success and -1.0 if pipeline construction/fit/scoring raised.
    """
    try:
        # process the genotype into pipeline steps (omitting passthrough nodes; the scaler is
        # made numeric-column-aware when categorical dummies are present -- see assemble_steps)
        steps = assemble_steps(pipeline_steps, scale_cols, classification=True)
        model = Pipeline(steps)
        model.fit(X_train, y_train)

        train_proba = model.predict_proba(X_train)
        val_proba = model.predict_proba(X_validate)
        train_acc = classification_score(y_train, train_proba, objective, binary_class, labels)
        val_acc = classification_score(y_validate, val_proba, objective, binary_class, labels)
        return id, train_acc, val_acc, 1.0

    except Exception as e:
        print(f"Error in cv_pipeline_classification: {e}")
        return id, 0.0, 0.0, -1.0


@ray.remote
def cv_pipeline_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validate: np.ndarray,
    y_validate: np.ndarray,
    pipeline_steps: List[Tuple[str, str, Dict[str, Any]]],
    scale_cols: Optional[List[int]],
    id: int,
    binary_class: Optional[bool] = None,
    labels: Optional[np.ndarray] = None,
    objective: str = "rmse",
) -> Tuple[int, float, float, float]:
    """
    Build a scikit-learn Pipeline from a candidate's resolved genotype and evaluate one CV fold
    for a REGRESSION task (scored by ``objective``: negative RMSE, or R^2).

    Structurally identical to ``cv_pipeline_classification`` -- the same ``assemble_steps`` builds
    the pipeline (omitting passthrough nodes) -- but the assembled pipeline ends in a regressor and
    is scored with ``model.predict`` + ``regression_score`` instead of ``predict_proba`` + ROC-AUC or
    log loss. The target is used as-is: pre-scale/transform ``y`` upstream if the chosen predictor needs it.

    ``binary_class`` and ``labels`` are accepted only so the Ray call site can stay uniform with the
    classification task; they are unused here.

    Args:
        X_train, y_train: The fold's training partition (preprocessed upstream).
        X_validate, y_validate: The fold's validation partition (preprocessed upstream).
        pipeline_steps: Ordered (node_name, component_name, eval_kwargs) per node.
        scale_cols: Numeric column indices the feature_scaling scaler may touch (School-B
            scaling), or None when the matrix is entirely numeric. See ``assemble_steps``.
        id: Identifier of the candidate this fold belongs to (echoed back for accumulation).
        binary_class: Ignored (present for a uniform call site with the classification task).
        labels: Ignored (present for a uniform call site with the classification task).
        objective (str): The score to compute on each split: "rmse" (default, negative RMSE) or
            "r2". See ``regression_score``.

    Returns:
        Tuple[int, float, float, float]: (id, training_score, validation_score, status) where
        status is 1.0 on success and -1.0 if pipeline construction/fit/scoring raised.
    """
    try:
        # process the genotype into pipeline steps (omitting passthrough nodes; the scaler is
        # made numeric-column-aware when categorical dummies are present -- see assemble_steps)
        steps = assemble_steps(pipeline_steps, scale_cols, classification=False)
        model = Pipeline(steps)
        model.fit(X_train, y_train)

        train_score = regression_score(y_train, model.predict(X_train), objective)
        val_score = regression_score(y_validate, model.predict(X_validate), objective)
        return id, train_score, val_score, 1.0

    except Exception as e:
        print(f"Error in cv_pipeline_regression: {e}")
        return id, 0.0, 0.0, -1.0


# Columns CASH appends to checkpoints.csv after the shared ones (see BaseEA.checkpoint_columns). ``tpe_ready``
# describes how the TPE was used in that generation, not the pipelines' quality. The rest report the refit
# best model under both metrics (ROC-AUC and log loss, whatever the objective) and the class-prior baselines.
# They are NaN for regression, and for a refit that failed.
CASH_CHECKPOINT_COLUMNS = ["tpe_ready", "train_roc_auc", "test_roc_auc", "train_log_loss", "test_log_loss",
                           "train_prior_log_loss", "test_prior_log_loss", "validation_prior_log_loss"]
# Regression columns: the refit RMSE and R^2 of the best model, and the mean-predictor
# RMSE baselines (train, test, and the mean over the CV folds). Written after ``tpe_ready``; NaN for a refit
# that failed. Classification keeps CASH_CHECKPOINT_COLUMNS.
REGRESSION_CHECKPOINT_COLUMNS = ["train_rmse", "test_rmse", "train_r2", "test_r2",
                                 "train_prior_rmse", "test_prior_rmse", "validation_prior_rmse"]


@typechecked
class EA(BaseEA):
    """
    CASH EA: evolves full scikit-learn pipelines with random variation and TPE-guided selection
    of the best candidate offspring.
    Extends BaseEA with pipeline-aware (structural + parametric) mutation and crossover.
    """

    def __init__(self,
                 seed: int,
                 pop_size: int,
                 cores: int,
                 mut_prob: float,
                 tpe_offspring: float,
                 tournament_size: int,
                 num_offspring: int,
                 crossover_prob: float,
                 scalers: Optional[List[str]] = None,
                 transformers: Optional[List[str]] = None,
                 selectors: Optional[List[str]] = None,
                 predictors: Optional[List[str]] = None,
                 component_mut_prob: float = 0.1,
                 gamma: float = 0.0,
                 classification: bool = True,
                 objective: str = "roc_auc",
                 tpe_factorize_structure: bool = True,
                 tpe_joint_weight: float = 1.0,
                 tpe_component_fallback: bool = True,
                 dedup_offspring: bool = True,
                 checkpoint_every_generation: bool = True,
                 dedup_by_kwargs: bool = True) -> None:
        """
        Initializes the CASH EA.

        Args:
            seed (int): Random seed for reproducibility.
            pop_size (int): Population size for the evolutionary algorithm.
            cores (int): Number of CPU cores to use for parallel evaluation.
            mut_prob (float): Per-parameter (gene-level) mutation probability.
            tpe_offspring (float): TPE offspring probability: the probability that an offspring is
                chosen by the TPE from ``num_offspring`` candidate siblings. Otherwise a single
                unguided candidate is used.
            tournament_size (int): Tournament size for parent selection.
            num_offspring (int): Number of pseudo-offspring generated per TPE-guided step
                (the most promising is chosen by TPE).
            crossover_prob (float): Probability an offspring is produced by crossover vs. mutation.
            scalers (Optional[List[str]]): Component identifiers (``get_model_type()`` names) the
                evolution may use at the feature_scaling node. An empty list or None means "use the
                full registered set" for that step. Lets a user restrict which models each pipeline
                stage may draw from. Unknown names raise at pipeline-space construction.
            transformers (Optional[List[str]]): Allowed components at the feature_engineering node
                (empty/None -> full set). See ``scalers``.
            selectors (Optional[List[str]]): Allowed components at the feature_selection node
                (empty/None -> full set). See ``scalers``.
            predictors (Optional[List[str]]): Allowed components at the predictor node
                (empty/None -> full set). See ``scalers``.
            component_mut_prob (float): Probability a node's COMPONENT is resampled (structural
                mutation) during a mutation step; otherwise only that component's parameters are
                randomly resampled.
            gamma (float): Fraction of history treated as "good" by TPE.
            classification (bool): Whether the pipeline optimizes a classification task (True,
                scored by ``objective``) or a regression task (False, scored by ``objective``). Selects the
                predictor node's component registry (CLASSIFIERS vs. REGRESSORS) and the
                CV/test scoring path. Defaults to True.
            objective (str): The score the EA maximizes. For classification, one of ``OBJECTIVES``:
                ``"roc_auc"`` (default) maximizes ROC-AUC. ``"log_loss"`` maximizes the NEGATIVE mean
                log loss, so higher is still better and selection, the best tracking and the TPE need no
                change. Errored pipelines get 0.0 under ROC-AUC and -inf under log loss (the worst value).
                For regression, one of ``REGRESSION_OBJECTIVES``: ``"rmse"`` maximizes the NEGATIVE mean
                RMSE; ``"r2"`` maximizes R^2. Errored regression pipelines get -inf. Whatever the objective,
                the checkpoints also record the other metrics and the baselines (see load_data_pd).
            tpe_factorize_structure (bool): Forwarded to CASH_TPE ``factorize_structure`` -- add
                per-node component log-ratios to the structure score. Defaults to True.
            tpe_joint_weight (float): Forwarded to CASH_TPE ``joint_weight`` -- weight on the
                joint-architecture log-ratio. Defaults to 1.0.
            tpe_component_fallback (bool): Forwarded to CASH_TPE ``component_fallback`` -- fall
                back to (node, component) parameter models pooled across architectures. Defaults
                to True. ``tpe_factorize_structure=False, tpe_component_fallback=False`` (with
                ``tpe_joint_weight=1.0``) reproduces the original joint-architecture-only TPE.
            dedup_offspring (bool): Avoid producing pipelines that were already evaluated (in the
                archive) or already produced earlier in the same generation. On a TPE roll, such
                siblings are dropped before ranking; on a non-TPE roll, the candidate is redrawn
                (up to ``num_offspring`` attempts); the initial population is drawn without
                repeats. If every attempt is a repeat, one is kept anyway and counted in
                ``self.redundant_offspring``. Defaults to True.
            dedup_by_kwargs (bool): Decide whether two pipelines are the same from what their components pass to
                scikit-learn (the phenotype key of ``_genome_key``: each node's ``eval_parameters`` output with
                ``random_state=None``) instead of from the raw genes. Genes a component does not use (an MLP width
                beyond ``n_hidden_layers``, ``max_samples`` with ``bootstrap='False'``, and so on) then no longer make
                a new pipeline, so a mutation that changes only such a gene is not evaluated again. Archive entries
                keep their full genomes. False gives the old genotype key. Defaults to True.
            checkpoint_every_generation (bool): Record the best-so-far pipeline's train/validation/test
                performance in ``checkpoints.csv`` after the initial population and after every
                generation (see ``BaseEA._checkpoint``). Reporting only; the search never reads it.
                Defaults to True.

        Note:
            The per-step allow-lists restrict only the concrete estimators; the parameter-free
            ``passthrough`` option (where a node permits it) is always available regardless.
        """
        # initialize the base class
        super().__init__(
            seed=seed,
            pop_size=pop_size,
            cores=cores,
            mut_prob=mut_prob,
            crossover_prob=crossover_prob,
            classification=classification,  # classification (ROC-AUC or log loss) or regression (R^2)
            checkpoint_every_generation=checkpoint_every_generation,
        )

        # CASH-specific validation
        assert 0.0 <= component_mut_prob <= 1.0, "Component mutation probability must be between 0 and 1."
        self.component_mut_prob = component_mut_prob

        # the score the EA maximizes (see the ``objective`` argument): a classification objective from
        # OBJECTIVES, or a regression objective from REGRESSION_OBJECTIVES
        if classification:
            assert objective in OBJECTIVES, f"objective must be one of {OBJECTIVES}, got {objective!r}."
        else:
            assert objective in REGRESSION_OBJECTIVES, \
                f'regression takes objective "rmse" or "r2" (one of {REGRESSION_OBJECTIVES}), got {objective!r}.'
        self.objective = objective
        if classification and objective == "log_loss":
            self.metric_name = "NegLogLoss"  # only used in the per-pipeline log line in evaluation
        elif not classification:
            self.metric_name = "NegRMSE" if objective == "rmse" else "R2"

        # class-prior baselines (classification) or mean-predictor RMSE baselines (regression), and the refit
        # metrics: set in load_data_pd and model_test_evaluation (see _checkpoint_extra_fields); None until then
        self.train_prior_log_loss: Optional[float] = None
        self.test_prior_log_loss: Optional[float] = None
        self.validation_prior_log_loss: Optional[float] = None
        self.train_prior_rmse: Optional[float] = None
        self.test_prior_rmse: Optional[float] = None
        self.validation_prior_rmse: Optional[float] = None
        self._refit_metrics: Optional[Dict[str, float]] = None

        # per-step allow-lists of component identifiers the evolution may use (empty -> full set for
        # that step). Keyed by node name so _build_pipeline_space can filter each registry. None is
        # normalized to [] so an empty list and an omitted argument both mean "use every component".
        self.allowed_components: Dict[str, List[str]] = {
            "feature_scaling": scalers or [],
            "feature_engineering": transformers or [],
            "feature_selection": selectors or [],
            "predictor": predictors or [],
        }

        # EA parameters
        self.tournament_size = tournament_size
        self.num_offspring = num_offspring

        # TPE-related parameters
        self.tpe_offspring = tpe_offspring
        self.gamma = gamma
        # CASH_TPE scoring options (see Source/CASH/tpe.md); the TPE itself is built in load_data_pd
        self.tpe_factorize_structure = tpe_factorize_structure
        self.tpe_joint_weight = tpe_joint_weight
        self.tpe_component_fallback = tpe_component_fallback
        # redundant-offspring filtering (see _is_novel / _tpe_or_explore)
        self.dedup_offspring = dedup_offspring
        # pipeline identity: the phenotype key (what the components pass to scikit-learn) or the raw genotype
        self.dedup_by_kwargs = dedup_by_kwargs
        # canonical keys of offspring already produced in the current generation (not yet archived)
        self._generation_keys: set = set()
        # offspring kept even though every attempt was a repeat (only possible with dedup on)
        self.redundant_offspring = 0
        # whether the most recent TPE fit succeeded; refreshed once per generation by
        # generate_offspring and read by the variation operators to gate TPE-guided variation
        self.tpe_ready = False

        # numeric column indices (in the base-preprocessed matrix) the evolved scaler may touch;
        # None when every column is numeric (scaler applies to the whole matrix). Set in load_data_pd.
        self.scale_cols: Optional[List[int]] = None

        # deferred until load_data_pd (all require the dataset-derived DataContext)
        self.data_ctx: Optional[DataContext] = None
        self.pipeline_space: Optional[PipelineSpace] = None      # {node: {component: param_space}}
        self.operators: Optional[dict] = None                    # {node: {component: ModelParams or None}}
        self.node_names: Optional[Tuple[str, ...]] = None
        self.tpe: Optional[CASH_TPE] = None

        # full provenance archive of every evaluated individual (generation, construction, ei,
        # error, genome, performances); built in load_data_pd, saved by save_results, and fed
        # (deduplicated by genome key) to the TPE surrogate. This is the single source of history.
        self.eval_archive: Optional[CASHArchive] = None
        self.hard_eval_count = 0
        self.best_perf = float("-inf")
        # archive entry currently held as the best-so-far; re-drawn (with the archive's tie-break)
        # only when a generation strictly improves ``best_perf``, so ties found later never replace it
        self.best_entry: Optional[ArchiveEntry] = None
        # final selected result (architecture + genotype + train/val/test + complexity), populated
        # at the end of evolve() from the held ``best_entry`` and consumed by save_results()
        self.best_result: Optional[Dict[str, Any]] = None

        return

    def load_data_pd(self,
                     data: pd.DataFrame,
                     target_label: str,
                     train_p: float,
                     one_hot_cols: Optional[List[str]] = None,
                     scalar_cols: Optional[List[str]] = None,
                     n_folds: int = 5,
                     split_file: Optional[str] = None) -> None:
        """
        Loads data via the base class, then builds the (data-dependent) pipeline space and TPE.

        Several operators size their parameter bounds from the dataset (n_samples / n_features /
        n_classes via DataContext), so the pipeline space can only be constructed after the data
        is loaded.

        For classification, also computes the class-prior log loss (the score of predicting the training
        class frequencies) for the train and test sets and for the mean over the CV folds. These are the
        baselines of the log-loss skill score; each uses the training data of its own
        split, so no test or validation label reaches the baseline. For regression, the same three numbers are
        computed for the mean-predictor RMSE (see _compute_mean_baselines).

        Args:
            n_folds (int): Number of cross-validation folds to build (see BaseEA.load_data_pd).
                Defaults to 5.
            split_file (Optional[str]): Shared split file to load the train/test rows and CV folds from
                (see BaseEA.load_data_pd). None (default) builds the split here.
        """
        super().load_data_pd(data, target_label, train_p, one_hot_cols, scalar_cols, n_folds=n_folds,
                             split_file=split_file)

        assert self.X_train is not None, "Data must be loaded before building the pipeline space."
        if self.classification:
            self._compute_prior_baselines()
        else:
            self._compute_mean_baselines()
        # n_classes only shapes classifier spaces (e.g. GB's exponential loss); regression targets
        # have no classes, so labels is None there and n_classes is set to 0 (unused by regressors).
        n_classes = len(self.labels) if self.labels is not None else 0
        # cap n_samples at the smallest CV training fold: bounds that scale with training rows
        # must be realizable on every fold, since each model is fit on k-1 folds during CV.
        self.data_ctx = DataContext(
            n_samples=self.smallest_cv_train_size(),
            n_features=self.X_train.shape[1],
            n_classes=n_classes,
        )
        # Determine which columns the evolved scaler is allowed to touch. The CASH base preprocessor
        # lays the matrix out numeric-first, so the numeric block is the contiguous index range
        # [0, n_numeric). If the matrix also contains one-hot dummies or unlisted passthrough columns
        # (i.e. numeric columns don't cover every original feature), the scaler must scale ONLY that
        # numeric range and leave the rest untouched; otherwise the whole matrix is numeric and the
        # scaler applies bare (scale_cols = None).
        n_numeric = len(self.numerical_cols) if self.numerical_cols else 0
        has_protected_cols = n_numeric < self.X_train.shape[1]
        self.scale_cols = list(range(n_numeric)) if has_protected_cols else None

        self._build_pipeline_space()
        self.tpe = CASH_TPE(
            gamma=self.gamma,
            pipeline_space=self.pipeline_space,
            factorize_structure=self.tpe_factorize_structure,
            joint_weight=self.tpe_joint_weight,
            component_fallback=self.tpe_component_fallback,
        )

        # provenance archive of every evaluated pipeline, saved by save_results
        # the archive's key is _genome_key, which reads self.operators, so it is only called after load
        self.eval_archive = CASHArchive(key_fn=self._genome_key)

        return

    def _compute_prior_baselines(self) -> None:
        """
        Class-prior log loss for the train set, the test set, and the mean over the CV validation folds.

        A prior predicts, for every row, the class frequencies of the training rows it is compared with (the
        full training set for train and test, the fold's training part for each fold). These numbers are the
        best a model can do without features, so a skill score of 0 means "no better than the prior".
        """
        assert self.labels is not None and self.y_train is not None and self.y_test is not None
        assert self.cv_splits is not None

        def class_prior(y_fit: np.ndarray) -> np.ndarray:
            prior = np.array([np.mean(y_fit == c) for c in self.labels])
            assert np.all(prior > 0), "every class must appear in the training data it is estimated from"
            return prior

        prior = class_prior(self.y_train)
        self.train_prior_log_loss = float(
            log_loss(self.y_train, np.tile(prior, (len(self.y_train), 1)), labels=self.labels))
        self.test_prior_log_loss = float(
            log_loss(self.y_test, np.tile(prior, (len(self.y_test), 1)), labels=self.labels))

        fold_baselines = []
        for train_idx, val_idx in self.cv_splits:
            y_tr, y_va = self.y_train[train_idx], self.y_train[val_idx]
            fold_prior = class_prior(y_tr)
            fold_baselines.append(log_loss(y_va, np.tile(fold_prior, (len(y_va), 1)), labels=self.labels))
        self.validation_prior_log_loss = float(np.mean(fold_baselines))

    def _compute_mean_baselines(self) -> None:
        """
        Mean-predictor RMSE for the train set, the test set, and the mean over the CV validation folds.

        The regression counterpart of ``_compute_prior_baselines``: a predictor that always returns the mean of
        the training target. Train and test use the full training set's mean; each fold uses its own training
        part's mean. A skill score of 0 means "no better than the mean". All values
        are positive RMSEs.
        """
        assert self.y_train is not None and self.y_test is not None
        assert self.cv_splits is not None

        def mean_rmse(y_fit: np.ndarray, y_eval: np.ndarray) -> float:
            prediction = np.full(len(y_eval), float(np.mean(y_fit)))
            return float(root_mean_squared_error(y_eval, prediction))

        self.train_prior_rmse = mean_rmse(self.y_train, self.y_train)
        self.test_prior_rmse = mean_rmse(self.y_train, self.y_test)
        fold_baselines = [mean_rmse(self.y_train[train_idx], self.y_train[val_idx])
                          for train_idx, val_idx in self.cv_splits]
        self.validation_prior_rmse = float(np.mean(fold_baselines))

    def _build_pipeline_space(self) -> None:
        """
        Build the operator table and the TPE pipeline space from the Source/ML registries.

        For each node: instantiate every registered ModelParams class with the DataContext,
        keyed by its ``get_model_type()`` name, restrict it to the user's per-step allow-list
        (``self.allowed_components``; an empty list keeps the full registry), and (where allowed)
        add the parameter-free "passthrough" component. ``self.operators`` holds the live
        ModelParams objects (used for sampling/mutating that component's parameters; ``None`` for
        passthrough), while ``self.pipeline_space`` holds the lightweight
        ``{node: {component: param_space}}`` metadata that CASH_TPE consumes.

        For classification, the predictors without ``predict_proba`` (NO_PROBA_CLASSIFIERS) are left out of the
        default (empty) allow-list.

        Raises:
            ValueError: if a node's allow-list names a component the node's registry does not offer, or, for
                classification, a predictor without ``predict_proba``.
        """
        assert self.data_ctx is not None, "DataContext must be built before the pipeline space."

        operators: dict = {}
        pipeline_space: PipelineSpace = {}
        for node, registry, allow_passthrough in PIPELINE_NODES:
            # the predictor node's registry is task-dependent: classifiers for classification,
            # regressors for regression. The two registries share the tree, boosting, KNN, MLP, SGD, bagging and
            # decision-tree identifiers; the kernel SVM is "KSVC" vs. "SVR" and the linear models differ.
            # Preprocessing nodes are task-agnostic.
            if node == PREDICTOR_NODE and not self.classification:
                registry = REGRESSORS
            # empty allow-list means "use every registered component" for this step
            allowed = self.allowed_components.get(node, [])
            node_ops: dict = {}
            node_space: dict = {}
            for cls in registry:
                instance = cls(self.data_ctx)
                name = instance.get_model_type()
                if allowed and name not in allowed:
                    continue  # user restricted this step to a subset that excludes this component
                if node == PREDICTOR_NODE and self.classification and name in NO_PROBA_CLASSIFIERS:
                    if allowed:
                        raise ValueError(
                            f"Predictor '{name}' has no predict_proba, so it cannot be scored with "
                            f"'{self.objective}'. Remove it from the predictor allow-list."
                        )
                    continue  # the default (every registered predictor) skips it
                node_ops[name] = instance
                node_space[name] = instance.param_space
            # fail loudly if the user asked for a component this node cannot provide (typo / wrong step)
            if allowed:
                available = [cls(self.data_ctx).get_model_type() for cls in registry]
                unknown = [m for m in allowed if m not in available]
                if unknown:
                    raise ValueError(
                        f"Unknown component(s) {unknown} for node '{node}'. "
                        f"Available components: {available}."
                    )
            if allow_passthrough:
                node_ops[PASSTHROUGH] = None
                node_space[PASSTHROUGH] = {}
            operators[node] = node_ops
            pipeline_space[node] = node_space

        self.operators = operators
        self.pipeline_space = pipeline_space
        self.node_names = tuple(pipeline_space.keys())

        return

    # ------------------------------------------------------------------ candidate construction

    def _random_node_entry(self, node: str, rng: np.random.Generator) -> dict:
        """Pick a random component for ``node`` and sample its parameters (``{}`` for passthrough)."""
        components = list(self.operators[node].keys())
        name = str(rng.choice(components))
        ops = self.operators[node][name]
        params = {} if ops is None else ops.generate_random_parameters(rng)
        return {"name": name, "params": params}

    def _random_candidate(self, rng: np.random.Generator) -> Candidate:
        """Build a full random pipeline candidate (one component + params per node)."""
        return {node: self._random_node_entry(node, rng) for node in self.node_names}

    def _mutate_genotype(self, genotype: Candidate) -> Candidate:
        """
        Produce a new pipeline candidate by randomly mutating ``genotype``.

        Each node is mutated independently. With probability ``component_mut_prob`` the node
        undergoes STRUCTURAL mutation -- its component is resampled and fresh parameters drawn
        (a passthrough choice is possible where allowed). Otherwise the component is kept and its
        parameters are mutated PARAMETRICALLY: each gene is resampled uniformly from its full range
        (``mutate_parameters_random``, per-gene rate ``self.mut_prob``). A parameter-free component
        (passthrough or default-only operator) simply keeps its empty parameter dict.
        """
        child: Candidate = {}
        for node in self.node_names:
            entry = genotype[node]
            if self.rng.random() < self.component_mut_prob:
                # structural mutation: resample the component and its parameters
                child[node] = self._random_node_entry(node, self.rng)
            else:
                # parametric mutation: keep the component, mutate its parameters
                name = entry["name"]
                ops = self.operators[node][name]
                if ops is None:
                    params: dict = {}
                else:
                    params = ops.mutate_parameters_random(cp.deepcopy(entry["params"]), self.mut_prob, self.rng)
                child[node] = {"name": name, "params": params}
        return child

    def _crossover_child(self, parent_a: Individual, parent_b: Individual) -> Tuple[Candidate, str]:
        """
        Produce a single recombined child genotype: uniform (per-node) crossover of the two
        parents, then (with probability ``self.mut_prob``) a random mutation (structural + parametric
        via ``_mutate_genotype``).

        Also reports the variation operator for THIS candidate: ``CROSSOVER_MUTATION_OPERATION`` if
        the mutation gate fired, else ``CROSSOVER_OPERATION``. This is per-candidate because a TPE
        roll generates several candidates (each rolling the gate independently) and only the chosen
        one's operator is recorded.

        Args:
            parent_a (Individual): The first parent.
            parent_b (Individual): The second parent.

        Returns:
            Tuple[Candidate, str]: The recombined child's pipeline genotype and its variation operator.
        """
        child = self._uniform_crossover(parent_a, parent_b)

        # offspring-level mutation gate: with probability mut_prob, mutate the crossover child
        if self.rng.random() < self.mut_prob:
            child = self._mutate_genotype(child)
            return child, CROSSOVER_MUTATION_OPERATION
        return child, CROSSOVER_OPERATION

    def _uniform_crossover(self, parent_a: Individual, parent_b: Individual) -> Candidate:
        """
        Uniform per-node recombination: for each pipeline node, the offspring inherits that node's
        component AND its parameters wholesale from either parent with equal probability. Nodes are
        recombined as a unit (component + params kept together) so the child never pairs one
        component's name with another's parameters. Returns the recombined genotype (no mutation).

        Args:
            parent_a (Individual): The first parent.
            parent_b (Individual): The second parent.

        Returns:
            Candidate: The recombined pipeline genotype.
        """
        genotype_a = parent_a.get_genotype()
        genotype_b = parent_b.get_genotype()
        assert genotype_a.keys() == genotype_b.keys(), "Parents must share the same pipeline nodes for crossover."

        return {
            node: cp.deepcopy(genotype_a[node] if self.rng.random() < 0.5 else genotype_b[node])
            for node in self.node_names
        }

    def _tpe_or_explore(self, tpe_candidate, explore_candidate) -> Tuple[Candidate, str, str, float]:
        """
        Shared TPE decision used by both variation operators. Rolls for TPE-guided variation
        (probability ``self.tpe_offspring``, gated on a successful TPE fit ``self.tpe_ready``): on a TPE
        roll, generate ``self.num_offspring`` candidates via ``tpe_candidate`` and return the one the
        TPE surrogate ranks best; otherwise return a single candidate from ``explore_candidate``.
        CASH_TPE scores the nested candidate dicts directly (no per-parameter re-encoding needed).

        Each candidate factory returns a ``(genotype, operation)`` pair so the chosen candidate's
        variation operator (which, for crossover, records whether its per-candidate mutation gate
        fired) is reported alongside the winning genotype.

        Args:
            tpe_candidate (Callable[[], Tuple[Candidate, str]]): Factory for a random candidate
                ``(genotype, operation)`` that TPE ranks (called ``self.num_offspring`` times on a TPE roll).
            explore_candidate (Callable[[], Tuple[Candidate, str]]): Factory for a single
                unbiased-exploration candidate ``(genotype, operation)`` (called once otherwise).

        Returns:
            Tuple[Candidate, str, str, float]: The chosen candidate's pipeline genotype, its
            variation operator, its construction tag (``TPE_CONSTRUCTION`` or
            ``RANDOM_CONSTRUCTION``), and its expected-improvement score (the surrogate's acquisition
            value for a TPE pick, ``-inf`` for a random pick).
        """
        # no roll at all when this knob is off, so the random stream matches the TPE-free EA exactly
        if self.tpe_ready and self.tpe_offspring > 0.0 and (self.rng.random() < self.tpe_offspring):
            candidate_offspring = [tpe_candidate() for _ in range(self.num_offspring)]
            # drop redundant siblings (already evaluated / already produced this generation) before
            # ranking; if every sibling is redundant, rank them all and count the repeat
            pool = candidate_offspring
            if self.dedup_offspring:
                novel = [c for c in candidate_offspring if self._is_novel(c[0])]
                if novel:
                    pool = novel
                else:
                    self.redundant_offspring += 1
            genotypes = [genotype for genotype, _ in pool]
            candidate_index = self.tpe.suggest_one(genotypes, self.rng)
            # the acquisition score of the chosen candidate is its expected improvement
            ei = float(self.tpe.score_candidates([genotypes[candidate_index]])[0])
            genotype, operation = pool[candidate_index]
            self._claim(genotype)
            return genotype, operation, TPE_CONSTRUCTION, ei

        genotype, operation = explore_candidate()
        if self.dedup_offspring and not self._is_novel(genotype):
            # redraw until a new pipeline appears (same attempt budget as a TPE roll)
            for _ in range(self.num_offspring - 1):
                genotype, operation = explore_candidate()
                if self._is_novel(genotype):
                    break
            else:
                self.redundant_offspring += 1
        self._claim(genotype)
        return genotype, operation, RANDOM_CONSTRUCTION, float("-inf")

    def _genome_key(self, genotype: Candidate) -> str:
        """
        Identity key of a pipeline, used by the archive, the novelty checks, the initial-population check and
        the TPE history.

        With ``dedup_by_kwargs`` (the default) it is the phenotype key: the canonical serialization of
        ``{node: {"name": component, "kwargs": eval_parameters(params, random_state=None)}}``, using the same
        operator instances as ``_resolve_pipeline_steps``. A passthrough node has ``kwargs`` ``{}``. The key
        leaves out the seed, which is fixed for a run, and it is a pure function of the genes, so
        ``eval_parameters`` must not draw random numbers. Otherwise it is the canonical serialization of the raw
        genotype, as before.
        """
        if not self.dedup_by_kwargs:
            return CASHArchive._canonical_key(genotype)
        phenotype = {}
        for node in self.node_names:
            entry = genotype[node]
            name = entry["name"]
            ops = self.operators[node][name]
            kwargs = {} if ops is None else ops.eval_parameters(entry["params"], random_state=None)
            phenotype[node] = {"name": name, "kwargs": {k: self._key_value(v) for k, v in kwargs.items()}}
        return CASHArchive._canonical_key(phenotype)

    @staticmethod
    def _key_value(value: Any) -> Any:
        """
        A key-safe form of one ``eval_parameters`` value. scikit-learn objects (the tree inside BAG/ADA, the GP
        kernels) become ``{"__class__": name, <their get_params(deep=False), recursively>}``. Their ``str()`` is
        not exact: GP kernels print floats to 3 significant digits, so ``RBF(length_scale=0.123456)`` and
        ``RBF(length_scale=0.123499)`` would share a key. Tuples become lists; everything else is kept as is.
        """
        if hasattr(value, "get_params"):
            params = value.get_params(deep=False)
            return {"__class__": type(value).__name__, **{k: EA._key_value(v) for k, v in params.items()}}
        if isinstance(value, (tuple, list)):
            return [EA._key_value(v) for v in value]
        return value

    def _is_novel(self, genotype: Candidate) -> bool:
        """True if ``genotype`` is neither archived nor already produced in this generation."""
        key = self._genome_key(genotype)
        return key not in self._generation_keys and not self.eval_archive.has_key(key)

    def _claim(self, genotype: Candidate) -> None:
        """Record that ``genotype`` was produced this generation, so later offspring avoid it."""
        self._generation_keys.add(self._genome_key(genotype))

    # ------------------------------------------------------------------ core EA loop

    def evolve(self, gens: int) -> None:
        """
        Run the CASH EA. Mirrors the HPO EA's generational loop: evaluate, archive, select
        parents, generate offspring (mutation/crossover with optional TPE guidance), evaluate,
        and track the best-so-far individual.

        NOTE: evaluation of pipelines is not yet implemented (see evaluation()), so this method
        cannot be run end-to-end until that is added.

        Args:
            gens (int): Number of generations to evolve.
        """
        assert gens > 0, "Number of generations must be a positive integer."
        assert self.operators is not None, "Data must be loaded before evolving."

        start_time = time.time()
        self._search_clock_start = start_time

        # the run's metadata goes to the checkpoint folder before any evaluation, so a run that never finishes
        # is still identifiable. Writing it draws no random numbers, so the search is unchanged.
        if self.checkpoint_dir is not None:
            try:
                self.write_run_info(self.checkpoint_dir, gens)
            except OSError as exc:  # a failed report write must not end the search
                print(f"WARNING: could not write run_info.json: {exc}", flush=True)

        # initialize and evaluate the starting population
        self.initialize_population()
        evaluated = self.evaluation(self.population)

        # record full provenance for the initial (random) population as generation -1 (this is the
        # sole history store; the TPE surrogate is fit from it, deduplicated by genome key)
        self.record_history(evaluated, generation=-1)
        # errored pipelines are archived above but must not seed the next generation
        self.population = self._drop_errored(evaluated)
        self.update_best_seen(self.population)
        print(f"Best performance so far (Gen -1): {self.best_perf}", flush=True)
        if self.checkpoint_every_generation:
            self._checkpoint(-1)

        for g in range(gens):
            # fit the TPE once on the current history, before any offspring of this generation is made
            self._fit_tpe()

            # decide per-offspring operators and how many parents they consume
            var_order, num_parents = self.variation_order(self.pop_size, self.crossover_prob)

            # tournament parent selection
            parent_ids = self.parent_selection(self.population, num_parents, self.rng)

            # generate offspring via mutation/crossover (TPE-guided where rolled)
            offspring = self.generate_offspring(self.population, parent_ids, var_order)

            # evaluate offspring (reusing archived/duplicate results where possible)
            evaluated = self.evaluation(offspring)

            # record full provenance for this generation's offspring
            self.record_history(evaluated, generation=g)
            # errored pipelines are archived above but must not seed the next generation
            self.population = self._drop_errored(evaluated)
            self.update_best_seen(self.population)
            print(f"Best performance so far (Gen {g}): {self.best_perf}", flush=True)
            if self.checkpoint_every_generation:
                self._checkpoint(g)

        # save total runtime for the run (minutes), excluding time spent in checkpoints
        self.total_time_minutes = (time.time() - start_time) / 60 - self.checkpoint_minutes

        print(f"Hard evaluations: {self.hard_eval_count}", flush=True)
        if self.dedup_offspring:
            print(f"Redundant offspring kept (no new pipeline found): {self.redundant_offspring}", flush=True)
        print(f"Total evolution time (mins): {self.total_time_minutes}", flush=True)

        # the best validation performance found across the whole run
        print(f"Best validation performance found: {self.best_perf}", flush=True)

        # The returned pipeline is the held best entry (``_select_best``), fixed whenever the best
        # score last strictly improved. Fit it on the full training set and score it on the test set.
        best_individual, best_val = self._select_best()
        # with checkpoints on, the last row already holds this best's refit, so it is not fitted again.
        # Otherwise (or if that refit failed) fit it now, exactly as before checkpointing existed.
        final_scores = self._final_scores_from_checkpoint()
        if final_scores is None:
            train_score, test_score, complexity = self.model_test_evaluation(best_individual)
        else:
            train_score, test_score, complexity = final_scores
        # 1-based position of the best entry among all candidates considered (duplicates included)
        best_eval = self.best_entry.id + 1
        # generation that produced the best entry, as recorded in archive.json (-1 = initial population)
        best_generation = self.best_entry.generation
        self.best_result = {
            "architecture": best_individual.get_architecture(),
            "genotype": best_individual.get_genotype(),
            "train_performance": train_score,
            "val_performance": best_val,
            "test_performance": test_score,
            "complexity": complexity,
            "best_eval": best_eval,
            "best_generation": best_generation,
        }

        print(f"Final test evaluation - Train: {train_score}, Val: {self.best_perf}, "
              f"Test: {test_score}, Complexity: {complexity}", flush=True)
        print(f"Best pipeline found at evaluation {best_eval}/{len(self.eval_archive)} "
              f"(generation {best_generation})", flush=True)

        return

    def initialize_population(self) -> None:
        """Initialize the population with random pipeline candidates."""
        assert self.operators is not None, "Data must be loaded before initializing the population."
        assert len(self.population) == 0, "Population has already been initialized."

        self.population = []
        seen = set()
        for _ in range(self.pop_size):
            genotype = self._random_candidate(self.rng)
            if self.dedup_offspring:
                # redraw repeats (random pipelines rarely collide; bounded so it can't loop forever)
                for _ in range(self.num_offspring):
                    if self._genome_key(genotype) not in seen:
                        break
                    genotype = self._random_candidate(self.rng)
                seen.add(self._genome_key(genotype))
            ind = CASHIndividual(genotype)
            # the initial population is drawn at random (no TPE guidance)
            ind.construction = RANDOM_CONSTRUCTION
            self.population.append(ind)
        return

    def _fit_tpe(self) -> None:
        """
        Start-of-generation step: fit the TPE once on the current history.

        The fit is skipped when ``tpe_offspring`` is 0, so the plain EA never touches the TPE and
        ``tpe_ready`` stays False.

        Draw-neutral: ``CASH_TPE.fit`` consumes no random draws. Every KDE it builds carries a bandwidth
        floor, so the jitter path (the only user of ``rng``) never runs. Fitting once per generation
        rather than per offspring therefore leaves the random stream unchanged.
        """
        self.tpe_ready = False
        if self.tpe_offspring > 0.0:
            self.tpe_ready = self.tpe.fit(self._tpe_samples(), self.rng)

    def parent_selection(self, population: List[Individual], num_parents: int, rng: np.random.Generator) -> List[int]:
        """
        Select parents via tournament selection on validation fitness (maximize).

        Random draws per tournament, in this order: ``rng.choice`` of the ``k`` competitors, then
        ``rng.choice`` to break ties among the best.

        (A TPE-scored tournament key, ``tpe_selection``, was tried in the HIV TwoKnob sweep and removed:
        it weakened selection pressure without improving offspring. That report was removed with the HIV
        experiments on 2026-12-02; it is in git history before then.
        With ``tpe_selection = 0`` that code drew exactly the same random numbers as this one.)

        Parameters:
            population (List[Individual]): The population of individuals.
            num_parents (int): The number of parents to select.
            rng (np.random.Generator): Random number generator for reproducibility.

        Returns:
            List[int]: Indices of the selected parent individuals.
        """
        assert len(population) > 0, "Population must not be empty."

        # a tournament cannot draw more distinct competitors than the population holds; dropping
        # errored pipelines can shrink the population below tournament_size, so clamp accordingly.
        k = min(self.tournament_size, len(population))
        fitness = np.array([ind.get_val_performance() for ind in population])

        parent_ids = []
        for _ in range(num_parents):
            indices = rng.choice(len(population), k, replace=False)
            keys = fitness[indices]
            best_idx = np.argmax(keys)
            winner = int(rng.choice([i for i, value in zip(indices, keys) if value == keys[best_idx]]))
            parent_ids.append(winner)

        return parent_ids

    def generate_offspring(self, candidates: List[Individual], parent_ids: List[int], variation_order: List[str]) -> List[Individual]:
        """
        Generate offspring from selected parents according to a precomputed variation order.

        Each entry in ``variation_order`` is 'm' (mutation, 1 parent) or 'c' (crossover, 2 parents),
        and ``parent_ids`` is consumed left-to-right. The TPE was fitted once at the start of the
        generation (``_fit_tpe``), so this method does not refit it; each variation operator
        (``mutate`` / ``crossover``) then owns its own per-offspring TPE decision and offspring generation.

        Args:
            candidates (List[Individual]): The current population (indexed by ``parent_ids``).
            parent_ids (List[int]): Indices of selected parents, ordered to match consumption.
            variation_order (List[str]): Per-offspring operators ('m' or 'c').

        Returns:
            List[Individual]: One offspring per entry in ``variation_order``.
        """
        expected_parents = sum(1 if op == 'm' else 2 for op in variation_order)
        assert len(parent_ids) == expected_parents, "Number of parent IDs must match the parents required by the variation order."
        assert len(variation_order) > 0, "At least one offspring must be generated."
        assert self.eval_archive is not None and len(self.eval_archive) > 0, \
            "The provenance archive must hold at least one evaluation for TPE-based variation."

        offspring = []
        # offspring produced earlier in THIS generation are not archived yet; track them so
        # redundant-offspring filtering also avoids in-generation repeats
        self._generation_keys = set()

        # the TPE was fitted at the start of this generation (see _fit_tpe) and tpe_ready says whether
        # that fit succeeded; the variation operators (mutate / crossover) read it

        # consume parents left-to-right as dictated by the variation order. Each variation
        # operator (mutate / crossover) owns its own TPE decision and offspring generation.
        parent_cursor = 0
        for op in variation_order:
            if op == 'm':
                parent = candidates[parent_ids[parent_cursor]]
                parent_cursor += 1
                offspring.append(self.mutate(parent))
            else:  # 'c' -> crossover of two parents
                parent_a = candidates[parent_ids[parent_cursor]]
                parent_b = candidates[parent_ids[parent_cursor + 1]]
                parent_cursor += 2
                offspring.append(self.crossover(parent_a, parent_b))

        assert parent_cursor == len(parent_ids), "All selected parents must be consumed."
        assert len(offspring) == len(variation_order), "Number of offspring must match the variation order length."
        return offspring

    def mutate(self, parent: Individual) -> CASHIndividual:
        """
        Produce one offspring from a single parent by random mutation.

        Rolls for TPE-guided selection (probability ``self.tpe_offspring``, gated on a successful TPE
        fit): generate ``self.num_offspring`` random candidates and keep the one the TPE surrogate
        ranks best; otherwise a single random candidate is used. Each candidate's parametric genes
        are resampled uniformly at random (``mutate_parameters_random``), and each node independently
        undergoes structural mutation with probability ``component_mut_prob``.

        Args:
            parent (Individual): The parent whose pipeline is mutated.

        Returns:
            CASHIndividual: A new offspring pipeline individual.
        """
        child, operation, construction, ei = self._tpe_or_explore(
            tpe_candidate=lambda: (self._mutate_genotype(parent.get_genotype()), MUTATION_OPERATION),
            explore_candidate=lambda: (self._mutate_genotype(parent.get_genotype()), MUTATION_OPERATION),
        )
        # a mutation-only offspring has a single parent, so both parent slots reference it
        return self._build_offspring(child, construction, ei, operation, (parent, parent))

    def crossover(self, parent_a: Individual, parent_b: Individual) -> CASHIndividual:
        """
        Produce one offspring from two parents by crossover.

        Rolls for TPE-guided selection (probability ``self.tpe_offspring``, gated on a successful TPE
        fit): generate ``self.num_offspring`` recombined candidates, each of which (with probability
        ``self.mut_prob``) receives a random mutation, and keep the one the TPE surrogate ranks best.
        Otherwise a single recombined candidate is kept.

        Nodes are recombined as a unit (component + params kept together) so the child never pairs
        one component's name with another's parameters.

        Args:
            parent_a (Individual): The first parent.
            parent_b (Individual): The second parent.

        Returns:
            CASHIndividual: A new offspring pipeline individual.
        """
        child, operation, construction, ei = self._tpe_or_explore(
            tpe_candidate=lambda: self._crossover_child(parent_a, parent_b),
            explore_candidate=lambda: self._crossover_child(parent_a, parent_b),
        )
        return self._build_offspring(child, construction, ei, operation, (parent_a, parent_b))

    def _build_offspring(self, genotype: Candidate, construction: str, ei: float,
                         operation: str, parents: Tuple[Individual, Individual]) -> CASHIndividual:
        """
        Wrap a child genotype in a CASHIndividual, tagging it with its construction provenance
        (random vs TPE), its variation operator, and its parents' archive ids -- and, for TPE
        offspring, its expected-improvement score. All are consumed by :meth:`record_history` when
        the individual is later archived.

        Args:
            genotype (Candidate): The child's nested pipeline genotype.
            construction (str): RANDOM_CONSTRUCTION or TPE_CONSTRUCTION.
            ei (float): Expected improvement of the chosen candidate (-inf for random offspring).
            operation (str): The variation operator that produced the child (MUTATION_OPERATION,
                CROSSOVER_OPERATION, or CROSSOVER_MUTATION_OPERATION).
            parents (Tuple[Individual, Individual]): The two parents (identical objects for a
                mutation-only offspring); their archive ids are recorded as the child's lineage.

        Returns:
            CASHIndividual: The tagged offspring.
        """
        assert parents[0].archive_id is not None and parents[1].archive_id is not None, \
            "Parents must already be archived (carry an archive_id) before producing offspring."
        child = CASHIndividual(genotype)
        child.construction = construction
        if construction == TPE_CONSTRUCTION:
            child.set_ei(ei)
        child.operation = operation
        child.parent_ids = (parents[0].archive_id, parents[1].archive_id)
        return child

    def _tpe_samples(self) -> List[Individual]:
        """
        Build the TPE fitting set from the archive, one sample per UNIQUE pipeline.

        The  archive (``self.eval_archive``) logs every production, including duplicates
        and errored pipelines. Feeding duplicates to the surrogate would over-weight repeatedly
        produced genomes in the good/bad split, so we keep only the first entry seen per genome
        key; because evaluation is genome-deterministic, all entries sharing a key carry identical
        performances, so the choice of representative is immaterial.

        Each kept entry becomes one CASHIndividual carrying the NEGATED validation performance,
        because CASH_TPE treats the objective as a minimization (its good/bad split takes the
        lowest values as "good") while the EA maximizes validation AUC. Errored pipelines were
        hard-penalized to validation 0.0, so they negate to 0.0 and reliably land in the "bad"
        group, steering the surrogate away from them.
        """
        assert self.eval_archive is not None, "Data must be loaded before fitting TPE."

        samples: List[Individual] = []
        seen_keys = set()
        for entry in self.eval_archive:
            if entry.key in seen_keys:
                continue
            seen_keys.add(entry.key)
            assert entry.val_performance is not None, \
                "Archived evaluation is missing a validation score (errored pipelines are penalized to _error_penalty(), not None)."
            ind = self.eval_archive.build_individual(entry)
            ind.set_val_performance(entry.val_performance * -1.0)  # TPE minimizes, so invert
            samples.append(ind)
        return samples

    def record_history(self, individuals: List[Individual], generation: int) -> None:
        """
        Record every evaluated individual in the provenance archive (``self.eval_archive``).

        Each individual carries a ``construction`` tag (random vs TPE, set when it was created)
        and an ``eval_error`` flag (set during evaluation); TPE-constructed individuals also carry
        their expected-improvement score in ``ind.ei``. Random individuals are archived with the
        canonical ``-inf`` ei (the archive enforces this), so only TPE offspring pass an ei.
        Offspring additionally carry a variation ``operation`` tag and their parents'
        ``parent_ids`` (both None for the initial population). Each individual's assigned archive
        id is written back to ``ind.archive_id`` so its own offspring can reference it as a parent.

        Args:
            individuals (List[Individual]): The just-evaluated individuals to record.
            generation (int): Generation that produced them (-1 for the initial population).
        """
        assert self.eval_archive is not None, "Data must be loaded before recording history."
        for ind in individuals:
            assert ind.construction is not None, "Individual is missing its construction tag."
            assert ind.eval_error is not None, "Individual was not evaluated (eval_error unset)."
            ei = ind.ei if ind.construction == TPE_CONSTRUCTION else None
            entry = self.eval_archive.add(
                ind,
                generation=generation,
                construction=ind.construction,
                error=ind.eval_error,
                ei=ei,
                operation=ind.operation,
                parent_ids=ind.parent_ids,
            )
            # remember the id this individual was stored under so its offspring can cite it
            ind.archive_id = entry.id
        return

    def update_best_seen(self, individuals: List[Individual]) -> None:
        """
        Update the best validation performance seen across all generations, and the held best entry.

        The whole batch is scanned first; only if some individual strictly beats ``best_perf`` is the
        held best re-drawn from the provenance archive (``Archive.best``: top validation, earliest
        generation, then a uniform random tie-break with ``self.rng``). A later pipeline that merely ties
        the current best never replaces it, so the held best is the first one to reach that score.
        Call this after ``record_history`` so the batch is already archived.

        Args:
            individuals (List[Individual]): Individuals to check.
        """
        improved = False
        for ind in individuals:
            perf = ind.get_val_performance()
            if perf > self.best_perf:
                self.best_perf = perf
                improved = True

        if improved:
            assert self.eval_archive is not None, "No archive to select the best pipeline from."
            self.best_entry = self.eval_archive.best(self.rng)
            # consistency guard: the archive's best validation must match the tracked best-so-far
            assert self.best_entry is not None and self.best_entry.val_performance == self.best_perf, (
                f"Archive best validation "
                f"({None if self.best_entry is None else self.best_entry.val_performance}) does not "
                f"match the best validation performance tracked during the run ({self.best_perf})."
            )
            # alignment guard: a strict improvement can only come from this batch, so the archive's
            # pick must be an entry recorded for this batch. ``tied`` holds every individual in the
            # batch that reached the new best; several may tie, which is expected.
            tied = [ind for ind in individuals if ind.get_val_performance() == self.best_perf]
            # id check: record_history gives every individual in the batch its own fresh archive id,
            # so exactly one tied individual must carry the drawn entry's id (whatever the number of
            # ties). 0 matches -> the archive drew an entry outside this batch (e.g. an earlier
            # genome-identical entry); 2+ matches -> two individuals share an id (e.g. the same
            # object appears twice in the batch, so its id was overwritten).
            matched = [ind for ind in tied if ind.archive_id == self.best_entry.id]
            assert len(matched) == 1, (
                f"Archive best (id {self.best_entry.id}, generation {self.best_entry.generation}) "
                f"matches {len(matched)} of the {len(tied)} individual(s) in this batch that tied the "
                f"new best validation performance ({self.best_perf}); expected exactly one "
                f"(tied archive ids: {[ind.archive_id for ind in tied]})."
            )
            # genome check: the matched individual's current genome must still equal the genome
            # the archive deep-copied at record time; a mismatch means it was modified afterwards.
            assert self.eval_archive.compute_key(matched[0]) == self.best_entry.key, (
                f"Individual with archive id {self.best_entry.id} no longer carries the genome "
                f"recorded in the archive."
            )
        return

    def _select_best(self) -> Tuple[CASHIndividual, float]:
        """
        Return the held best-so-far pipeline (rebuilt from ``self.best_entry``, with its validation
        performance set) alongside its validation score.

        No draw happens here: the tie-break is made once, in ``update_best_seen``, when the best
        score strictly improves, so selecting the final result does not consume ``self.rng``.
        """
        assert self.eval_archive is not None, "No archive to select the best individual from."
        assert self.best_entry is not None and self.best_entry.val_performance is not None, \
            "No best entry held yet; update_best_seen must run on a scored batch first."
        best_val = float(self.best_entry.val_performance)
        best_individual = self.eval_archive.build_individual(self.best_entry)
        best_individual.set_val_performance(best_val)
        return best_individual, best_val

    # ------------------------------------------------------------------ evaluation

    def _build_preprocessor(self) -> ColumnTransformer:
        """
        Build the CASH base preprocessor: only make the data numeric so the evolved pipeline can
        take over. Categorical columns are one-hot-encoded; numeric columns are passed through
        UNSCALED because scaling is an evolved decision (the pipeline's ``feature_scaling`` node),
        not a fixed baseline step. Doing otherwise would both double-scale (base scaler + evolved
        scaler) and rob a passthrough scaling node of its meaning.

        The numeric columns are listed FIRST (as an explicit passthrough) so the output matrix has
        a stable, fit-independent layout: the numeric block always occupies indices
        ``[0, len(numerical_cols))``, followed by the one-hot dummies and any remaining columns.
        This is what lets the evolved scaler target the numeric columns by index.

        Returns:
            ColumnTransformer: The configured preprocessor (numeric passthrough first, then
            one-hot; everything else passes through untouched).
        """
        transformers = []
        if self.numerical_cols:
            transformers.append(('num', 'passthrough', self.numerical_cols))
        if self.categorical_cols:
            transformers.append(('cat', OneHotEncoder(drop=None, sparse_output=False, handle_unknown='ignore'), self.categorical_cols))

        return ColumnTransformer(transformers=transformers, remainder='passthrough')

    def _resolve_pipeline_steps(self, genotype: Candidate) -> List[Tuple[str, str, Dict[str, Any]]]:
        """
        Turn a candidate's nested genotype into an ordered, serializable list of pipeline steps
        for the Ray evaluation task: one ``(node_name, component_name, eval_kwargs)`` per node, in
        pipeline execution order. Each component's own ``eval_parameters`` translates its evolved
        genotype into scikit-learn kwargs (the seed is folded in for stochastic estimators);
        passthrough nodes carry the ``PASSTHROUGH`` marker with empty kwargs and are dropped later,
        when the pipeline is assembled inside the CV task (``cv_pipeline_classification`` /
        ``cv_pipeline_regression``).

        Args:
            genotype (Candidate): The nested pipeline genotype ({node: {"name", "params"}}).

        Returns:
            List[Tuple[str, str, Dict[str, Any]]]: Ordered per-node (node, component, kwargs).
        """
        steps: List[Tuple[str, str, Dict[str, Any]]] = []
        for node in self.node_names:
            entry = genotype[node]
            name = entry["name"]
            ops = self.operators[node][name]
            if ops is None:  # passthrough: no estimator, marked for omission at build time
                steps.append((node, PASSTHROUGH, {}))
            else:
                steps.append((node, name, ops.eval_parameters(entry["params"], random_state=self.seed)))
        return steps

    def evaluation(self, candidates: List[Individual]) -> List[Individual]:
        """
        Evaluate pipeline individuals using Ray across 5-fold cross-validation, updating each
        individual's train and validation performance.

        One Ray task is launched per (candidate, fold) pair so every fold of every pipeline evaluates
        in parallel. Each fold's preprocessed data already lives in the Ray object store
        (see BaseEA._prepare_cv_folds), so a task loads only the single fold it needs. The candidate's
        resolved pipeline steps (see ``_resolve_pipeline_steps``) are passed to each fold task, which
        builds the scikit-learn Pipeline (omitting passthrough nodes) and scores it. As results stream
        back, per-fold performances are accumulated per pipeline and its mean CV performance is finalized
        once all of its folds arrive.

        Args:
            candidates (List[Individual]): List of individuals to evaluate.

        Returns:
            List[Individual]: The evaluated individuals with updated performance metrics.
        """
        # get per-fold CV data (each fold's arrays live in the Ray object store)
        cv_splits = self.get_cv_splits()
        num_folds = len(cv_splits)

        # Deduplicate before evaluating: a pipeline is deterministic under a fixed seed + CV, so any
        # candidate whose genome was already evaluated (recorded in the provenance archive, or seen
        # earlier in THIS batch) reuses those performances instead of being re-evaluated. Only the
        # first sighting of each distinct genome is dispatched to Ray as a hard evaluation.
        pending = self._resolve_duplicates(candidates)

        # classification and regression pipelines are both scored by ``self.objective`` (ROC-AUC or negative log loss
        # for classification; negative RMSE or R^2 for regression). The regression task ignores binary_class/labels.
        cv_pipeline = cv_pipeline_classification if self.classification else cv_pipeline_regression

        # launch one Ray task per (pending candidate, fold) so every fold evaluates in parallel
        ray_jobs = []
        # fold index of each Ray task, so results can be stored in fold order (see below)
        fold_of = {}
        for model_id, ind in enumerate(pending):
            pipeline_steps = self._resolve_pipeline_steps(ind.get_genotype())
            for fold_idx, (X_train, y_train, X_validate, y_validate) in enumerate(cv_splits):
                ref = cv_pipeline.remote(
                    X_train=X_train,
                    y_train=y_train,
                    X_validate=X_validate,
                    y_validate=y_validate,
                    pipeline_steps=pipeline_steps,
                    scale_cols=self.scale_cols,
                    id=model_id,
                    binary_class=self.binary_classification,
                    labels=self.labels,
                    objective=self.objective,
                )
                ray_jobs.append(ref)
                fold_of[ref] = fold_idx

        # accumulate fold performances per pending pipeline as results arrive; track whether any
        # fold errored so the individual can be flagged when archived
        # Each fold's score goes in its own slot (fold order), NOT appended in arrival order:
        # ray.wait returns tasks in completion order, and floating-point addition is order-
        # dependent, so averaging in arrival order could change a pipeline's mean in the last bit
        # from run to run (enough to flip ties in selection/TPE splits and break reproducibility).
        pop_results = [{'train_acc': [None] * num_folds, 'val_acc': [None] * num_folds,
                        'folds_done': 0, 'error': False} for _ in pending]

        while len(ray_jobs) > 0:
            finished, ray_jobs = ray.wait(ray_jobs, num_returns=min(len(ray_jobs), self.cores))
            for done_id in finished:
                model_id, train_acc, val_acc, error = ray.get(done_id)
                fold_idx = fold_of.pop(done_id)

                # A CASH pipeline can legitimately fail to fit on a fold when its evolved components
                # are mutually incompatible (e.g. a VarianceThreshold that removes every feature, or
                # a chi2 kernel on signed input). Such a fold is not an error to abort on -- but a
                # pipeline that fails on ANY fold is penalized completely (fitness forced to _error_penalty(), see
                # finalize below) so that only pipelines succeeding across all folds survive into the population.
                if error < 0.0:
                    pop_results[model_id]['error'] = True
                    print(f"Pipeline {model_id} failed on a fold (fitness penalized to {self._error_penalty()}).", flush=True)

                # store this fold's performance in its fold slot for the corresponding pipeline
                pop_results[model_id]['train_acc'][fold_idx] = train_acc
                pop_results[model_id]['val_acc'][fold_idx] = val_acc
                pop_results[model_id]['folds_done'] += 1

                # once all folds for this pipeline are in, finalize its CV performance. Any fold
                # failure is a complete penalty (see _error_penalty), not an average that could still look
                # competitive; only an all-fold success keeps its true mean CV performance.
                if pop_results[model_id]['folds_done'] == num_folds:
                    errored = pop_results[model_id]['error']
                    # Errored pipelines are penalized to the reliably-worst score so they never
                    # outrank a real evaluation. 0.0 is the floor only for ROC-AUC (in [0, 1]). For
                    # negative log loss (<= 0, and -inf is the worst) and for regression (negative
                    # RMSE <= 0, or R^2 in (-inf, 1]), 0.0 is NOT the worst -- for log loss it would
                    # be a perfect score, for R^2 it is "predicts the mean", for RMSE it is a perfect
                    # fit -- so we use -inf to keep errored pipelines out of the good group when the
                    # TPE surrogate is fit.
                    penalty = self._error_penalty()
                    mean_train = penalty if errored else float(np.mean(pop_results[model_id]['train_acc']))
                    mean_val = penalty if errored else float(np.mean(pop_results[model_id]['val_acc']))
                    pending[model_id].set_train_performance(mean_train)
                    pending[model_id].set_val_performance(mean_val)
                    pending[model_id].eval_error = errored
                    print(f"Pipeline {model_id} evaluated - Train {self.metric_name}: {mean_train:.4f}, Val {self.metric_name}: {mean_val:.4f}", flush=True)

        # in-batch duplicates: candidates that shared a (not-previously-seen) genome with a pending
        # sibling were not dispatched, so copy the freshly evaluated result onto them.
        if self.eval_archive is not None:
            evaluated_by_key = {self.eval_archive.compute_key(ind): ind for ind in pending}
            for ind in candidates:
                if ind.val_performance is None:
                    src = evaluated_by_key[self.eval_archive.compute_key(ind)]
                    ind.set_train_performance(src.get_train_performance())
                    ind.set_val_performance(src.get_val_performance())
                    ind.eval_error = src.eval_error

        # every distinct genome that reached Ray is one hard (real pipeline-fitting) evaluation
        self.hard_eval_count += len(pending)
        return candidates

    def _reuse_archived_performance(self, ind: Individual) -> bool:
        """
        If ``ind``'s genome was already evaluated (recorded in the provenance archive), copy the
        stored train/validation/error onto it and return True; otherwise return False.

        Pipeline performances are genome-deterministic (fixed seed + CV folds), so a previously
        evaluated pipeline need not be re-fit -- this is what lets the EA skip redundant hard
        evaluations.

        Args:
            ind (Individual): The individual to (possibly) populate from the archive.

        Returns:
            bool: True if archived results were reused (``ind`` is now evaluated), else False.
        """
        if self.eval_archive is None:
            return False
        for entry in self.eval_archive.entries_for(ind):
            if entry.train_performance is not None and entry.val_performance is not None:
                ind.set_train_performance(entry.train_performance)
                ind.set_val_performance(entry.val_performance)
                ind.eval_error = entry.error
                return True
        return False

    def _drop_errored(self, evaluated: List[Individual]) -> List[Individual]:
        """
        Return the breeding population: the evaluated individuals with any that errored removed.

        Errored pipelines are still archived (for provenance and dedup) but must not seed the next
        generation. If every individual errored there is nothing to breed from, so the full set is
        kept (with a warning) rather than returning an empty population.

        Args:
            evaluated (List[Individual]): The just-evaluated individuals.

        Returns:
            List[Individual]: The survivors (or all of ``evaluated`` if none survived).
        """
        survivors = [ind for ind in evaluated if not ind.eval_error]
        if not survivors:
            print("All pipelines errored this generation; keeping them so the run can continue.", flush=True)
            return evaluated
        if len(survivors) < len(evaluated):
            print(f"Removed {len(evaluated) - len(survivors)} errored pipeline(s) from the population.", flush=True)
        return survivors

    def _resolve_duplicates(self, candidates: List[Individual]) -> List[Individual]:
        """
        Partition ``candidates`` for evaluation: reuse archived results for genomes already seen in
        a previous generation, and collapse genomes repeated within this batch to a single sighting.

        Individuals whose genome is in the archive are populated in place (via
        :meth:`_reuse_archived_performance`) and excluded from the returned list. The returned list
        holds the first occurrence of each remaining distinct genome -- the ones that must be hard
        evaluated; later in-batch duplicates are filled in after evaluation by the copy pass in
        :meth:`evaluation`.

        Args:
            candidates (List[Individual]): The individuals about to be evaluated.

        Returns:
            List[Individual]: The individuals that still require a hard evaluation.
        """
        pending: List[Individual] = []
        seen_keys = set()
        for ind in candidates:
            if self._reuse_archived_performance(ind):
                continue
            if self.eval_archive is None:
                pending.append(ind)
                continue
            key = self.eval_archive.compute_key(ind)
            if key not in seen_keys:
                seen_keys.add(key)
                pending.append(ind)
            # else: duplicate of a pending genome in this same batch -> filled in post-evaluation
        return pending

    def model_test_evaluation(self, individual: Individual) -> Tuple[float, float, int]:
        """
        Fit an individual's pipeline on the full training set and evaluate on the held-out test
        set, returning (train_score, test_score).

        The CASH base preprocessor (one-hot only; numerics pass through unscaled) is fit on the
        full training split and applied to both train and test, then the candidate's scikit-learn
        Pipeline is assembled from its genotype -- the same steps as ``evaluation`` (omitting
        "passthrough" nodes, numeric-column-aware scaler) via ``_resolve_pipeline_steps``/``assemble_steps``
        -- fit on the preprocessed training data. Classification pipelines are scored by train/test
        the objective (via ``predict_proba``); regression pipelines by train/test ``regression_score`` (via ``predict``).

        This is only ever called on the CV-validated best-so-far individual (recovered from the
        provenance archive), which fit successfully on all folds, so no per-fold failure handling
        is needed here.

        For classification, the returned scores use ``self.objective``. The refit model is also scored
        under both ROC-AUC and log loss, and the four values are stored in ``self._refit_metrics``
        (log loss is positive here). For regression, the returned scores use ``self.objective`` and the
        four values stored are train/test RMSE (positive) and train/test R^2. In both cases the dict is
        reset to None at the start, so a refit that raises leaves it None and the checkpoint row records NaN.

        Args:
            individual (Individual): The individual to evaluate.

        Returns:
            Tuple[float, float, int]: (train_score, test_score, complexity). Complexity scores the
            evolved Pipeline only; the fixed base preprocessor is not part of the search.
        """
        assert self.X_train is not None and self.X_test is not None, "Data must be loaded before evaluation."
        assert self.y_train is not None and self.y_test is not None, "Data must be loaded before evaluation."
        self._refit_metrics = None

        # preprocess (one-hot only; numerics pass through unscaled) with the base preprocessor,
        # fit on train only
        preprocessor = self._build_preprocessor()
        X_train_preprocessed = preprocessor.fit_transform(self.X_train)
        X_test_preprocessed = preprocessor.transform(self.X_test)

        # assemble the candidate's pipeline (omitting passthrough nodes; scaler is numeric-column-
        # aware when dummies are present) and fit on the full train -- same steps as evaluation
        pipeline_steps = self._resolve_pipeline_steps(individual.get_genotype())
        steps = assemble_steps(pipeline_steps, self.scale_cols, classification=self.classification)
        model = Pipeline(steps)
        model.fit(X_train_preprocessed, self.y_train)
        complexity = calculate_model_complexity(model)

        # regression pipelines are scored by self.objective (predict); classification by self.objective (predict_proba)
        if not self.classification:
            train_pred = model.predict(X_train_preprocessed)
            test_pred = model.predict(X_test_preprocessed)
            train_score = regression_score(self.y_train, train_pred, self.objective)
            test_score = regression_score(self.y_test, test_pred, self.objective)
            # the secondary metrics, from the same two prediction vectors (RMSE is kept positive here)
            self._refit_metrics = {
                "train_rmse": float(root_mean_squared_error(self.y_train, train_pred)),
                "test_rmse": float(root_mean_squared_error(self.y_test, test_pred)),
                "train_r2": float(r2_score(self.y_train, train_pred)),
                "test_r2": float(r2_score(self.y_test, test_pred)),
            }
            return train_score, test_score, complexity

        assert self.binary_classification is not None, "Data must be loaded before evaluation."
        train_pred_proba = model.predict_proba(X_train_preprocessed)
        test_pred_proba = model.predict_proba(X_test_preprocessed)

        binary = self.binary_classification
        train_score = classification_score(self.y_train, train_pred_proba, self.objective, binary, self.labels)
        test_score = classification_score(self.y_test, test_pred_proba, self.objective, binary, self.labels)
        # the secondary metrics, computed on the same two probability matrices (log loss is kept positive)
        self._refit_metrics = {
            "train_roc_auc": classification_score(self.y_train, train_pred_proba, "roc_auc", binary, self.labels),
            "test_roc_auc": classification_score(self.y_test, test_pred_proba, "roc_auc", binary, self.labels),
            "train_log_loss": -classification_score(self.y_train, train_pred_proba, "log_loss", binary, self.labels),
            "test_log_loss": -classification_score(self.y_test, test_pred_proba, "log_loss", binary, self.labels),
        }

        return train_score, test_score, complexity

    # ------------------------------------------------------------------ results

    def checkpoint_columns(self) -> List[str]:
        """
        The shared checkpoint columns, then the task's CASH columns. Classification: the TPE flag, ROC-AUC and
        log loss, and the class priors. Regression: the TPE flag, RMSE and R^2, and the mean-predictor RMSE baselines.
        """
        if self.classification:
            return super().checkpoint_columns() + CASH_CHECKPOINT_COLUMNS
        return super().checkpoint_columns() + ["tpe_ready"] + REGRESSION_CHECKPOINT_COLUMNS

    def _checkpoint_extra_fields(self, generation: int) -> Dict[str, Any]:
        """
        The CASH columns of this generation's checkpoint row (see CASH_CHECKPOINT_COLUMNS and
        REGRESSION_CHECKPOINT_COLUMNS).

        ``tpe_ready`` is whether the TPE was fitted this generation (set by _fit_tpe); generation -1 (the
        initial population) has no TPE fit, so it reports False. The refit metrics come from the refit of the
        best model (``self._refit_metrics``, set by model_test_evaluation); they are NaN when the refit failed.
        The three baselines are constant for the run (class priors for classification, mean-predictor RMSE for
        regression).
        """
        fields: Dict[str, Any] = {"tpe_ready": False if generation < 0 else bool(self.tpe_ready)}
        refit = self._refit_metrics or {}
        if self.classification:
            for key in ("train_roc_auc", "test_roc_auc", "train_log_loss", "test_log_loss"):
                fields[key] = float(refit[key]) if key in refit else float("nan")
            baseline_keys = ("train_prior_log_loss", "test_prior_log_loss", "validation_prior_log_loss")
        else:
            for key in ("train_rmse", "test_rmse", "train_r2", "test_r2"):
                fields[key] = float(refit[key]) if key in refit else float("nan")
            baseline_keys = ("train_prior_rmse", "test_prior_rmse", "validation_prior_rmse")
        for key in baseline_keys:
            value = getattr(self, key)
            fields[key] = float("nan") if value is None else float(value)
        return fields

    def _error_penalty(self) -> float:
        """
        Validation (and train) score given to a pipeline that failed on any CV fold: the objective's worst value.
        0.0 for ROC-AUC (in [0, 1]); -inf for negative log loss, negative RMSE and R^2, where 0.0 would be a perfect
        (or a mean-predictor) score.
        """
        return 0.0 if (self.classification and self.objective == "roc_auc") else float("-inf")

    def write_run_info(self, save_dir: str, gens: int) -> None:
        """
        Write ``run_info.json``: the run's identity and settings, written once when evolve() starts. A run that
        never finishes has no best_results.json, so this file is what identifies it (objective, split file and
        hash) for the aggregator. ``save_results`` does not change it, and ``best_results.json`` still marks a
        complete run. The file is written atomically (see ``write_text_atomic``).

        Args:
            save_dir (str): Folder to write ``run_info.json`` into (created if missing).
            gens (int): The ``gens`` argument of evolve().
        """
        os.makedirs(save_dir, exist_ok=True)
        info = {
            "seed": self.seed,
            "objective": self.objective,
            "classification": self.classification,
            "pop_size": self.pop_size,
            "gens": gens,
            # the initial population plus one population per generation
            "planned_evaluations": self.pop_size * (gens + 1),
            "split_file": self.split_file,
            "split_sha256": self.split_sha256,
            "tpe_offspring": self.tpe_offspring,
            "tournament_size": self.tournament_size,
            "gamma": self.gamma,
            # the predictor allow-list as given; an empty list means every registered predictor
            "predictors": self.allowed_components["predictor"],
            "started": datetime.now().isoformat(timespec="seconds"),
        }
        write_text_atomic(os.path.join(save_dir, "run_info.json"), json.dumps(info, indent=4, default=str))

    def save_results(self, save_dir: str) -> None:
        """
        Save final results (train/validation/test AUC and the winning pipeline genotype) as JSON.
        """
        assert self.best_result is not None, "No best result found. Run evolve() first."

        print(f"Best pipeline: {self.best_result['genotype']}", flush=True)
        print(f"Best validation performance: {self.best_perf}", flush=True)

        os.makedirs(save_dir, exist_ok=True)

        best_results = {
            "seed": self.seed,
            "architecture": self.best_result["architecture"],
            "train_performance": self.best_result["train_performance"],
            "validation_performance": float(self.best_perf),
            "test_performance": self.best_result["test_performance"],
            "complexity": self.best_result["complexity"],
            "best_eval": self.best_result["best_eval"],
            "best_generation": self.best_result["best_generation"],
            "best_pipeline": self.best_result["genotype"],
            # the objective, the refit metrics of the best model (null if the refit failed), the baselines of the
            # task type (null when not computed), and the shared split file (null if none)
            "objective": self.objective,
            **self._best_metric_fields(),
            "split_file": self.split_file,
            "split_sha256": self.split_sha256,
        }

        json_path = os.path.join(save_dir, "best_results.json")
        with open(json_path, 'w') as f:
            json.dump(best_results, f, indent=4)
        print(f"Best results saved to: {json_path}", flush=True)

        # save the full provenance archive of every evaluated pipeline
        self.save_archive(save_dir)

        # per-generation test checkpoints (written only when checkpointing produced rows)
        self.save_checkpoints(save_dir)

        # save total runtime in .txt file
        runtime_path = os.path.join(save_dir, "total_runtime_minutes.txt")
        with open(runtime_path, 'w') as f:
            f.write(f"{self.total_time_minutes}")
        print(f"Total evolution time (mins) saved to: {runtime_path}", flush=True)

        return

    def _refit_value(self, key: str) -> Optional[float]:
        """One of the refit metrics of the best model, or None when there is none (failed refit)."""
        if self._refit_metrics is None:
            return None
        return float(self._refit_metrics[key])

    def _best_metric_fields(self) -> Dict[str, Optional[float]]:
        """
        The metric keys of best_results.json for this task type, in file order. Classification: ROC-AUC and log
        loss of the refit, and the class-prior log-loss baselines. Regression: RMSE and R^2 of the refit, and the
        mean-predictor RMSE baselines. Values are None when missing.
        """
        if self.classification:
            return {
                "train_roc_auc": self._refit_value("train_roc_auc"),
                "test_roc_auc": self._refit_value("test_roc_auc"),
                "train_log_loss": self._refit_value("train_log_loss"),
                "test_log_loss": self._refit_value("test_log_loss"),
                "train_prior_log_loss": self.train_prior_log_loss,
                "test_prior_log_loss": self.test_prior_log_loss,
                "validation_prior_log_loss": self.validation_prior_log_loss,
            }
        return {
            "train_rmse": self._refit_value("train_rmse"),
            "test_rmse": self._refit_value("test_rmse"),
            "train_r2": self._refit_value("train_r2"),
            "test_r2": self._refit_value("test_r2"),
            "train_prior_rmse": self.train_prior_rmse,
            "test_prior_rmse": self.test_prior_rmse,
            "validation_prior_rmse": self.validation_prior_rmse,
        }

    def save_archive(self, save_dir: str) -> None:
        """
        Save the full provenance archive (every evaluated pipeline, with generation,
        construction, ei, error, genome, and performances) as ``archive.json``.

        Args:
            save_dir (str): Directory to write ``archive.json`` into.
        """
        assert self.eval_archive is not None, "No archive to save. Run evolve() first."

        os.makedirs(save_dir, exist_ok=True)
        archive_path = os.path.join(save_dir, "archive.json")
        with open(archive_path, 'w') as f:
            json.dump(self.eval_archive.to_records(), f, indent=4, default=str)
        print(f"Archive ({len(self.eval_archive)} entries) saved to: {archive_path}", flush=True)

        return
