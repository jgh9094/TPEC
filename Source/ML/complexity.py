##########################################################################################
#
# Model complexity score: an estimate of the number of learned parameters in a fitted
# estimator or pipeline.
#
# Ported from TPOT's complexity objective (LGPL-3.0):
# https://github.com/EpistasisLab/tpot/blob/1bca6c6a51a79dc7370fbd2a8864a561fc5d7529/tpot/objectives/complexity.py
#
# Only the estimators this repo builds are covered. Differences from TPOT:
#   * MLPs count every weight and bias (fan_in * fan_out + fan_out per layer); TPOT counts
#     fan_in + fan_out per layer, which is not a parameter count.
#   * Scores are returned as plain ints so they serialize to JSON.
#
##########################################################################################

import warnings

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import is_classifier, is_regressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
    AdaBoostRegressor, BaggingRegressor, HistGradientBoostingRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.linear_model import (
    LogisticRegression, PassiveAggressiveClassifier, SGDClassifier,
    SGDRegressor, Ridge, Lasso, ElasticNet, Lars, LassoLars, BayesianRidge, ARDRegression, TheilSenRegressor,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBRegressor

from Source.ML.classifiers import AnyLabelXGBClassifier
from Source.ML.regressor import FractionalLars, FractionalOMP


def tree_complexity(tree) -> int:
    # each node has 5 parameters (feature, threshold, left child, right child, value)
    return int(tree.tree_.node_count * 5)


def forest_complexity(forest) -> int:
    # GradientBoosting stores a 2-D (n_estimators, K) array of trees, so flatten it
    all_trees = np.array(forest.estimators_)
    if len(all_trees.shape) > 1:
        all_trees = all_trees.ravel()
    return int(sum(tree_complexity(tree) for tree in all_trees))


def xgboost_complexity(model) -> int:
    # one row per node across all stored trees (including every class's trees in multiclass); each
    # node is counted with the same 5 parameters as tree_complexity
    return int(len(model.get_booster().trees_to_dataframe()) * 5)


def knn_complexity(knn) -> int:
    return int(knn.n_neighbors)


def support_vector_machine_complexity(svm) -> int:
    count = int(sum(svm.n_support_))
    if svm.kernel == 'linear':
        count += int(np.count_nonzero(svm.coef_))
    return count


def mlp_complexity(mlp) -> int:
    return int(sum(coef.size + intercept.size for coef, intercept in zip(mlp.coefs_, mlp.intercepts_)))


def linear_model_complexity(model) -> int:
    # the nonzero coefficients and nonzero intercepts, as TPOT counts them (_count_nonzero_coefficients_and_intercept):
    # a sparse model (Lasso, OMP, L1 penalty) is only charged for the features it uses, and a model fitted without an
    # intercept (intercept_ is then 0.0) is not charged for one
    return int(np.count_nonzero(model.coef_) + np.count_nonzero(model.intercept_))


def calibrated_complexity(calibrated) -> int:
    # CalibratedClassifierCV fits one base estimator per internal CV fold; score each of them
    return int(sum(calculate_model_complexity(c.estimator) for c in calibrated.calibrated_classifiers_))


def tree_ensemble_complexity(ensemble) -> int:
    # bagging and AdaBoost keep one fitted decision tree per member in estimators_
    return int(sum(tree_complexity(tree) for tree in ensemble.estimators_))


def gaussian_nb_complexity(nb) -> int:
    # per-class feature means and variances
    return int(nb.theta_.size + nb.var_.size)


def discrete_nb_complexity(nb) -> int:
    # BernoulliNB and MultinomialNB store per-class feature log-probabilities and class log-priors
    return int(nb.feature_log_prob_.size + nb.class_log_prior_.size)


def qda_complexity(qda) -> int:
    # per-class means plus the rotation and scaling matrices that describe each class's covariance
    return int(qda.means_.size + sum(r.size for r in qda.rotations_) + sum(s.size for s in qda.scalings_))


def hist_gradient_boosting_complexity(hgb) -> int:
    # one tree per boosting iteration and class; every node counts with the same 5 parameters as tree_complexity
    return int(sum(len(predictor.nodes) for iteration in hgb._predictors for predictor in iteration) * 5)


def lightgbm_complexity(lgbm) -> int:
    # a tree with n leaves has 2n - 1 nodes (leaves plus internal splits); 5 parameters per node as above
    trees = lgbm.booster_.dump_model()["tree_info"]
    return int(sum(2 * tree["num_leaves"] - 1 for tree in trees) * 5)


def gaussian_process_classifier_complexity(gpc) -> int:
    # every binary GP (one per class under one-vs-rest) stores its training inputs and fitted kernel
    base = gpc.base_estimator_
    binaries = base.estimators_ if isinstance(base, OneVsRestClassifier) else [base]
    return int(sum(b.X_train_.size + b.kernel_.theta.size for b in binaries))


def gaussian_process_regressor_complexity(gpr) -> int:
    # one fitted GP stores its training inputs and fitted kernel (no one-vs-rest part as in the classifier)
    return int(gpr.X_train_.size + gpr.kernel_.theta.size)


COMPLEXITY_PER_ESTIMATOR = {
    RandomForestClassifier: forest_complexity,
    RandomForestRegressor: forest_complexity,
    ExtraTreesClassifier: forest_complexity,
    ExtraTreesRegressor: forest_complexity,
    GradientBoostingClassifier: forest_complexity,
    GradientBoostingRegressor: forest_complexity,
    SVC: support_vector_machine_complexity,
    SVR: support_vector_machine_complexity,
    KNeighborsClassifier: knn_complexity,
    KNeighborsRegressor: knn_complexity,
    MLPClassifier: mlp_complexity,
    MLPRegressor: mlp_complexity,
    AnyLabelXGBClassifier: xgboost_complexity,
    XGBRegressor: xgboost_complexity,
    LogisticRegression: linear_model_complexity,
    SGDClassifier: linear_model_complexity,
    LinearSVC: linear_model_complexity,
    PassiveAggressiveClassifier: linear_model_complexity,
    LinearDiscriminantAnalysis: linear_model_complexity,
    CalibratedClassifierCV: calibrated_complexity,
    DecisionTreeClassifier: tree_complexity,
    BaggingClassifier: tree_ensemble_complexity,
    AdaBoostClassifier: tree_ensemble_complexity,
    GaussianNB: gaussian_nb_complexity,
    BernoulliNB: discrete_nb_complexity,
    MultinomialNB: discrete_nb_complexity,
    QuadraticDiscriminantAnalysis: qda_complexity,
    HistGradientBoostingClassifier: hist_gradient_boosting_complexity,
    LGBMClassifier: lightgbm_complexity,
    GaussianProcessClassifier: gaussian_process_classifier_complexity,
    DecisionTreeRegressor: tree_complexity,
    BaggingRegressor: tree_ensemble_complexity,
    AdaBoostRegressor: tree_ensemble_complexity,
    HistGradientBoostingRegressor: hist_gradient_boosting_complexity,
    LGBMRegressor: lightgbm_complexity,
    SGDRegressor: linear_model_complexity,
    LinearSVR: linear_model_complexity,
    Ridge: linear_model_complexity,
    Lasso: linear_model_complexity,
    ElasticNet: linear_model_complexity,
    Lars: linear_model_complexity,
    LassoLars: linear_model_complexity,
    FractionalOMP: linear_model_complexity,
    FractionalLars: linear_model_complexity,
    BayesianRidge: linear_model_complexity,
    ARDRegression: linear_model_complexity,
    TheilSenRegressor: linear_model_complexity,
    GaussianProcessRegressor: gaussian_process_regressor_complexity,
}


def calculate_model_complexity(est) -> int:
    """
    Estimate the number of learned parameters in a fitted estimator or pipeline.

    Pipelines and FeatureUnions sum their steps. Predictors use their per-model formula;
    feature selectors add 0 and every other transformer (scalers, ColumnTransformer, PCA, ...)
    adds 1, as in TPOT.
    """
    if isinstance(est, Pipeline):
        return sum(calculate_model_complexity(step) for _, step in est.steps)
    if isinstance(est, FeatureUnion):
        return sum(calculate_model_complexity(step) for _, step in est.transformer_list)

    model_type = type(est)
    if model_type in COMPLEXITY_PER_ESTIMATOR:
        return COMPLEXITY_PER_ESTIMATOR[model_type](est)
    if is_classifier(est) or is_regressor(est):
        warnings.warn(f"Complexity objective not defined for this classifier/regressor: {model_type}")
    if isinstance(est, SelectorMixin):
        return 0
    return 1
