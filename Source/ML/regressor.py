##########################################################################################
#
# Concrete parameter-space classes for the scikit-learn regressors used by the EAs.
# These are the regression counterparts of Source.ML.classifiers: each class derives from
# Source.Base.model_param_space.ModelParams and only defines its own hyperparameter space
# (__init__), how a genotype is mapped to scikit-learn kwargs (eval_parameters), and its
# model-type identifier (get_model_type). Random sampling, mutation, and TPE encoding are
# inherited from ModelParams.
#
##########################################################################################

from typeguard import typechecked
import numpy as np
from typing import Dict, Any, Optional
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic
from sklearn.linear_model import Lars, OrthogonalMatchingPursuit
from sklearn.tree import DecisionTreeRegressor

from Source.Base.model_param_space import ModelParams, DataContext, IntParam, FloatParam, CatParam
from Source.ML.classifiers import MLPParamsBase


@typechecked
class RandomForestRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's RandomForestRegressor.

    Evolves ``bootstrap`` like ExtraTreesRegressorParams. ``bootstrap`` decides whether each tree sees a bootstrap
    sample of the rows (True, scikit-learn's default) or every row (False). ``max_samples`` is the size of that
    sample: it is always sampled but passed only when ``bootstrap`` is True, because scikit-learn rejects
    ``max_samples`` without bootstrapping (the flattened-conditional convention).
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'criterion': CatParam(bounds=('squared_error', 'absolute_error', 'friedman_mse'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'max_samples': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'bootstrap': CatParam(bounds=('True', 'False'), type='cat')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'criterion': model_params['criterion'],
                'max_depth': model_params['max_depth'],
                'max_features': model_params['max_features'],
                'bootstrap': model_params['bootstrap'] == 'True',
                'max_samples': model_params['max_samples'] if model_params['bootstrap'] == 'True' else None,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "RF"


@typechecked
class ExtraTreesRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's ExtraTreesRegressor (extremely randomized trees).

    Mirrors RandomForestRegressorParams. ExtraTrees always draws its split
    thresholds at random; ``bootstrap`` decides whether each tree also sees a bootstrap sample of the rows
    (True) or every row (False, scikit-learn's default). ``max_samples`` (RandomForest's range) is the size of
    that sample: it is always sampled but passed only when ``bootstrap`` is True, because scikit-learn rejects
    ``max_samples`` without bootstrapping (the flattened-conditional convention).
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'criterion': CatParam(bounds=('squared_error', 'absolute_error', 'friedman_mse'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'max_samples': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'bootstrap': CatParam(bounds=('True', 'False'), type='cat')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'criterion': model_params['criterion'],
                'max_depth': model_params['max_depth'],
                'max_features': model_params['max_features'],
                'bootstrap': model_params['bootstrap'] == 'True',
                'max_samples': model_params['max_samples'] if model_params['bootstrap'] == 'True' else None,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "ET"


@typechecked
class KernelSVRParams(ModelParams):
    """
    Parameter space for scikit-learn's SVR (kernel Support Vector Regression).

    The regression counterpart of KernelSVCParams: it drops the classification-only
    ``class_weight`` and ``decision_function_shape``, and adds ``epsilon`` (the width of the
    epsilon-insensitive tube within which errors incur no penalty). SVR is deterministic and
    accepts no ``random_state``.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'C': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'kernel': CatParam(bounds=('linear', 'poly', 'rbf', 'sigmoid'), type='cat'),
            'gamma': FloatParam(bounds=(1e-4, 1e1), type='float', log=True),
            'degree': IntParam(bounds=(2, 5), type='int'),
            'epsilon': FloatParam(bounds=(1e-3, 1e0), type='float', log=True),
            'max_iter': IntParam(bounds=(10000, 100000), type='int')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        SVR is deterministic and accepts no ``random_state``, so the argument is ignored here
        (kept in the signature for a uniform eval_parameters interface).
        """
        kernel = model_params['kernel']
        # degree is read only by 'poly' and gamma by every kernel but 'linear'; when unused, scikit-learn's default is
        # passed instead, so pipelines that differ only there have the same kwargs (and the same CASH dedup key)
        return {'C': model_params['C'],
                'kernel': kernel,
                'gamma': model_params['gamma'] if kernel != 'linear' else 'scale',
                'degree': model_params['degree'] if kernel == 'poly' else 3,
                'epsilon': model_params['epsilon'],
                'max_iter': model_params['max_iter']}

    def get_model_type(self) -> str:
        return "SVR"


@typechecked
class GradientBoostRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's GradientBoostingRegressor, the twin of GradientBoostParams.

    ``loss`` offers squared error, absolute error and Huber. Quantile loss is not offered: it predicts the
    ``alpha`` quantile (the 90th percentile by default), which loses under RMSE unless ``alpha`` is tuned,
    and ``alpha`` is not in this space.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'loss': CatParam(bounds=('squared_error', 'absolute_error', 'huber'), type='cat'),
            'learning_rate': FloatParam(bounds=(1e-3, 0.5), type='float', log=True),
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'subsample': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'criterion': CatParam(bounds=('friedman_mse', 'squared_error'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False)
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'learning_rate': model_params['learning_rate'],
                'subsample': model_params['subsample'],
                'criterion': model_params['criterion'],
                'max_depth': model_params['max_depth'],
                'max_features': model_params['max_features'],
                'loss': model_params['loss'],
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "GB"


@typechecked
class KNeighborsRegressorParams(ModelParams):
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            # capped by ctx.n_samples (the smallest CV training fold): scikit-learn raises when n_neighbors exceeds
            'n_neighbors': IntParam(bounds=(1, max(2, min(300, ctx.n_samples))), type='int'),
            'weights': CatParam(bounds=('uniform', 'distance'), type='cat'),
            'algorithm': CatParam(bounds=('ball_tree', 'kd_tree', 'brute'), type='cat'),
            'leaf_size': IntParam(bounds=(1, 100), type='int'),
            'p': IntParam(bounds=(1, 5), type='int')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        KNeighborsRegressor is deterministic and accepts no ``random_state``, so the argument
        is ignored here (kept in the signature for a uniform eval_parameters interface).
        """
        return {'n_neighbors': model_params['n_neighbors'],
                'weights': model_params['weights'],
                'algorithm': model_params['algorithm'],
                'leaf_size': model_params['leaf_size'],
                'p': model_params['p']}

    def get_model_type(self) -> str:
        return "KNN"


@typechecked
class MLPRegressorParams(MLPParamsBase):
    """Parameter space for scikit-learn's MLPRegressor; the genes, kwargs and mutation are in MLPParamsBase (classifiers.py)."""


@typechecked
class XGBRegressorParams(ModelParams):
    """
    Parameter space for XGBoost's gradient-boosted trees (``xgboost.XGBRegressor``).

    The regression counterpart of XGBClassifierParams: the same hyperparameters except ``gamma``, plus
    ``objective``, which selects among XGBoost's regression losses. Quantile loss is omitted because it needs an
    extra ``quantile_alpha`` that the flat parameter space cannot supply. The numeric ranges are the classifier's
    (``n_estimators`` and ``max_depth`` are the boosting ranges shared with GradientBoost).

    ``gamma`` (the minimum loss reduction for a split) is deliberately not searched, so XGBoost uses its default
    of 0. In regression the split gain is in squared target units, so one range cannot fit every task: on
    elevators (target std 0.0067) gamma = 0.01 already doubled the test RMSE and gamma >= 1 gave exactly the
    mean predictor, while on diamonds (target std about 4,000) gamma up to 100 had no effect. For log-loss
    classification the gradients are bounded, so the classifier's range behaves the same on every task and
    is kept there.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'objective': CatParam(bounds=('reg:squarederror', 'reg:absoluteerror', 'reg:pseudohubererror'), type='cat'),
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'learning_rate': FloatParam(bounds=(1e-3, 0.5), type='float', log=True),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'subsample': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'colsample_bytree': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'min_child_weight': FloatParam(bounds=(1e-2, 2e2), type='float', log=True),
            'reg_alpha': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'reg_lambda': FloatParam(bounds=(1e-3, 1e3), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with XGBoost. """
        return {'objective': model_params['objective'],
                'n_estimators': model_params['n_estimators'],
                'learning_rate': model_params['learning_rate'],
                'max_depth': model_params['max_depth'],
                'subsample': model_params['subsample'],
                'colsample_bytree': model_params['colsample_bytree'],
                'min_child_weight': model_params['min_child_weight'],
                'reg_alpha': model_params['reg_alpha'],
                'reg_lambda': model_params['reg_lambda'],
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "XGB"


@typechecked
class SGDRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's SGDRegressor, the twin of SGDParams: the same genes and ranges, with.
    No ``class_weight``. ``fit_intercept`` is a gene, as in SGDParams.

    ``l1_ratio``, ``power_t``, ``eta0`` and ``epsilon`` are always sampled (the flattened-conditional convention used
    throughout this space) but passed only when scikit-learn reads them: ``l1_ratio`` for ``elasticnet``, ``power_t``
    for ``invscaling``, ``eta0`` for ``constant``/``invscaling``, ``epsilon`` for every loss but ``squared_error``.
    Otherwise scikit-learn's default is passed, so the model is the same and pipelines that differ only in an unused
    gene share one CASH dedup key.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'loss': CatParam(bounds=('squared_error', 'huber', 'epsilon_insensitive', 'squared_epsilon_insensitive'),
                             type='cat'),
            'penalty': CatParam(bounds=('l2', 'l1', 'elasticnet'), type='cat'),
            'alpha': FloatParam(bounds=(1e-5, 1e-2), type='float', log=True),
            'l1_ratio': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'eta0': FloatParam(bounds=(1e-2, 1.0), type='float', log=False),
            'learning_rate': CatParam(bounds=('invscaling', 'constant', 'optimal'), type='cat'),
            # power_t only matters for learning_rate='invscaling' (eta = eta0 / t^power_t, t = sample updates)
            'power_t': FloatParam(bounds=(1e-5, 1.0), type='float', log=True),
            'average': CatParam(bounds=('True', 'False'), type='cat'),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
            'epsilon': FloatParam(bounds=(1e-5, 1e-1), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'loss': model_params['loss'],
                'penalty': model_params['penalty'],
                'alpha': model_params['alpha'],
                'l1_ratio': model_params['l1_ratio'] if model_params['penalty'] == 'elasticnet' else 0.15,
                'eta0': model_params['eta0'] if model_params['learning_rate'] != 'optimal' else 0.01,
                'learning_rate': model_params['learning_rate'],
                'power_t': model_params['power_t'] if model_params['learning_rate'] == 'invscaling' else 0.25,
                'average': model_params['average'] == 'True',
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'epsilon': model_params['epsilon'] if model_params['loss'] != 'squared_error' else 0.1,
                'max_iter': 1000,
                'tol': 1e-3,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "SGD"


@typechecked
class BaggingRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's BaggingRegressor over decision trees, the twin of BaggingParams with the same
    ranges: ``n_estimators`` (100-500), the sampling fractions (0, 1) and ``max_depth`` (1-10).

    The base tree is a DecisionTreeRegressor built inside ``eval_parameters``; ``max_depth`` is therefore not
    returned as a key.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'max_samples': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'bootstrap': CatParam(bounds=('True', 'False'), type='cat'),
            'bootstrap_features': CatParam(bounds=('True', 'False'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'max_samples': model_params['max_samples'],
                'max_features': model_params['max_features'],
                'bootstrap': model_params['bootstrap'] == 'True',
                'bootstrap_features': model_params['bootstrap_features'] == 'True',
                'estimator': DecisionTreeRegressor(max_depth=model_params['max_depth'], random_state=random_state),
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "BAG"


@typechecked
class DecisionTreeRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's DecisionTreeRegressor, the twin of DecisionTreeParams. The genes and ranges
    are the same except ``criterion`` (the regression set) and the absence of ``class_weight``.
    ``max_depth`` (1-10) and ``max_features`` use RandomForest's ranges; ``min_samples_split``, ``min_samples_leaf``,
    ``splitter`` and ``ccp_alpha`` are DT's own. ``min_weight_fraction_leaf`` is fixed at 0.0.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'criterion': CatParam(bounds=('squared_error', 'absolute_error', 'friedman_mse'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'min_samples_split': IntParam(bounds=(2, 20), type='int'),
            'min_samples_leaf': IntParam(bounds=(1, 20), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'splitter': CatParam(bounds=('best', 'random'), type='cat'),
            'ccp_alpha': FloatParam(bounds=(0.0, 0.05), type='float', log=False),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'criterion': model_params['criterion'],
                'max_depth': model_params['max_depth'],
                'min_samples_split': model_params['min_samples_split'],
                'min_samples_leaf': model_params['min_samples_leaf'],
                'max_features': model_params['max_features'],
                'splitter': model_params['splitter'],
                'ccp_alpha': model_params['ccp_alpha'],
                'min_weight_fraction_leaf': 0.0,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "DT"


@typechecked
class LinearSVRParams(ModelParams):
    """
    Parameter space for scikit-learn's LinearSVR, the regression twin of LinearSVCParams. ``C`` and ``tol`` use
    LinearSVC's ranges and ``epsilon`` is SVR's tube width (1e-3 to 1). ``loss`` offers the two epsilon-insensitive
    losses. ``fit_intercept`` is a gene, as in LinearSVCParams.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'C': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'epsilon': FloatParam(bounds=(1e-3, 1.0), type='float', log=True),
            'loss': CatParam(bounds=('epsilon_insensitive', 'squared_epsilon_insensitive'), type='cat'),
            'tol': FloatParam(bounds=(1e-5, 1e-2), type='float', log=True),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'C': model_params['C'],
                'epsilon': model_params['epsilon'],
                'loss': model_params['loss'],
                'tol': model_params['tol'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'dual': 'auto',
                'max_iter': 2000,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "LSVR"


@typechecked
class AdaBoostRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's AdaBoostRegressor, the twin of AdaBoostParams with the same ranges:
    ``n_estimators`` (100-500), ``learning_rate`` (1e-3 to 0.5) and ``max_depth`` (1-10). ``loss`` is the regression
    loss of AdaBoost. The base tree is a DecisionTreeRegressor built inside ``eval_parameters``.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'learning_rate': FloatParam(bounds=(1e-3, 0.5), type='float', log=True),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'loss': CatParam(bounds=('linear', 'square', 'exponential'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'learning_rate': model_params['learning_rate'],
                'loss': model_params['loss'],
                'estimator': DecisionTreeRegressor(max_depth=model_params['max_depth'], random_state=random_state),
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "ADA"


@typechecked
class HistGradientBoostingRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's HistGradientBoostingRegressor, the twin of HistGradientBoostingParams with the
    same genes and ranges, minus ``class_weight``. ``loss`` is added: squared error or absolute error. The gamma and
    poisson losses need a positive target, so they are not offered.

    ``early_stop`` is flattened into scikit-learn's three modes, as in HistGradientBoostingParams:
      * ``'off'``: ``early_stopping=False``; ``n_iter_no_change`` and ``validation_fraction`` are not passed;
      * ``'valid'``: early stopping on a held-out fraction of the training data;
      * ``'train'``: early stopping on the training loss (``validation_fraction=None``).
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'early_stop': CatParam(bounds=('off', 'valid', 'train'), type='cat'),
            'n_iter_no_change': IntParam(bounds=(1, 20), type='int'),
            'validation_fraction': FloatParam(bounds=(0.01, 0.4), type='float', log=False),
            'learning_rate': FloatParam(bounds=(1e-3, 0.5), type='float', log=True),
            'min_samples_leaf': IntParam(bounds=(1, 100), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            # max_leaf_nodes and min_samples_leaf share LightGBM's num_leaves and min_child_samples ranges
            'max_leaf_nodes': IntParam(bounds=(2, 100), type='int'),
            'l2_regularization': FloatParam(bounds=(1e-10, 1.0), type='float', log=True),
            'max_iter': IntParam(bounds=(100, 500), type='int'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'loss': CatParam(bounds=('squared_error', 'absolute_error'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        kwargs = {'learning_rate': model_params['learning_rate'],
                  'min_samples_leaf': model_params['min_samples_leaf'],
                  'max_features': model_params['max_features'],
                  'max_leaf_nodes': model_params['max_leaf_nodes'],
                  'l2_regularization': model_params['l2_regularization'],
                  'max_iter': model_params['max_iter'],
                  'max_depth': model_params['max_depth'],
                  'loss': model_params['loss'],
                  'tol': 1e-4,
                  'random_state': random_state}
        early_stop = model_params['early_stop']
        if early_stop == 'off':
            kwargs['early_stopping'] = False
        else:
            kwargs['early_stopping'] = True
            kwargs['n_iter_no_change'] = model_params['n_iter_no_change']
            kwargs['validation_fraction'] = model_params['validation_fraction'] if early_stop == 'valid' else None
        return kwargs

    def get_model_type(self) -> str:
        return "HGB"


@typechecked
class LightGBMRegressorParams(ModelParams):
    """
    Parameter space for LightGBM's LGBMRegressor, the twin of LightGBMParams with the same genes and ranges, minus
    ``class_weight``. The objective is left at LightGBM's default (L2).

    Row subsampling conflicts with GOSS (LightGBM raises "Cannot use bagging in GOSS"). So with
    ``boosting_type == 'goss'`` the sampled ``subsample`` is replaced by ``subsample=1.0, subsample_freq=0``;
    otherwise it is passed with ``subsample_freq=1``.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'boosting_type': CatParam(bounds=('gbdt', 'dart', 'goss'), type='cat'),
            # num_leaves and min_child_samples share HistGradientBoosting's max_leaf_nodes and min_samples_leaf ranges
            'num_leaves': IntParam(bounds=(2, 100), type='int'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'learning_rate': FloatParam(bounds=(1e-3, 0.5), type='float', log=True),
            'min_child_samples': IntParam(bounds=(1, 100), type='int'),
            'subsample': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'colsample_bytree': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'reg_alpha': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'reg_lambda': FloatParam(bounds=(1e-3, 1e3), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with LightGBM. """
        if model_params['boosting_type'] == 'goss':
            subsample, subsample_freq = 1.0, 0
        else:
            subsample, subsample_freq = model_params['subsample'], 1
        return {'boosting_type': model_params['boosting_type'],
                'num_leaves': model_params['num_leaves'],
                'max_depth': model_params['max_depth'],
                'n_estimators': model_params['n_estimators'],
                'learning_rate': model_params['learning_rate'],
                'min_child_samples': model_params['min_child_samples'],
                'subsample': subsample,
                'subsample_freq': subsample_freq,
                'colsample_bytree': model_params['colsample_bytree'],
                'reg_alpha': model_params['reg_alpha'],
                'reg_lambda': model_params['reg_lambda'],
                'verbose': -1,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "LGBM"


@typechecked
class GaussianProcessRegressorParams(ModelParams):
    """
    Parameter space for scikit-learn's GaussianProcessRegressor, the twin of GaussianProcessParams: the same kernel
    genes and ranges, with the kernel built the same way (``ConstantKernel(1.0) * <kernel>``). ``nu`` is used only
    with Matern and ``alpha_rq`` only with RationalQuadratic; the other gene is sampled and ignored, as with the
    other flattened conditionals.

    ``alpha`` is the noise added to the diagonal of the kernel matrix. ``normalize_y`` is fixed at True. Fitting
    costs O(n^3) in the number of rows, so the OpenML-CASH regression sweep excludes this model.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'kernel': CatParam(bounds=('RBF', 'Matern', 'RationalQuadratic'), type='cat'),
            'length_scale': FloatParam(bounds=(1e-2, 1e2), type='float', log=True),
            'nu': CatParam(bounds=('0.5', '1.5', '2.5'), type='cat'),
            'alpha_rq': FloatParam(bounds=(1e-2, 1e2), type='float', log=True),
            'n_restarts_optimizer': IntParam(bounds=(0, 3), type='int'),
            'alpha': FloatParam(bounds=(1e-10, 1.0), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        length_scale = model_params['length_scale']
        if model_params['kernel'] == 'RBF':
            base = RBF(length_scale=length_scale)
        elif model_params['kernel'] == 'Matern':
            base = Matern(length_scale=length_scale, nu=float(model_params['nu']))
        else:
            base = RationalQuadratic(length_scale=length_scale, alpha=model_params['alpha_rq'])
        return {'kernel': ConstantKernel(1.0) * base,
                'n_restarts_optimizer': model_params['n_restarts_optimizer'],
                'alpha': model_params['alpha'],
                'normalize_y': True,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "GPR"


# The linear regressors below have no classifier twin. They share one range per gene across the family
# (see the module header). Every one of them evolves fit_intercept.

@typechecked
class RidgeParams(ModelParams):
    """
    Parameter space for scikit-learn's Ridge. ``alpha`` (the family's penalty range) and ``solver`` are genes.
    ``tol`` is fixed at 1e-4 (scikit-learn's default, as in LassoParams): the direct solvers (svd, cholesky,
    and auto on dense data) ignore it, and for the iterative ones it only sets where the solver stops short
    of the same solution, which ``alpha`` already controls. ``max_iter`` is fixed at 1000.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha': FloatParam(bounds=(1e-4, 1e2), type='float', log=True),
            'solver': CatParam(bounds=('auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga'), type='cat'),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'alpha': model_params['alpha'],
                'solver': model_params['solver'],
                'tol': 1e-4,
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 1000,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "RIDGE"


@typechecked
class LassoParams(ModelParams):
    """
    Parameter space for scikit-learn's Lasso. ``alpha`` is the family's penalty range (1e-4 to 1e2, log):
    linear range would sample alpha = 0, which scikit-learn warns about and which is plain least squares. ``max_iter``
    and ``tol`` are fixed.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha': FloatParam(bounds=(1e-4, 1e2), type='float', log=True),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'alpha': model_params['alpha'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 1000,
                'tol': 1e-4,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "LASSO"


@typechecked
class ElasticNetParams(ModelParams):
    """
    Parameter space for scikit-learn's ElasticNet: ``alpha`` as in LassoParams, and ``l1_ratio``.
    ``max_iter`` and ``tol`` are fixed as in LassoParams.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha': FloatParam(bounds=(1e-4, 1e2), type='float', log=True),
            'l1_ratio': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'alpha': model_params['alpha'],
                'l1_ratio': model_params['l1_ratio'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 1000,
                'tol': 1e-4,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "EN"


@typechecked
class LarsParams(ModelParams):
    """
    Parameter space for scikit-learn's Lars (least-angle regression), through FractionalLars. The sparsity gene is
    ``n_nonzero_fraction``, the same gene and range as OMPParams (both set how many features the model may use);
    ``eps`` uses the family's range.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_nonzero_fraction': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'eps': FloatParam(bounds=(1e-5, 1e-1), type='float', log=True),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_nonzero_fraction': model_params['n_nonzero_fraction'],
                'eps': model_params['eps'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "LARS"


@typechecked
class LassoLarsParams(ModelParams):
    """
    Parameter space for scikit-learn's LassoLars: ``alpha`` and ``eps`` as in the family (LassoParams, LarsParams).
    ``max_iter`` is fixed at 500 (scikit-learn's default).
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha': FloatParam(bounds=(1e-4, 1e2), type='float', log=True),
            'eps': FloatParam(bounds=(1e-5, 1e-1), type='float', log=True),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'alpha': model_params['alpha'],
                'eps': model_params['eps'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 500,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "LLARS"


def nonzero_count(fraction: float, n_features: int) -> int:
    """The number of nonzero coefficients for a sparsity fraction: round(fraction x n_features), from 1 to n_features."""
    return max(1, min(n_features, int(round(fraction * n_features))))


class FractionalLars(Lars):
    """
    Lars whose ``n_nonzero_coefs`` is a fraction of the features it is fitted on (at least one feature), as
    FractionalOMP. Lars accepts a count above the feature count, but every such count gives the same model (the full
    path, ordinary least squares), so an integer gene with a fixed range is mostly one flat region. The fraction uses
    the whole range on every task, whatever the preprocessing left.
    """
    def __init__(self, n_nonzero_fraction=0.1, eps=float(np.finfo(float).eps), fit_intercept=True, random_state=None):
        super().__init__(fit_intercept=fit_intercept, n_nonzero_coefs=500, eps=eps, random_state=random_state)
        self.n_nonzero_fraction = n_nonzero_fraction

    def fit(self, X, y, Xy=None):
        self.n_nonzero_coefs = nonzero_count(self.n_nonzero_fraction, X.shape[1])
        return super().fit(X, y, Xy=Xy)


class FractionalOMP(OrthogonalMatchingPursuit):
    """
    OrthogonalMatchingPursuit whose sparsity is a fraction of the features it is fitted on (at least one feature).

    OMP raises when ``n_nonzero_coefs`` exceeds the number of features, and the feature count after preprocessing is
    not known when the genotype is built. So the gene is the fraction, and ``fit`` converts it to a count.
    """
    def __init__(self, n_nonzero_fraction=0.1, fit_intercept=True):
        super().__init__(n_nonzero_coefs=None, tol=None, fit_intercept=fit_intercept, precompute='auto')
        self.n_nonzero_fraction = n_nonzero_fraction

    def fit(self, X, y):
        self.n_nonzero_coefs = nonzero_count(self.n_nonzero_fraction, X.shape[1])
        return super().fit(X, y)


@typechecked
class OMPParams(ModelParams):
    """
    Parameter space for scikit-learn's OrthogonalMatchingPursuit, through FractionalOMP.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_nonzero_fraction': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        OrthogonalMatchingPursuit is deterministic and accepts no ``random_state``, so the argument is ignored here.
        """
        return {'n_nonzero_fraction': model_params['n_nonzero_fraction'],
                'fit_intercept': model_params['fit_intercept'] == 'True'}

    def get_model_type(self) -> str:
        return "OMP"


@typechecked
class BayesianRidgeParams(ModelParams):
    """
    Parameter space for scikit-learn's BayesianRidge: the four Gamma priors of the family's Bayesian range
    (1e-6 to 1e-1, log). ``max_iter`` and ``tol`` are fixed. BayesianRidge takes no
    ``random_state`` and ignores it.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha_1': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'alpha_2': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'lambda_1': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'lambda_2': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        BayesianRidge is deterministic and accepts no ``random_state``, so the argument is ignored here.
        """
        return {'alpha_1': model_params['alpha_1'],
                'alpha_2': model_params['alpha_2'],
                'lambda_1': model_params['lambda_1'],
                'lambda_2': model_params['lambda_2'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 300,
                'tol': 1e-4}

    def get_model_type(self) -> str:
        return "BR"


@typechecked
class ARDRegressionParams(ModelParams):
    """
    Parameter space for scikit-learn's ARDRegression: the four priors as in BayesianRidgeParams, and
    ``threshold_lambda``. ``max_iter`` and ``tol`` are fixed. ARDRegression takes no ``random_state``
    and ignores it.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha_1': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'alpha_2': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'lambda_1': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'lambda_2': FloatParam(bounds=(1e-6, 1e-1), type='float', log=True),
            'threshold_lambda': IntParam(bounds=(1000, 100000), type='int'),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        ARDRegression is deterministic and accepts no ``random_state``, so the argument is ignored here.
        """
        return {'alpha_1': model_params['alpha_1'],
                'alpha_2': model_params['alpha_2'],
                'lambda_1': model_params['lambda_1'],
                'lambda_2': model_params['lambda_2'],
                'threshold_lambda': model_params['threshold_lambda'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 300,
                'tol': 1e-4}

    def get_model_type(self) -> str:
        return "ARD"


@typechecked
class TheilSenParams(ModelParams):
    """
    Parameter space for scikit-learn's TheilSenRegressor: ``max_subpopulation`` and ``n_subsamples``.

    ``n_subsamples`` must be at least ``n_features + 1`` and at most the number of rows, or scikit-learn raises. Its
    bounds therefore come from the DataContext: ``(n_features + 1, max(n_features + 2, min(10000, n_samples // 2)))``.
    ``// 2`` leaves room for the CV training fold, which is smaller than the training set, and the ``max`` keeps the
    bounds valid on tiny data. Preprocessing can still change the feature count; such a fit fails and gets the error
    penalty, which is the expected behaviour. The 10000 cap bounds the cost of a fit.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        high = max(ctx.n_features + 2, min(10000, ctx.n_samples // 2))
        super().__init__(param_space={
            'n_subsamples': IntParam(bounds=(ctx.n_features + 1, high), type='int'),
            'max_subpopulation': IntParam(bounds=(10, 1000), type='int'),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_subsamples': model_params['n_subsamples'],
                'max_subpopulation': model_params['max_subpopulation'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "TS"


# Registry of the regressor parameter-space classes, mirroring Source.ML.classifiers.CLASSIFIERS.
# The first seven are the families the regression EA started with (RF, ET, SVR, GB, KNN, MLP, XGB); the rest are
# the twins of the classifiers, then the linear family. 24 families, one id each.
REGRESSORS = (
    RandomForestRegressorParams, ExtraTreesRegressorParams, KernelSVRParams,
    GradientBoostRegressorParams, KNeighborsRegressorParams, MLPRegressorParams,
    XGBRegressorParams,
    SGDRegressorParams, BaggingRegressorParams, DecisionTreeRegressorParams, LinearSVRParams,
    AdaBoostRegressorParams, HistGradientBoostingRegressorParams, LightGBMRegressorParams,
    GaussianProcessRegressorParams,
    RidgeParams, LassoParams, ElasticNetParams, LarsParams, LassoLarsParams, OMPParams,
    BayesianRidgeParams, ARDRegressionParams, TheilSenParams,
)
