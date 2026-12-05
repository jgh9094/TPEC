##########################################################################################
#
# Concrete parameter-space classes for the scikit-learn classifiers used by the EAs.
# Each class derives from Source.Base.model_param_space.ModelParams and only needs to
# define its own hyperparameter space (__init__), how a genotype is mapped to scikit-learn
# kwargs (eval_parameters), and its model-type identifier (get_model_type). Random
# sampling, mutation, and TPE encoding are inherited from ModelParams.
#
##########################################################################################

import numpy as np
from typeguard import typechecked
from typing import Dict, Any, Optional, Tuple
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from Source.Base.model_param_space import ModelParams, ParamSpace, DataContext, IntParam, FloatParam, CatParam


@typechecked
class RandomForestParams(ModelParams):
    """
    Parameter space for scikit-learn's RandomForestClassifier.

    Evolves ``bootstrap`` like ExtraTreesParams and BaggingParams. ``bootstrap`` decides whether each tree sees a
    bootstrap sample of the rows (True, scikit-learn's default) or every row (False). ``max_samples`` is the size
    of that sample: it is always sampled but passed only when ``bootstrap`` is True, because scikit-learn rejects
    ``max_samples`` without bootstrapping (the flattened-conditional convention).
    ``class_weight='balanced_subsample'`` recomputes the weights from each tree's bootstrap sample, so it differs
    from ``'balanced'`` only when ``bootstrap`` is True.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'criterion': CatParam(bounds=('gini', 'entropy', 'log_loss'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'max_samples': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'bootstrap': CatParam(bounds=('True', 'False'), type='cat'),
            'class_weight': CatParam(bounds=('None', 'balanced', 'balanced_subsample'), type='cat')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'criterion': model_params['criterion'],
                'max_depth': model_params['max_depth'],
                'max_features': model_params['max_features'],
                'bootstrap': model_params['bootstrap'] == 'True',
                'max_samples': model_params['max_samples'] if model_params['bootstrap'] == 'True' else None,
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "RF"


@typechecked
class ExtraTreesParams(ModelParams):
    """
    Parameter space for scikit-learn's ExtraTreesClassifier (extremely randomized trees).

    Mirrors RandomForestParams. ExtraTrees always draws its split
    thresholds at random; ``bootstrap`` decides whether each tree also sees a bootstrap sample of the rows
    (True) or every row (False, scikit-learn's default). ``max_samples`` (RandomForest's range) is the size of
    that sample: it is always sampled but passed only when ``bootstrap`` is True, because scikit-learn rejects
    ``max_samples`` without bootstrapping (the flattened-conditional convention).
    ``class_weight='balanced_subsample'`` recomputes the weights from each tree's bootstrap sample, so it differs
    from ``'balanced'`` only when ``bootstrap`` is True.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'criterion': CatParam(bounds=('gini', 'entropy', 'log_loss'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'max_samples': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'bootstrap': CatParam(bounds=('True', 'False'), type='cat'),
            'class_weight': CatParam(bounds=('None', 'balanced', 'balanced_subsample'), type='cat')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'criterion': model_params['criterion'],
                'max_depth': model_params['max_depth'],
                'max_features': model_params['max_features'],
                'bootstrap': model_params['bootstrap'] == 'True',
                'max_samples': model_params['max_samples'] if model_params['bootstrap'] == 'True' else None,
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "ET"


@typechecked
class KernelSVCParams(ModelParams):
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'C': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'kernel': CatParam(bounds=('linear', 'poly', 'rbf', 'sigmoid'), type='cat'),
            'gamma': FloatParam(bounds=(1e-4, 1e1), type='float', log=True),
            'degree': IntParam(bounds=(2, 5), type='int'),
            'max_iter': IntParam(bounds=(10000, 100000), type='int'),
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
            'decision_function_shape': CatParam(bounds=('ovo', 'ovr'), type='cat')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        kernel = model_params['kernel']
        # degree is read only by 'poly' and gamma by every kernel but 'linear'; when unused, scikit-learn's default is
        # passed instead, so pipelines that differ only there have the same kwargs (and the same CASH dedup key)
        return {'C': model_params['C'],
                'kernel': kernel,
                'gamma': model_params['gamma'] if kernel != 'linear' else 'scale',
                'degree': model_params['degree'] if kernel == 'poly' else 3,
                'max_iter': model_params['max_iter'],
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'decision_function_shape': model_params['decision_function_shape'],
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "KSVC"


@typechecked
class GradientBoostParams(ModelParams):
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        # 'exponential' loss is only valid for binary targets; only offer it when n_classes == 2.
        binary_class = ctx.n_classes == 2
        super().__init__(param_space={
            'loss': CatParam(bounds=('log_loss', 'exponential'), type='cat') if binary_class else CatParam(bounds=('log_loss',), type='cat'),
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
class KNeighborsClassifierParams(ModelParams):
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            # capped by ctx.n_samples (the smallest CV training fold): scikit-learn raises when n_neighbors exceeds
            # the rows the model is fitted on, and preprocessing never changes the row count
            'n_neighbors': IntParam(bounds=(1, max(2, min(300, ctx.n_samples))), type='int'),
            'weights': CatParam(bounds=('uniform', 'distance'), type='cat'),
            'algorithm': CatParam(bounds=('ball_tree', 'kd_tree', 'brute'), type='cat'),
            'leaf_size': IntParam(bounds=(1, 100), type='int'),
            'p': IntParam(bounds=(1, 5), type='int')
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        KNeighborsClassifier is deterministic and accepts no ``random_state``, so the argument
        is ignored here (kept in the signature for a uniform eval_parameters interface).
        """
        return {'n_neighbors': model_params['n_neighbors'],
                'weights': model_params['weights'],
                'algorithm': model_params['algorithm'],
                'leaf_size': model_params['leaf_size'],
                'p': model_params['p']}

    def get_model_type(self) -> str:
        return "KNN"


# Most hidden layers an MLP can have (Source/ML/MLP_LAYERS_PLAN.md). The width genes ``layer_1`` ..
# ``layer_{MAX_HIDDEN_LAYERS}`` are generated from it, so changing the cap changes the space.
MAX_HIDDEN_LAYERS = 5
# Range of every hidden-layer width gene (``layer_1`` .. ``layer_{MAX_HIDDEN_LAYERS}``).
LAYER_WIDTH = IntParam(bounds=(10, 100), type='int')


@typechecked
class MLPParamsBase(ModelParams):
    """
    Shared parameter space of the two MLP predictors: MLPClassifierParams (here) and MLPRegressorParams
    (Source/ML/regressor.py). The two differ only in the scikit-learn estimator they build, so the genes,
    the kwargs and the mutation live here once.

    Genes:
      * ``n_hidden_layers`` -- the number of hidden layers, 1 to MAX_HIDDEN_LAYERS.
      * ``layer_1`` .. ``layer_{MAX_HIDDEN_LAYERS}`` -- the width of each layer, 10 to 100 units. Only the first
        ``n_hidden_layers`` widths reach scikit-learn (see ``hidden_layer_sizes``). The rest are ignored but always
        hold a valid width (never 0 or None), so the TPE's joint density over the widths stays inside their bounds.
      * ``activation``, ``solver``, ``alpha``, ``max_iter`` -- the training settings.
    """

    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        space: ParamSpace = {'n_hidden_layers': IntParam(bounds=(1, MAX_HIDDEN_LAYERS), type='int')}
        space.update({f'layer_{i}': LAYER_WIDTH for i in range(1, MAX_HIDDEN_LAYERS + 1)})
        space.update({
            'activation': CatParam(bounds=('identity', 'logistic', 'tanh', 'relu'), type='cat'),
            'solver': CatParam(bounds=('lbfgs', 'sgd', 'adam'), type='cat'),
            'alpha': FloatParam(bounds=(1e-6, 1e1), type='float', log=True),
            'max_iter': IntParam(bounds=(1000, 2000), type='int')
        })
        super().__init__(param_space=space)

    @staticmethod
    def depth(model_params: Dict[str, Any]) -> int:
        """``n_hidden_layers`` clamped to 1..MAX_HIDDEN_LAYERS (the space already keeps it in range; this is a guard)."""
        return min(max(1, int(model_params['n_hidden_layers'])), MAX_HIDDEN_LAYERS)

    def hidden_layer_sizes(self, model_params: Dict[str, Any]) -> Tuple[int, ...]:
        """The first ``depth`` widths, as the tuple scikit-learn's ``hidden_layer_sizes`` expects."""
        n = self.depth(model_params)
        return tuple(int(model_params[f'layer_{i}']) for i in range(1, n + 1))

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'hidden_layer_sizes': self.hidden_layer_sizes(model_params),
                'activation': model_params['activation'],
                'solver': model_params['solver'],
                'alpha': model_params['alpha'],
                'max_iter': model_params['max_iter'],
                # Early stopping holds out 10% of the training data and stops once the held-out score has
                # not improved for 10 epochs. Only adam and sgd use it: lbfgs trains on all the data and stops
                # on its own tolerance, so the flag would do nothing there.
                'early_stopping': model_params['solver'] in ('adam', 'sgd'),
                'validation_fraction': 0.1,
                'n_iter_no_change': 10,
                'random_state': random_state}

    def mutate_parameters_random(self, model_params: Dict[str, Any], mut_rate: float, rng: np.random.Generator) -> Dict[str, Any]:
        """
        Mutates a set of MLP hyperparameters in place and returns it (the base method's contract).

        A coin flip chooses between two kinds of mutation:

          * Structural (probability 1/2): add or remove one hidden layer, if the depth allows it. Add picks an
            insertion position 1..n+1, shifts the widths from there one slot right and draws a new width there.
            Remove picks a position 1..n and shifts the later widths one slot left. Nothing else changes.
          * Modification (probability 1/2): each active width (``layer_1..layer_n``) and each training setting
            (``activation``, ``solver``, ``alpha``, ``max_iter``) is resampled from its full range with probability
            ``mut_rate``. ``n_hidden_layers`` and the unused widths are not touched.

        Parameters:
            model_params (Dict[str, Any]): The set of hyperparameters to mutate.
            mut_rate (float): Probability of resampling each active gene in a modification.
            rng (np.random.Generator): A NumPy random generator instance.
        """
        n = self.depth(model_params)
        if rng.uniform() < 0.5:
            self._mutate_depth(model_params, n, rng)
        else:
            self._resample_active_genes(model_params, n, mut_rate, rng)
        return model_params

    def get_model_type(self) -> str:
        return "MLP"

    def _mutate_depth(self, model_params: Dict[str, Any], n: int, rng: np.random.Generator) -> None:
        moves = []
        if n > 1:
            moves.append('remove')
        if n < MAX_HIDDEN_LAYERS:
            moves.append('add')
        if moves[int(rng.integers(len(moves)))] == 'add':
            position = int(rng.integers(1, n + 2))  # 1..n+1
            for k in range(n, position - 1, -1):
                model_params[f'layer_{k + 1}'] = model_params[f'layer_{k}']
            model_params[f'layer_{position}'] = self.sample_int_parameter(LAYER_WIDTH, rng)
            model_params['n_hidden_layers'] = n + 1
        else:
            position = int(rng.integers(1, n + 1))  # 1..n
            for k in range(position, n):
                model_params[f'layer_{k}'] = model_params[f'layer_{k + 1}']
            # slot n keeps its old, still valid, width and becomes unused
            model_params['n_hidden_layers'] = n - 1

    def _resample_active_genes(self, model_params: Dict[str, Any], n: int, mut_rate: float, rng: np.random.Generator) -> None:
        unused = {f'layer_{i}' for i in range(n + 1, MAX_HIDDEN_LAYERS + 1)}
        for name, spec in self.param_space.items():
            if name == 'n_hidden_layers' or name in unused:
                continue
            if rng.uniform() < mut_rate:
                if spec["type"] == "int":
                    model_params[name] = self.sample_int_parameter(spec, rng)
                elif spec["type"] == "float":
                    model_params[name] = self.sample_float_parameter(spec, rng)
                elif spec["type"] == "cat":
                    model_params[name] = self.pick_categorical_parameter(spec['bounds'], rng)
                else:
                    raise ValueError(f"Unsupported parameter type: {spec['type']}")


@typechecked
class MLPClassifierParams(MLPParamsBase):
    """Parameter space for scikit-learn's MLPClassifier; the genes and mutation are in MLPParamsBase."""


class AnyLabelXGBClassifier(XGBClassifier):
    """
    XGBClassifier that accepts any label values, as the other scikit-learn classifiers here do.

    XGBoost requires the training labels to be exactly 0..K-1, so a target coded 1/2 or with string
    classes fails inside ``fit``. This subclass maps the observed labels onto 0..K-1 for training and
    maps ``predict`` back to the original values. ``predict_proba`` columns follow the sorted label
    order either way, so probability-based scoring (ROC AUC) is unchanged.
    """
    def fit(self, X, y, **kwargs):
        self.label_values_ = np.unique(y)
        return super().fit(X, np.searchsorted(self.label_values_, y), **kwargs)

    def predict(self, X, **kwargs):
        return self.label_values_[super().predict(X, **kwargs).astype(int)]


@typechecked
class XGBClassifierParams(ModelParams):
    """
    Parameter space for XGBoost's gradient-boosted trees (``AnyLabelXGBClassifier``).

    Mirrors GradientBoostParams where a hyperparameter has a counterpart (``n_estimators``,
    ``learning_rate``, ``max_depth``, ``subsample``); ``colsample_bytree`` plays the role of
    GradientBoost's ``max_features``. The regularisers (``min_child_weight``, ``reg_alpha``,
    ``reg_lambda``) are XGBoost's own. The objective is left to XGBoost, which picks binary logistic
    or softmax from the number of classes, so the space needs no n_classes-dependent restriction.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'learning_rate': FloatParam(bounds=(1e-3, 0.5), type='float', log=True),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'subsample': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'colsample_bytree': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'min_child_weight': FloatParam(bounds=(1e-2, 2e2), type='float', log=True),
            'reg_alpha': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'reg_lambda': FloatParam(bounds=(1e-3, 1e3), type='float', log=True),
            'gamma': FloatParam(bounds=(1e-8, 1e2), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with XGBoost. """
        return {'n_estimators': model_params['n_estimators'],
                'learning_rate': model_params['learning_rate'],
                'max_depth': model_params['max_depth'],
                'subsample': model_params['subsample'],
                'colsample_bytree': model_params['colsample_bytree'],
                'min_child_weight': model_params['min_child_weight'],
                'reg_alpha': model_params['reg_alpha'],
                'reg_lambda': model_params['reg_lambda'],
                'gamma': model_params['gamma'],
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "XGB"


@typechecked
class LogisticRegressionParams(ModelParams):
    """
    Parameter space for scikit-learn's LogisticRegression.

    The solver is fixed to ``saga``: it is the only scikit-learn solver that supports every penalty in
    the space (l1, l2 and elasticnet). ``l1_ratio`` is flattened: it is always sampled, but it is passed
    to scikit-learn only when ``penalty == 'elasticnet'`` (otherwise ``None``), since scikit-learn
    ignores it for the other penalties.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'penalty': CatParam(bounds=('l1', 'l2', 'elasticnet'), type='cat'),
            'C': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'l1_ratio': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
            'tol': FloatParam(bounds=(1e-5, 1e-2), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'penalty': model_params['penalty'],
                'C': model_params['C'],
                'l1_ratio': model_params['l1_ratio'] if model_params['penalty'] == 'elasticnet' else None,
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'tol': model_params['tol'],
                'solver': 'saga',
                'max_iter': 1000,
                'dual': False,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "LR"


@typechecked
class BaggingParams(ModelParams):
    """
    Parameter space for scikit-learn's BaggingClassifier over decision trees.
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
                'estimator': DecisionTreeClassifier(max_depth=model_params['max_depth'], random_state=random_state),
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "BAG"


@typechecked
class DecisionTreeParams(ModelParams):
    """
    Parameter space for scikit-learn's DecisionTreeClassifier.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'criterion': CatParam(bounds=('gini', 'entropy', 'log_loss'), type='cat'),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
            'min_samples_split': IntParam(bounds=(2, 20), type='int'),
            'min_samples_leaf': IntParam(bounds=(1, 20), type='int'),
            'max_features': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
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
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'splitter': model_params['splitter'],
                'ccp_alpha': model_params['ccp_alpha'],
                'min_weight_fraction_leaf': 0.0,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "DT"


@typechecked
class LinearSVCParams(ModelParams):
    """
    Parameter space for scikit-learn's LinearSVC.
    ``C`` uses KernelSVC's range (1e-3 to 1e2).

    LinearSVC has no ``predict_proba``, so a classification run (log loss, ROC-AUC) cannot score it: the CASH EA
    leaves it out of the default predictors and rejects it if named (``NO_PROBA_CLASSIFIERS`` in Source/CASH/ea.py).

    ``penalty='l1'`` requires ``loss='squared_hinge'`` in scikit-learn, so that loss is forced when the
    sampled penalty is l1 (the sampled ``loss`` gene is then ignored).
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'penalty': CatParam(bounds=('l1', 'l2'), type='cat'),
            'C': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'loss': CatParam(bounds=('hinge', 'squared_hinge'), type='cat'),
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
            'tol': FloatParam(bounds=(1e-5, 1e-2), type='float', log=True),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        loss = 'squared_hinge' if model_params['penalty'] == 'l1' else model_params['loss']
        return {'penalty': model_params['penalty'],
                'C': model_params['C'],
                'loss': loss,
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'tol': model_params['tol'],
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'dual': 'auto',
                'max_iter': 2000,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "LSVC"


@typechecked
class SGDParams(ModelParams):
    """
    Parameter space for scikit-learn's SGDClassifier.

    Only the losses with ``predict_proba`` are offered (``log_loss``, ``modified_huber``). ``l1_ratio``, ``power_t``
    and ``eta0`` are always sampled (the flattened-conditional convention used throughout this space) but passed only
    when scikit-learn reads them: ``l1_ratio`` for ``elasticnet``, ``power_t`` for ``invscaling``, ``eta0`` for
    ``constant``/``invscaling``. Otherwise scikit-learn's default is passed, so the model is the same and pipelines
    that differ only in an unused gene share one CASH dedup key.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'loss': CatParam(bounds=('log_loss', 'modified_huber'), type='cat'),
            'penalty': CatParam(bounds=('l2', 'l1', 'elasticnet'), type='cat'),
            'alpha': FloatParam(bounds=(1e-5, 1e-2), type='float', log=True),
            'l1_ratio': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'eta0': FloatParam(bounds=(1e-2, 1.0), type='float', log=False),
            'learning_rate': CatParam(bounds=('invscaling', 'constant', 'optimal'), type='cat'),
            # power_t only matters for learning_rate='invscaling' (eta = eta0 / t^power_t, t = sample updates);
            'power_t': FloatParam(bounds=(1e-5, 1.0), type='float', log=True),
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
            'average': CatParam(bounds=('True', 'False'), type='cat'),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'loss': model_params['loss'],
                'penalty': model_params['penalty'],
                'alpha': model_params['alpha'],
                'l1_ratio': model_params['l1_ratio'] if model_params['penalty'] == 'elasticnet' else 0.15,
                'eta0': model_params['eta0'] if model_params['learning_rate'] != 'optimal' else 0.0,
                'learning_rate': model_params['learning_rate'],
                'power_t': model_params['power_t'] if model_params['learning_rate'] == 'invscaling' else 0.5,
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'average': model_params['average'] == 'True',
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 1000,
                'tol': 1e-3,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "SGD"


@typechecked
class GaussianNBParams(ModelParams):
    """
    Parameter space for scikit-learn's GaussianNB.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'var_smoothing': FloatParam(bounds=(1e-12, 1e-2), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        GaussianNB is deterministic and accepts no ``random_state``, so the argument is ignored here.
        """
        return {'var_smoothing': model_params['var_smoothing']}

    def get_model_type(self) -> str:
        return "GNB"


@typechecked
class BernoulliNBParams(ModelParams):
    """
    Parameter space for scikit-learn's BernoulliNB.

    ``binarize`` is the feature threshold. scikit-learn requires it to be non-negative (it raises for a
    negative value), so the range is [0, 1]: on a MinMaxScaler-ed input that covers the whole feature
    range. BernoulliNB is deterministic and ignores ``random_state``.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'fit_prior': CatParam(bounds=('True', 'False'), type='cat'),
            'binarize': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        BernoulliNB is deterministic and accepts no ``random_state``, so the argument is ignored here.
        """
        return {'alpha': model_params['alpha'],
                'fit_prior': model_params['fit_prior'] == 'True',
                'binarize': model_params['binarize']}

    def get_model_type(self) -> str:
        return "BNB"


@typechecked
class MultinomialNBParams(ModelParams):
    """
    Parameter space for scikit-learn's MultinomialNB.

    MultinomialNB raises on negative feature values (for example after a StandardScaler). That is expected:
    such a pipeline fails and receives the error penalty. Pipelines with non-negative input fit normally.
    MultinomialNB is deterministic and ignores ``random_state``.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'alpha': FloatParam(bounds=(1e-3, 1e2), type='float', log=True),
            'fit_prior': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        MultinomialNB is deterministic and accepts no ``random_state``, so the argument is ignored here.
        """
        return {'alpha': model_params['alpha'],
                'fit_prior': model_params['fit_prior'] == 'True'}

    def get_model_type(self) -> str:
        return "MNB"


@typechecked
class AdaBoostParams(ModelParams):
    """
    Parameter space for scikit-learn's AdaBoostClassifier.

    The base tree depth is a gene.
    ``n_estimators`` (100-500), ``learning_rate`` (1e-3 to 0.5) and ``max_depth`` (1-10) use GradientBoost's
    ranges, so scikit-learn's default learning rate of 1.0 is outside the space.
    ``algorithm`` is not passed: it is deprecated in scikit-learn 1.6 and later.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'n_estimators': IntParam(bounds=(100, 500), type='int'),
            'learning_rate': FloatParam(bounds=(1e-3, 0.5), type='float', log=True),
            'max_depth': IntParam(bounds=(1, 10), type='int'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'n_estimators': model_params['n_estimators'],
                'learning_rate': model_params['learning_rate'],
                'estimator': DecisionTreeClassifier(max_depth=model_params['max_depth'], random_state=random_state),
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "ADA"


@typechecked
class QDAParams(ModelParams):
    """
    Parameter space for scikit-learn's QuadraticDiscriminantAnalysis.
    QDA is deterministic and ignores ``random_state``.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'reg_param': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
            'tol': FloatParam(bounds=(1e-6, 1e-2), type='float', log=True),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        QuadraticDiscriminantAnalysis is deterministic and accepts no ``random_state``, so the argument is
        ignored here.
        """
        return {'reg_param': model_params['reg_param'],
                'tol': model_params['tol']}

    def get_model_type(self) -> str:
        return "QDA"


@typechecked
class PassiveAggressiveParams(ModelParams):
    """
    Parameter space for scikit-learn's PassiveAggressiveClassifier.

    PassiveAggressiveClassifier has no ``predict_proba``, so a classification run (log loss, ROC-AUC) cannot score
    it: the CASH EA leaves it out of the default predictors and rejects it if named (``NO_PROBA_CLASSIFIERS`` in
    Source/CASH/ea.py).
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'C': FloatParam(bounds=(1e-5, 10.0), type='float', log=True),
            'loss': CatParam(bounds=('hinge', 'squared_hinge'), type='cat'),
            'average': CatParam(bounds=('True', 'False'), type='cat'),
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
            'fit_intercept': CatParam(bounds=('True', 'False'), type='cat'),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """ Fixes a set of parameters for hard evaluation with scikit-learn. """
        return {'C': model_params['C'],
                'loss': model_params['loss'],
                'average': model_params['average'] == 'True',
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
                'fit_intercept': model_params['fit_intercept'] == 'True',
                'max_iter': 1000,
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "PA"


@typechecked
class LDAParams(ModelParams):
    """
    Parameter space for scikit-learn's LinearDiscriminantAnalysis.

    scikit-learn accepts ``shrinkage`` only with the lsqr and eigen solvers, and rejects it with svd. So
    the shrinkage kwarg is ``None`` for ``svd`` or ``shrinkage_mode == 'none'``, ``'auto'`` for
    ``'auto'``, and the sampled value for ``'fixed'``. ``shrinkage_mode`` itself is not returned.
    LDA is deterministic and ignores ``random_state``.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'solver': CatParam(bounds=('svd', 'lsqr', 'eigen'), type='cat'),
            'shrinkage_mode': CatParam(bounds=('none', 'auto', 'fixed'), type='cat'),
            'shrinkage': FloatParam(bounds=(0.0 + offset, 1.0 - offset), type='float', log=False),
        })

    def eval_parameters(self, model_params: Dict[str, Any], random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Fixes a set of parameters for hard evaluation with scikit-learn.

        LinearDiscriminantAnalysis is deterministic and accepts no ``random_state``, so the argument is
        ignored here.
        """
        solver = model_params['solver']
        mode = model_params['shrinkage_mode']
        if solver == 'svd' or mode == 'none':
            shrinkage = None
        elif mode == 'auto':
            shrinkage = 'auto'
        else:
            shrinkage = model_params['shrinkage']
        return {'solver': solver,
                'shrinkage': shrinkage}

    def get_model_type(self) -> str:
        return "LDA"


@typechecked
class HistGradientBoostingParams(ModelParams):
    """
    Parameter space for scikit-learn's HistGradientBoostingClassifier.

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
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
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
                  'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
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
class LightGBMParams(ModelParams):
    """
    Parameter space for LightGBM's LGBMClassifier. The genes shared with GradientBoost and XGB use their
    ranges: ``n_estimators`` 100-500, ``learning_rate`` 1e-3 to 0.5, ``subsample`` and ``colsample_bytree``
    (0, 1), ``reg_alpha`` 1e-3 to 1e2, ``reg_lambda`` 1e-3 to 1e3.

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
            'class_weight': CatParam(bounds=('None', 'balanced'), type='cat'),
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
                'class_weight': model_params['class_weight'] if model_params['class_weight'] != 'None' else None,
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
class GaussianProcessParams(ModelParams):
    """
    Parameter space for scikit-learn's GaussianProcessClassifier. The kernel family and its length scale are the genes.

    The kernel is ``ConstantKernel(1.0) * <kernel>``. ``nu`` is used only with Matern and ``alpha_rq`` only
    with RationalQuadratic; the other gene is sampled and ignored, as with the other flattened conditionals.

    Fitting costs O(n^3) in the number of rows, so the OpenML-CASH sweep excludes this model. It is here for
    small datasets.
    """
    def __init__(self, ctx: DataContext, offset: float = 1.0e-4):
        super().__init__(param_space={
            'kernel': CatParam(bounds=('RBF', 'Matern', 'RationalQuadratic'), type='cat'),
            'length_scale': FloatParam(bounds=(1e-2, 1e2), type='float', log=True),
            'nu': CatParam(bounds=('0.5', '1.5', '2.5'), type='cat'),
            'alpha_rq': FloatParam(bounds=(1e-2, 1e2), type='float', log=True),
            'n_restarts_optimizer': IntParam(bounds=(0, 3), type='int'),
            'max_iter_predict': IntParam(bounds=(50, 300), type='int'),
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
                'max_iter_predict': model_params['max_iter_predict'],
                'random_state': random_state}

    def get_model_type(self) -> str:
        return "GPC"


CLASSIFIERS = (
    RandomForestParams, ExtraTreesParams, KernelSVCParams,
    GradientBoostParams, KNeighborsClassifierParams, MLPClassifierParams,
    XGBClassifierParams,
    LogisticRegressionParams, BaggingParams, DecisionTreeParams, LinearSVCParams, SGDParams,
    GaussianNBParams, BernoulliNBParams, MultinomialNBParams, AdaBoostParams, QDAParams,
    PassiveAggressiveParams, LDAParams, HistGradientBoostingParams, LightGBMParams,
    GaussianProcessParams,
)