# run the CASH EA on every regression dataset in an OpenML suite folder (RMSE objective, KFold)

import sys
import os
import csv
import traceback
import pandas as pd
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '../../../..'))
sys.path.insert(0, REPO_ROOT)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '../../../Data-Preprocessing')))

import Source.CASH.ea as optimizer
import argparse
import ray
from pathlib import Path
from typing import List, Tuple

# components (get_model_type() names) the evolution may use at each pipeline node: every
# component in Source/ML except Nystroem, which is excluded for run time: Nystroem's n_components can
# reach the number of training samples (thousands of features), which made GradientBoosting pipelines stall. "passthrough" is always available where the
# node allows it, so it is not listed.
SCALERS = ['MinMaxScaler', 'RobustScaler', 'StandardScaler', 'MaxAbsScaler', 'Normalizer']
TRANSFORMERS = ['KBinsDiscretizer', 'Binarizer', 'PCA', 'FastICA', 'FeatureAgglomeration',
                'RBFSampler', 'QuantileTransformer', 'PowerTransformer']
SELECTORS = ['SelectFwe', 'SelectPercentile', 'VarianceThreshold']
# predictors: every regressor in Source/ML/regressor.py in registry order, except GPR and TS (22 families).
# GPR: O(n^3) in the number of rows; the largest regression tasks have 40k-54k rows (as GPC in the classification sweep).
# TS: Theil-Sen fits up to max_subpopulation least-squares problems per fit; too slow at these sizes.
REGRESSORS = ['RF', 'ET', 'SVR', 'GB', 'KNN', 'MLP', 'XGB',
              'SGD', 'BAG', 'DT', 'LSVR', 'ADA', 'HGB', 'LGBM',
              'RIDGE', 'LASSO', 'EN', 'LARS', 'LLARS', 'OMP', 'BR', 'ARD']


def load_suite_targets(suite_directory: Path) -> List[Tuple[int, str]]:
    """Return (task_id, target_name) for every dataset in the suite's tasks_summary.csv, in file order."""
    summary_path = suite_directory / 'tasks_summary.csv'
    if not summary_path.is_file():
        raise FileNotFoundError(f"Suite summary does not exist: {summary_path}")
    with open(summary_path, newline='') as f:
        return [(int(row['task_id']), row['target_name']) for row in csv.DictReader(f)]


# Feature columns for each suite task, as load_task_data passes them to the CASH EA. one_hot_cols are
# one-hot encoded; scalar_cols pass through as numeric. Together they list every feature column of the
# task's CSV exactly once. Taken from the categorical indicators, matched to attribute names by
# write_attribute_names.py. load_task_data checks these lists against the CSV before use. OpenML's row-id
# attribute (id for 359949, url for 359941) is not a feature: get_data drops it, so it is not in the CSV.
TASK_FEATURE_COLUMNS = {
    359934: {
        'one_hot_cols': [],
        'scalar_cols': [
            'absorbance_1', 'absorbance_2', 'absorbance_3', 'absorbance_4', 'absorbance_5',
            'absorbance_6', 'absorbance_7', 'absorbance_8', 'absorbance_9', 'absorbance_10',
            'absorbance_11', 'absorbance_12', 'absorbance_13', 'absorbance_14', 'absorbance_15',
            'absorbance_16', 'absorbance_17', 'absorbance_18', 'absorbance_19', 'absorbance_20',
            'absorbance_21', 'absorbance_22', 'absorbance_23', 'absorbance_24', 'absorbance_25',
            'absorbance_26', 'absorbance_27', 'absorbance_28', 'absorbance_29', 'absorbance_30',
            'absorbance_31', 'absorbance_32', 'absorbance_33', 'absorbance_34', 'absorbance_35',
            'absorbance_36', 'absorbance_37', 'absorbance_38', 'absorbance_39', 'absorbance_40',
            'absorbance_41', 'absorbance_42', 'absorbance_43', 'absorbance_44', 'absorbance_45',
            'absorbance_46', 'absorbance_47', 'absorbance_48', 'absorbance_49', 'absorbance_50',
            'absorbance_51', 'absorbance_52', 'absorbance_53', 'absorbance_54', 'absorbance_55',
            'absorbance_56', 'absorbance_57', 'absorbance_58', 'absorbance_59', 'absorbance_60',
            'absorbance_61', 'absorbance_62', 'absorbance_63', 'absorbance_64', 'absorbance_65',
            'absorbance_66', 'absorbance_67', 'absorbance_68', 'absorbance_69', 'absorbance_70',
            'absorbance_71', 'absorbance_72', 'absorbance_73', 'absorbance_74', 'absorbance_75',
            'absorbance_76', 'absorbance_77', 'absorbance_78', 'absorbance_79', 'absorbance_80',
            'absorbance_81', 'absorbance_82', 'absorbance_83', 'absorbance_84', 'absorbance_85',
            'absorbance_86', 'absorbance_87', 'absorbance_88', 'absorbance_89', 'absorbance_90',
            'absorbance_91', 'absorbance_92', 'absorbance_93', 'absorbance_94', 'absorbance_95',
            'absorbance_96', 'absorbance_97', 'absorbance_98', 'absorbance_99', 'absorbance_100',
            'principal_component_1', 'principal_component_2', 'principal_component_3',
            'principal_component_4', 'principal_component_5', 'principal_component_6',
            'principal_component_7', 'principal_component_8', 'principal_component_9',
            'principal_component_10', 'principal_component_11', 'principal_component_12',
            'principal_component_13', 'principal_component_14', 'principal_component_15',
            'principal_component_16', 'principal_component_17', 'principal_component_18',
            'principal_component_19', 'principal_component_20', 'principal_component_21',
            'principal_component_22', 'moisture', 'protein'
        ],
    },
    359950: {
        'one_hot_cols': [
            'CHAS', 'RAD'
        ],
        'scalar_cols': [
            'CRIM', 'ZN', 'INDUS', 'NOX', 'RM', 'AGE', 'DIS', 'TAX', 'PTRATIO', 'B', 'LSTAT'
        ],
    },
    359931: {
        'one_hot_cols': [
            'Occasion', 'Judges', 'Interval', 'Sittings', 'Position', 'Squares', 'Rows', 'Columns',
            'Halfplot', 'Trellis', 'Method'
        ],
        'scalar_cols': [],
    },
    360945: {
        'one_hot_cols': [
            'algorithm'
        ],
        'scalar_cols': [
            'probtype', 'n_vars', 'n_constr', 'n_nzcnt', 'nq_vars', 'nq_constr', 'nq_nzcnt', 'lp_avg',
            'lp_l2_avg', 'lp_linf', 'lp_objval', 'num_b_variables', 'num_i_variables',
            'num_c_variables', 'num_s_variables', 'num_n_variables', 'ratio_b_variables',
            'ratio_i_variables', 'ratio_c_variables', 'ratio_s_variables', 'ratio_n_variables',
            'num_i._variables', 'ratio_i._variables', 'num_unbounded_disc', 'ratio_unbounded_disc',
            'support_size_avg', 'support_size_median', 'support_size_varcoef', 'support_size_q90mq10',
            'rhs_c_0_avg', 'rhs_c_0_varcoef', 'rhs_c_1_avg', 'rhs_c_1_varcoef', 'rhs_c_2_avg',
            'rhs_c_2_varcoef', 'vcg_constr_deg0_avg', 'vcg_constr_deg0_median',
            'vcg_constr_deg0_varcoef', 'vcg_constr_deg0_q90mq10', 'vcg_var_deg0_avg',
            'vcg_var_deg0_median', 'vcg_var_deg0_varcoef', 'vcg_var_deg0_q90mq10',
            'vcg_constr_weight0_avg', 'vcg_constr_weight0_varcoef', 'vcg_var_weight0_avg',
            'vcg_var_weight0_varcoef', 'A_ij_normalized0_avg', 'A_ij_normalized0_varcoef',
            'a_normalized_varcoefs0_avg', 'a_normalized_varcoefs0_varcoef', 'obj_coefs0_avg',
            'obj_coefs0_std', 'obj_coef_per_constr0_avg', 'obj_coef_per_constr0_std',
            'obj_coef_per_sqr_constr0_avg', 'obj_coef_per_sqr_constr0_std', 'vcg_constr_deg1_avg',
            'vcg_constr_deg1_median', 'vcg_constr_deg1_varcoef', 'vcg_constr_deg1_q90mq10',
            'vcg_var_deg1_avg', 'vcg_var_deg1_median', 'vcg_var_deg1_varcoef', 'vcg_var_deg1_q90mq10',
            'vcg_constr_weight1_avg', 'vcg_constr_weight1_varcoef', 'vcg_var_weight1_avg',
            'vcg_var_weight1_varcoef', 'A_ij_normalized1_avg', 'A_ij_normalized1_varcoef',
            'a_normalized_varcoefs1_avg', 'a_normalized_varcoefs1_varcoef', 'obj_coefs1_avg',
            'obj_coefs1_std', 'obj_coef_per_constr1_avg', 'obj_coef_per_constr1_std',
            'obj_coef_per_sqr_constr1_avg', 'obj_coef_per_sqr_constr1_std', 'vcg_constr_deg2_avg',
            'vcg_constr_deg2_median', 'vcg_constr_deg2_varcoef', 'vcg_constr_deg2_q90mq10',
            'vcg_var_deg2_avg', 'vcg_var_deg2_median', 'vcg_var_deg2_varcoef', 'vcg_var_deg2_q90mq10',
            'vcg_constr_weight2_avg', 'vcg_constr_weight2_varcoef', 'vcg_var_weight2_avg',
            'vcg_var_weight2_varcoef', 'A_ij_normalized2_avg', 'A_ij_normalized2_varcoef',
            'a_normalized_varcoefs2_avg', 'a_normalized_varcoefs2_varcoef', 'obj_coefs2_avg',
            'obj_coefs2_std', 'obj_coef_per_constr2_avg', 'obj_coef_per_constr2_std',
            'obj_coef_per_sqr_constr2_avg', 'obj_coef_per_sqr_constr2_std', 'mipgap', 'nodecnt',
            'clqcnt', 'covcnt', 'itcnt_max', 'numnewsolution_sum', 'newin_sum', 'nodeleft_avg',
            'nodeleft_varcoef', 'diffObj_avg', 'diffObj_median', 'diffObj_varcoef', 'diffObj_q90mq10',
            'numfeas', 'iinf_avg', 'iinf_median', 'iinf_varcoef', 'iinf_q90mq10', 'diffBestInt_avg',
            'diffBestInt_median', 'diffBestInt_varcoef', 'diffBestInt_q90mq10', 'diffBestObjUp_avg',
            'diffBestObjUp_median', 'diffBestObjUp_varcoef', 'diffBestObjUp_q90mq10', 'numcuts_sum',
            'diffGap_avg', 'diffGap_median', 'diffGap_varcoef', 'diffGap_q90mq10', 'pre_t', 'rel_t',
            'new_row', 'new_col', 'new_nonzero', 'clique_table', 'cliqueCuts', 'impliedBoundCuts',
            'flowCuts', 'mixedIntegerRoundingCuts', 'gomoryFractionalCuts'
        ],
    },
    359932: {
        'one_hot_cols': [
            'fathers_occupation', 'sons_occupation', 'family_structure', 'race'
        ],
        'scalar_cols': [
            'counts_for_sons_first_occupation'
        ],
    },
    359930: {
        'one_hot_cols': [],
        'scalar_cols': [
            'col_1', 'col_2', 'col_3'
        ],
    },
    359933: {
        'one_hot_cols': [],
        'scalar_cols': [
            'POP', 'EDUCATION', 'HOUSES', 'INCOME', 'XCOORD', 'YCOORD'
        ],
    },
    359944: {
        'one_hot_cols': [
            'Sex'
        ],
        'scalar_cols': [
            'Length', 'Diameter', 'Height', 'Whole_weight', 'Shucked_weight', 'Viscera_weight',
            'Shell_weight'
        ],
    },
    359935: {
        'one_hot_cols': [],
        'scalar_cols': [
            'fixed.acidity', 'volatile.acidity', 'citric.acid', 'residual.sugar', 'chlorides',
            'free.sulfur.dioxide', 'total.sulfur.dioxide', 'density', 'pH', 'sulphates', 'alcohol'
        ],
    },
    359938: {
        'one_hot_cols': [
            'city', 'floor', 'animal', 'furniture'
        ],
        'scalar_cols': [
            'area', 'rooms', 'bathroom', 'parking_spaces', 'hoa_(BRL)', 'rent_amount_(BRL)',
            'property_tax_(BRL)', 'fire_insurance_(BRL)'
        ],
    },
    359946: {
        'one_hot_cols': [],
        'scalar_cols': [
            'f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f7', 'f8', 'f9', 'f10', 'f11', 'f12', 'f13', 'f14',
            'f15', 'f16', 'f17', 'f18', 'f19', 'f20', 'f21', 'f22', 'f23', 'f24', 'f25', 'f26', 'f27',
            'f28', 'f29', 'f30', 'f31', 'f32', 'f33', 'f34', 'f35', 'f36', 'f37', 'f38', 'f39', 'f40',
            'f41', 'f42', 'f43', 'f44', 'f45', 'f46', 'f47', 'f48'
        ],
    },
    359936: {
        'one_hot_cols': [],
        'scalar_cols': [
            'climbRate', 'Sgz', 'p', 'q', 'curRoll', 'absRoll', 'diffClb', 'diffRollRate',
            'diffDiffClb', 'SaTime1', 'SaTime2', 'SaTime3', 'SaTime4', 'diffSaTime1', 'diffSaTime2',
            'diffSaTime3', 'diffSaTime4', 'Sa'
        ],
    },
    359949: {
        'one_hot_cols': [
            'zipcode'
        ],
        'scalar_cols': [
            'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'waterfront', 'view', 'condition',
            'grade', 'sqft_above', 'sqft_basement', 'yr_built', 'yr_renovated', 'lat', 'long',
            'sqft_living15', 'sqft_lot15', 'date_year', 'date_month', 'date_day'
        ],
    },
    359952: {
        'one_hot_cols': [],
        'scalar_cols': [
            'P1', 'P5p1', 'P6p2', 'P11p4', 'P14p9', 'P15p1', 'P15p3', 'P16p2', 'P18p2', 'P27p4', 'H2p2',
            'H8p2', 'H10p1', 'H13p1', 'H18pA', 'H40p4'
        ],
    },
    359941: {
        'one_hot_cols': [],
        'scalar_cols': [
            'timedelta', 'n_tokens_title', 'n_tokens_content', 'n_unique_tokens', 'n_non_stop_words',
            'n_non_stop_unique_tokens', 'num_hrefs', 'num_self_hrefs', 'num_imgs', 'num_videos',
            'average_token_length', 'num_keywords', 'data_channel_is_lifestyle',
            'data_channel_is_entertainment', 'data_channel_is_bus', 'data_channel_is_socmed',
            'data_channel_is_tech', 'data_channel_is_world', 'kw_min_min', 'kw_max_min', 'kw_avg_min',
            'kw_min_max', 'kw_max_max', 'kw_avg_max', 'kw_min_avg', 'kw_max_avg', 'kw_avg_avg',
            'self_reference_min_shares', 'self_reference_max_shares', 'self_reference_avg_sharess',
            'weekday_is_monday', 'weekday_is_tuesday', 'weekday_is_wednesday', 'weekday_is_thursday',
            'weekday_is_friday', 'weekday_is_saturday', 'weekday_is_sunday', 'is_weekend', 'LDA_00',
            'LDA_01', 'LDA_02', 'LDA_03', 'LDA_04', 'global_subjectivity', 'global_sentiment_polarity',
            'global_rate_positive_words', 'global_rate_negative_words', 'rate_positive_words',
            'rate_negative_words', 'avg_positive_polarity', 'min_positive_polarity',
            'max_positive_polarity', 'avg_negative_polarity', 'min_negative_polarity',
            'max_negative_polarity', 'title_subjectivity', 'title_sentiment_polarity',
            'abs_title_subjectivity', 'abs_title_sentiment_polarity'
        ],
    },
    233211: {
        'one_hot_cols': [
            'cut', 'color', 'clarity'
        ],
        'scalar_cols': [
            'carat', 'depth', 'table', 'x', 'y', 'z'
        ],
    },
}


def load_task_data(suite_directory: Path, task_id: int, y_label: str):
    """
    Load one OpenML suite dataset and its one-hot and numeric feature columns.

    The feature columns are read from TASK_FEATURE_COLUMNS. The lists must cover every feature column
    of the CSV exactly once; a mismatch raises instead of training on the wrong columns.
    """
    csv_path = suite_directory / f'task_{task_id}.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")
    if task_id not in TASK_FEATURE_COLUMNS:
        raise ValueError(f"No feature columns for task {task_id} in TASK_FEATURE_COLUMNS.")

    data = pd.read_csv(csv_path)

    # check if the provided y_label is valid
    if y_label not in data.columns:
        raise ValueError(f"Invalid y_label '{y_label}'.")

    # the suite excludes datasets with missing values, so any null means the data is not what we expect
    null_columns = data.columns[data.isnull().any()].tolist()
    if null_columns:
        raise ValueError(f"Columns with null values in {csv_path.name}: {null_columns}")

    one_hot_cols = list(TASK_FEATURE_COLUMNS[task_id]['one_hot_cols'])
    scalar_cols = list(TASK_FEATURE_COLUMNS[task_id]['scalar_cols'])

    # the two lists must split the CSV's feature columns exactly: nothing missing, nothing listed twice
    listed = one_hot_cols + scalar_cols
    features = [col for col in data.columns if col != y_label]
    missing = sorted(set(features) - set(listed))
    unknown = sorted(set(listed) - set(features))
    repeated = sorted({col for col in listed if listed.count(col) > 1})
    if missing or unknown or repeated:
        raise ValueError(f"TASK_FEATURE_COLUMNS[{task_id}] does not match {csv_path.name}: "
                         f"missing {missing}, not in the CSV {unknown}, repeated {repeated}.")

    # a non-numeric column in scalar_cols would reach the models as strings
    non_numeric = [col for col in scalar_cols if not pd.api.types.is_numeric_dtype(data[col])]
    if non_numeric:
        raise ValueError(f"Non-numeric columns listed in scalar_cols for task {task_id}: {non_numeric}")

    print(f"Loaded task {task_id} from {csv_path} with shape {data.shape}: "
          f"{len(one_hot_cols)} one-hot column(s), {len(scalar_cols)} numeric column(s).", flush=True)

    return data, one_hot_cols, scalar_cols


def is_run_complete(output_directory: str) -> bool:
    """
    Check if a run is complete by verifying the existence of best_results.json.
    A complete run will have: {output_directory}/best_results.json
    """
    results_file = os.path.join(output_directory, "best_results.json")
    return os.path.isfile(results_file)


# files an attempt at a run writes while it runs; an attempt that is killed leaves them behind
ATTEMPT_FILES = ("checkpoints.csv", "run_info.json")


def _attempt_name(file_name: str, k: int) -> str:
    """checkpoints.csv -> checkpoints.attempt<k>.csv; run_info.json -> run_info.attempt<k>.json."""
    stem, ext = os.path.splitext(file_name)
    return f"{stem}.attempt{k}{ext}"


def archive_previous_attempt(output_directory: str) -> List[str]:
    """
    Move aside the files of an earlier attempt that did not finish, so this attempt cannot overwrite them.

    An attempt killed by the SLURM time limit leaves checkpoints.csv and run_info.json in its run folder with no
    best_results.json. They are renamed to checkpoints.attempt<k>.csv and run_info.attempt<k>.json, with k the first
    number for which neither name is taken, so the two renamed files keep the same number. A finished run
    (best_results.json present) is left alone. Returns the new names (empty when nothing was moved).
    """
    if is_run_complete(output_directory):
        return []
    present = [name for name in ATTEMPT_FILES if os.path.isfile(os.path.join(output_directory, name))]
    if not present:
        return []
    k = 1
    while any(os.path.exists(os.path.join(output_directory, _attempt_name(name, k))) for name in ATTEMPT_FILES):
        k += 1
    moved = []
    for name in present:
        new_name = _attempt_name(name, k)
        os.rename(os.path.join(output_directory, name), os.path.join(output_directory, new_name))
        moved.append(new_name)
    print(f"Earlier attempt at this run did not finish: moved {', '.join(moved)} aside (attempt {k}).", flush=True)
    return moved


if __name__ == "__main__":
    # get configs for running EA
    parser = argparse.ArgumentParser(description="Run EA CASH (full-pipeline regression optimization, RMSE objective) on every dataset in an OpenML suite folder")
    # random seed for reproducibility
    parser.add_argument('--seed', type=int, required=True, help='Random seed for reproducibility.')
    # suite folder (needs tasks_summary.csv and task_<id>.csv for each task)
    parser.add_argument('--data_path', type=str, required=True, help='Folder of OpenML suite files, e.g. Experiments/Data-Preprocessing/OpenML_Suite_269_Regression_CSV.')
    # optional subset of tasks
    parser.add_argument('--task_ids', type=int, nargs='+', default=None, help='Only run these task IDs. Default: every task in tasks_summary.csv.')
    # train proportion
    parser.add_argument('--train_p', type=float, required=True, help='Proportion of dataset to use for training.')
    # output directory (one task_<id> subfolder per dataset)
    parser.add_argument('--output_directory', type=str, required=True, help='Parent directory for output files; each dataset is written to <output_directory>/task_<id>/.')
    # number of generations
    parser.add_argument('--gens', type=int, required=True, help='Number of generations.')
    # population size
    parser.add_argument('--pop_size', type=int, required=True, help='Population size.')
    # number of cores
    parser.add_argument('--cores', type=int, required=True, help='Number of CPU cores to use.')
    # mutation probability
    parser.add_argument('--mut_prob', type=float, required=True, help='Probability of mutating each hyperparameter.')
    # crossover probability
    parser.add_argument('--crossover_prob', type=float, required=True, help='Probability of applying crossover.')
    # component (structural) mutation probability
    parser.add_argument('--component_mut_prob', type=float, required=True, help="Probability a node's component is resampled (structural mutation).")
    # TPE offspring probability
    parser.add_argument('--tpe_offspring', type=float, required=True, help='Probability that an offspring is chosen by the TPE from num_offspring candidate siblings.')
    # tournament size
    parser.add_argument('--tournament_size', type=int, required=True, help='Tournament size for parent selection.')
    # number of offspring for TPE
    parser.add_argument('--num_offspring', type=int, required=True, help='Number of pseudo-offspring to generate for TPE.')
    # gamma for TPE
    parser.add_argument('--gamma', type=float, required=True, help='Gamma parameter for TPE (fraction of samples considered good).')
    # number of cross-validation folds
    parser.add_argument('--n_folds', type=int, default=10, help='Number of cross-validation folds. Default 10.')
    # regression objective the EA maximizes (rmse is maximized as its negative)
    parser.add_argument('--objective', type=str, default='rmse', choices=['rmse', 'r2'],
                        help='Regression objective the EA maximizes (rmse is maximized as its negative).')
    # shared split files (make_splits.py); when given, each task loads <split_dir>/task_<id>/seed_<seed>.npz
    parser.add_argument('--split_dir', type=str, default=None,
                        help='Folder of shared split files written by make_splits.py. Default: build the split here.')

    args = parser.parse_args()

    suite_directory = Path(args.data_path).expanduser().resolve()
    if not suite_directory.is_dir():
        parser.error(f"--data_path is not a folder: {suite_directory}")

    targets = load_suite_targets(suite_directory)
    if args.task_ids:
        known = {task_id for task_id, _ in targets}
        unknown = [task_id for task_id in args.task_ids if task_id not in known]
        if unknown:
            parser.error(f"task IDs not in {suite_directory / 'tasks_summary.csv'}: {unknown}")
        wanted = set(args.task_ids)
        targets = [(task_id, y_label) for task_id, y_label in targets if task_id in wanted]

    # print all argument values
    print("=" * 60, flush=True)
    print("CASH Experiment Configuration (regression)", flush=True)
    print("=" * 60, flush=True)
    print(f"Seed: {args.seed}", flush=True)
    print(f"Data Path: {suite_directory}", flush=True)
    print(f"Tasks ({len(targets)}): {[task_id for task_id, _ in targets]}", flush=True)
    print(f"Train Proportion: {args.train_p}", flush=True)
    print(f"Output Directory: {args.output_directory}", flush=True)
    print(f"Generations: {args.gens}", flush=True)
    print(f"Population Size: {args.pop_size}", flush=True)
    print(f"Cores: {args.cores}", flush=True)
    print(f"Mutation Probability: {args.mut_prob}", flush=True)
    print(f"Crossover Probability: {args.crossover_prob}", flush=True)
    print(f"Component Mutation Probability: {args.component_mut_prob}", flush=True)
    print(f"TPE Offspring Probability: {args.tpe_offspring}", flush=True)
    print(f"Tournament Size: {args.tournament_size}", flush=True)
    print(f"Num Offspring: {args.num_offspring}", flush=True)
    print(f"Gamma: {args.gamma}", flush=True)
    print(f"CV Folds: {args.n_folds}", flush=True)
    print(f"Objective: {args.objective}", flush=True)
    print(f"Split Directory: {args.split_dir}", flush=True)
    print(f"Scalers: {SCALERS}", flush=True)
    print(f"Transformers: {TRANSFORMERS}", flush=True)
    print(f"Selectors: {SELECTORS}", flush=True)
    print(f"Predictors: {REGRESSORS}", flush=True)
    print("=" * 60, flush=True)
    print('', flush=True)

    # initialize ray
    if not ray.is_initialized():
        # Ray workers do not inherit this script's sys.path, so hand them the repo root via
        # PYTHONPATH; otherwise they cannot import Source when launched outside the repo root
        ray.init(num_cpus=args.cores, include_dashboard=True, ignore_reinit_error=True,
                 runtime_env={'env_vars': {'PYTHONPATH': REPO_ROOT}})
    print(f"Ray initialized with {args.cores} cores.", flush=True)

    # run one EA per dataset; a failing dataset is reported and the rest still run
    failed = []
    for task_id, y_label in targets:
        run_directory = os.path.join(args.output_directory, f"task_{task_id}")
        print("=" * 60, flush=True)
        print(f"Task {task_id} (target '{y_label}')", flush=True)

        # check if run is already complete
        if is_run_complete(run_directory):
            print(f"Run already complete. Results exist at: {run_directory}/best_results.json", flush=True)
            print("Skipping execution.", flush=True)
            continue

        try:
            # the shared split file for this task and seed (looked up only for a run that still has to run)
            split_file = None
            if args.split_dir:
                split_file = os.path.join(args.split_dir, f"task_{task_id}", f"seed_{args.seed}.npz")
                if not os.path.isfile(split_file):
                    raise FileNotFoundError(f"Split file does not exist: {split_file}")

            data_set, one_hot_cols, scalar_cols = load_task_data(suite_directory, task_id, y_label)

            # create the CASH EA
            ea = optimizer.EA(
                seed=args.seed,
                pop_size=args.pop_size,
                cores=args.cores,
                mut_prob=args.mut_prob,
                tpe_offspring=args.tpe_offspring,
                tournament_size=args.tournament_size,
                num_offspring=args.num_offspring,
                crossover_prob=args.crossover_prob,
                scalers=SCALERS,
                transformers=TRANSFORMERS,
                selectors=SELECTORS,
                predictors=REGRESSORS,
                component_mut_prob=args.component_mut_prob,
                gamma=args.gamma,
                classification=False,
                objective=args.objective,
            )
            print(f"CASH EA initialized", flush=True)

            # load data
            ea.load_data_pd(
                data=data_set,
                target_label=y_label,
                train_p=args.train_p,
                one_hot_cols=one_hot_cols,
                scalar_cols=scalar_cols,
                n_folds=args.n_folds,
                split_file=split_file,
            )
            print(f"CASH EA data loaded", flush=True)

            # keep the files of an earlier attempt that did not finish, then write this attempt's checkpoints as it runs
            archive_previous_attempt(run_directory)
            ea.set_checkpoint_dir(run_directory)

            # run evolution
            ea.evolve(gens=args.gens)

            # save results
            ea.save_results(save_dir=run_directory)
        except Exception:
            traceback.print_exc()
            failed.append(task_id)
            print(f"Task {task_id} failed; continuing with the next dataset.", flush=True)

    # shutdown ray
    ray.shutdown()

    print("=" * 60, flush=True)
    print(f"Finished {len(targets)} task(s); failed: {failed if failed else 'none'}", flush=True)
    if failed:
        sys.exit(1)
