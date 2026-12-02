import os as _os
_os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')  # silence TensorFlow C++ log lines

# ############################################################################
# PART 1 - ORIGINAL CODE OF THE SUBMITTED PAPER
# ############################################################################
# ============================================================
# NASA dataset (Li- Ion)
# B0005, B0006, B0007, B0018
# ============================================================

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, GroupKFold

from scipy import stats
from scipy.stats import wilcoxon, friedmanchisquare

import shap

try:
    import scikit_posthocs as sp
    SP_AVAILABLE = True
except ImportError:
    SP_AVAILABLE = False
    print("scikit-posthocs bulunamadı.")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow bulunamadı.")

DL_LOOKBACK = 5
DL_EPOCHS = 80
DL_BATCH_SIZE = 32
DL_PATIENCE = 10
DL_SEED = 42
EPSILON = 1e-8

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. FEATURE EXTRACTION
# ============================================================

def extract_cycle_features_no_leakage_multi(df):
    df = df.copy()
    df['voltage_range'] = df.groupby('cycle')['terminal_voltage'].transform(
        lambda x: x.max() - x.min())
    df['current_range'] = df.groupby('cycle')['terminal_current'].transform(
        lambda x: x.max() - x.min())
    df['temp_range'] = df.groupby('cycle')['temperature'].transform(
        lambda x: x.max() - x.min())

    grouped = df.groupby('cycle').agg({
        'terminal_voltage': ['mean', 'std', 'min', 'max'],
        'terminal_current': ['mean', 'std', 'min', 'max'],
        'temperature': ['mean', 'std', 'min', 'max'],
        'voltage_range': 'first',
        'current_range': 'first',
        'temp_range': 'first',
        'SOH': 'first'
    })
    grouped.columns = ['_'.join(col).rstrip('_') for col in grouped.columns]
    grouped = grouped.reset_index(drop=True)
    grouped['cycle_id'] = grouped.index
    if 'SOH_first' in grouped.columns:
        grouped.rename(columns={'SOH_first': 'SOH'}, inplace=True)
    return grouped


def create_rolling_features_no_leakage_multi(df, window=3):
    df = df.copy()
    for col in ['terminal_voltage_mean', 'terminal_current_mean', 'temperature_mean']:
        if col in df.columns:
            shifted = df.groupby('battery_id')[col].shift(1)
            df[f'{col}_rolling_{window}'] = shifted.groupby(df['battery_id']).transform(
                lambda x: x.rolling(window, min_periods=1).mean())
            df[f'{col}_rolling_std_{window}'] = shifted.groupby(df['battery_id']).transform(
                lambda x: x.rolling(window, min_periods=1).std())
    return df


def add_degradation_features_adaptive_multi(group_df):
    group_df = group_df.copy()
    window = 5
    rolling_baseline_voltage = group_df['terminal_voltage_mean'].rolling(
        window, min_periods=1).mean()
    rolling_baseline_temp = group_df['temperature_mean'].rolling(
        window, min_periods=1).mean()

    group_df['voltage_degradation_adaptive'] = (
        rolling_baseline_voltage - group_df['terminal_voltage_mean']
    ) / (rolling_baseline_voltage + EPSILON)

    group_df['temp_increase_adaptive'] = (
        group_df['temperature_mean'] - rolling_baseline_temp
    ) / (rolling_baseline_temp + EPSILON)

    group_df['voltage_drop_rate'] = group_df['terminal_voltage_mean'].diff() / (
        group_df['terminal_voltage_mean'].shift(1) + EPSILON)
    group_df['temp_rise_rate'] = group_df['temperature_mean'].diff() / (
        group_df['temperature_mean'].shift(1) + EPSILON)
    return group_df


def add_lag_features_no_initial_gt_multi(df):
    df = df.copy()
    df["SOH_lag1"] = df.groupby("battery_id")["SOH"].shift(1)
    df["SOH_lag2"] = df.groupby("battery_id")["SOH"].shift(2)
    return df


# ============================================================
# 2. SHAP
# ============================================================

def get_feature_categories(feature_cols):
    categories = {
        'voltage_features': [],
        'current_features': [],
        'temperature_features': [],
        'degradation_features': [],
        'lag_features': []
    }

    for f in feature_cols:
        f_lower = f.lower()

        if 'lag' in f_lower:
            categories['lag_features'].append(f)
            continue

        if any(k in f_lower for k in ['degradation', 'drop_rate', 'rise_rate']):
            categories['degradation_features'].append(f)
            continue
        if f_lower.endswith('_range'):
            categories['degradation_features'].append(f)
            continue

        if 'voltage' in f_lower:
            categories['voltage_features'].append(f)
        elif 'current' in f_lower:
            categories['current_features'].append(f)
        elif 'temperature' in f_lower or 'temp' in f_lower:
            categories['temperature_features'].append(f)
        else:
            categories['degradation_features'].append(f)

    return categories


def physical_interpretation_analysis(model, features, X_sample):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    feature_categories = get_feature_categories(features)

    physical_importance = {}
    for category, feat_list in feature_categories.items():
        if feat_list:
            idxs = [i for i, f in enumerate(features) if f in feat_list]
            if idxs:
                physical_importance[category] = float(
                    np.mean(np.abs(shap_values[:, idxs])))
    return physical_importance


# ============================================================
# 3. RECURSIVE
# ============================================================

def recursive_forecast_deployment_realistic_multi(
        model, test_df, features, scaler,
        initial_soh_known=False, initial_soh_estimate=None):
    df = test_df.copy().reset_index(drop=True)
    preds = []

    if initial_soh_known:
        current_soh = df['SOH'].iloc[0]
    else:
        current_soh = (initial_soh_estimate
                       if initial_soh_estimate is not None else 1.0)

    for i in range(len(df)):
        if i == 0:
            pred = current_soh
        else:
            row = df.iloc[i].copy()
            if 'SOH_lag1' in features:
                row['SOH_lag1'] = preds[i - 1] if i >= 1 else current_soh
            if 'SOH_lag2' in features:
                row['SOH_lag2'] = preds[i - 2] if i >= 2 else current_soh

            X = row[features].values.reshape(1, -1)
            X_scaled = scaler.transform(X) if scaler is not None else X
            pred = model.predict(X_scaled)[0]
        preds.append(pred)
    return np.array(preds)


# ============================================================
# 4. EVALUATION METRICS
# ============================================================

def evaluate_metrics_only(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    n = min(len(y_true), len(y_pred))
    y_true = y_true[:n]
    y_pred = y_pred[:n]

    mask = ~(np.isnan(y_true) | np.isnan(y_pred) |
             np.isinf(y_true) | np.isinf(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]

    if len(y_true_clean) == 0:
        return {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf, 'n': 0}

    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    mape = np.mean(np.abs((y_true_clean - y_pred_clean) /
                          (y_true_clean + EPSILON))) * 100
    return {'RMSE': float(rmse), 'MAE': float(mae),
            'MAPE': float(mape), 'n': int(len(y_true_clean))}


def evaluate_horizon_performance_metrics_only(
        y_true, y_pred, horizons=[1, 5, 10, 20, 50]):
    horizon_results = {}
    n = len(y_true)

    for horizon in horizons:
        if n > horizon:
            y_true_h = y_true[horizon:]
            y_pred_h = y_pred[:-horizon]
            if len(y_true_h) == len(y_pred_h) and len(y_true_h) > 0:
                horizon_results[f'horizon_{horizon}_RMSE'] = float(np.sqrt(
                    mean_squared_error(y_true_h, y_pred_h)))
                horizon_results[f'horizon_{horizon}_MAE'] = float(mean_absolute_error(
                    y_true_h, y_pred_h))
                horizon_results[f'horizon_{horizon}_MAPE'] = float(np.mean(
                    np.abs((y_true_h - y_pred_h) /
                           (y_true_h + EPSILON))) * 100)

    errors = np.abs(y_true - y_pred)
    if len(errors) > 1:
        horizon_results['absolute_error_temporal_slope_beta1'] = float(
            np.polyfit(range(len(errors)), errors, 1)[0])
    else:
        horizon_results['absolute_error_temporal_slope_beta1'] = 0.0

    horizon_results['note'] = (
        'Horizon RMSE: y(t) ile y_hat(t-h) arasındaki hata. '
        'beta1: mutlak hatanın zamansal eğilimi.')
    return horizon_results


# ============================================================
# 5. LAG-FREE ABLATION
# ============================================================

def identify_lag_free_features(feature_cols):
    return [f for f in feature_cols if 'lag' not in f.lower()]


def train_xgboost_lag_free(X_train, y_train, groups_train, use_tuning=True):
    if use_tuning:
        return tune_xgboost_battery_aware(X_train, y_train, groups_train)
    else:
        model = XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0, min_child_weight=3,
            random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        return model


def run_lag_free_ablation_xgboost(train_df, test_df, feature_cols,
                                  use_tuning=True, common_test_mask=None):
    lag_free_features = identify_lag_free_features(feature_cols)
    train_lf = train_df.dropna(subset=lag_free_features + ['SOH']).copy()

    if common_test_mask is not None:
        test_lf = test_df[common_test_mask].dropna(
            subset=lag_free_features + ['SOH']).copy()
    else:
        test_lf = test_df.dropna(subset=lag_free_features + ['SOH']).copy()

    if len(train_lf) == 0 or len(test_lf) == 0:
        return None

    X_train = train_lf[lag_free_features]
    y_train = train_lf['SOH']
    groups_train = train_lf['battery_id']

    model_lf = train_xgboost_lag_free(
        X_train, y_train, groups_train, use_tuning=use_tuning)

    X_test = test_lf[lag_free_features]
    y_test = test_lf['SOH']
    pred_lf = model_lf.predict(X_test)
    metrics_lf = evaluate_metrics_only(y_test, pred_lf)

    return {
        'model': model_lf,
        'metrics': metrics_lf,
        'features': lag_free_features,
        'n_features': len(lag_free_features),
        'predictions': pred_lf,
        'y_true': y_test.values,
        'n_test_cycles': len(test_lf)
    }


def shap_lag_free_analysis(model, feature_cols, X_sample):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        lag_free_features = identify_lag_free_features(feature_cols)
        feature_categories = get_feature_categories(lag_free_features)

        importance = {}
        for category, feat_list in feature_categories.items():
            if feat_list:
                idxs = [i for i, f in enumerate(lag_free_features) if f in feat_list]
                if idxs:
                    importance[category] = float(
                        np.mean(np.abs(shap_values[:, idxs])))
        return importance
    except Exception as e:
        print(f"   SHAP (lag-free) hatası: {e}")
        return {}


# ============================================================
# 6. HYPERPARAMETER TUNING
# ============================================================

def tune_xgboost_battery_aware(X_train, y_train, groups_train):
    param_grid = {
        'n_estimators': [300, 500],
        'max_depth': [3, 4],
        'learning_rate': [0.03, 0.05],
        'subsample': [0.7, 0.8],
        'colsample_bytree': [0.7, 0.8],
        'reg_alpha': [0.1, 1.0],
        'reg_lambda': [1.0, 2.0],
        'min_child_weight': [3, 5]
    }
    base_model = XGBRegressor(random_state=42, n_jobs=-1)
    unique_groups = np.unique(groups_train)
    n_splits = min(3, len(unique_groups))

    if n_splits < 2:
        print("  Not enough groups for CV, using default parameters")
        return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03,
                            subsample=0.8, colsample_bytree=0.8,
                            reg_alpha=0.1, reg_lambda=1.0, min_child_weight=3,
                            random_state=42)

    group_kfold = GroupKFold(n_splits=n_splits)
    grid_search = GridSearchCV(
        estimator=base_model, param_grid=param_grid, cv=group_kfold,
        scoring='neg_root_mean_squared_error', n_jobs=-1, verbose=0)
    grid_search.fit(X_train, y_train, groups=groups_train)

    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best CV score: {-grid_search.best_score_:.4f} RMSE")
    return grid_search.best_estimator_


# ============================================================
# 7. DEEP LEARNING
# ============================================================

def _set_tf_seed(seed=42):
    if TF_AVAILABLE:
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(32, return_sequences=True, input_shape=input_shape),
        Dropout(0.10),
        LSTM(16),
        Dropout(0.10),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='mse')
    return model


def build_gru_model(input_shape):
    model = Sequential([
        GRU(32, return_sequences=True, input_shape=input_shape),
        Dropout(0.10),
        GRU(16),
        Dropout(0.10),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='mse')
    return model


def create_sequence_data(df, feature_cols, target_col='SOH', lookback=5):
    X_seq, y_seq = [], []
    for _, group in df.groupby('battery_id', sort=False):
        group = group.sort_values('cycle_id').reset_index(drop=True)
        group = group.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
        if len(group) < lookback:
            continue
        X_values = group[feature_cols].values.astype(np.float32)
        y_values = group[target_col].values.astype(np.float32)
        for i in range(lookback - 1, len(group)):
            X_seq.append(X_values[i - lookback + 1:i + 1])
            y_seq.append(y_values[i])
    if not X_seq:
        return (np.empty((0, lookback, len(feature_cols)), dtype=np.float32),
                np.empty((0,), dtype=np.float32))
    return (np.asarray(X_seq, dtype=np.float32),
            np.asarray(y_seq, dtype=np.float32))


def train_deep_model(model_name, X_train_seq, y_train_seq):
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow is not installed.")
    _set_tf_seed(DL_SEED)
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    model = (build_lstm_model(input_shape) if model_name == 'LSTM'
             else build_gru_model(input_shape))
    callbacks = [EarlyStopping(monitor='val_loss', patience=DL_PATIENCE,
                               restore_best_weights=True, verbose=0)]
    model.fit(
        X_train_seq, y_train_seq, validation_split=0.10,
        epochs=DL_EPOCHS, batch_size=DL_BATCH_SIZE,
        shuffle=False, callbacks=callbacks, verbose=0)
    return model


def deep_learning_standard_prediction(model, test_df, feature_cols,
                                      x_scaler, y_scaler, lookback=5):
    valid = test_df.sort_values('cycle_id').copy()
    valid = valid.dropna(subset=feature_cols + ['SOH']).reset_index(drop=True)
    if len(valid) < lookback:
        return np.array([]), np.array([])
    X_raw = valid[feature_cols].values.astype(np.float32)
    X_scaled = x_scaler.transform(X_raw).astype(np.float32)
    X_seq, y_true = [], []
    for i in range(lookback - 1, len(valid)):
        X_seq.append(X_scaled[i - lookback + 1:i + 1])
        y_true.append(valid['SOH'].iloc[i])
    X_seq = np.asarray(X_seq, dtype=np.float32)
    pred_scaled = model.predict(X_seq, verbose=0).reshape(-1, 1)
    pred = y_scaler.inverse_transform(pred_scaled).ravel()
    return np.asarray(y_true), pred


def deep_learning_recursive_prediction(model, test_df, feature_cols,
                                       x_scaler, y_scaler,
                                       lookback=5, initial_soh=1.0,
                                       skip_first_n=None):
    if skip_first_n is None:
        skip_first_n = lookback - 1

    df = test_df.sort_values('cycle_id').copy().reset_index(drop=True)
    if len(df) == 0:
        return np.array([]), np.array([])

    work = df.copy()
    for c in ['SOH_lag1', 'SOH_lag2']:
        if c in work.columns:
            work[c] = initial_soh

    preds = []
    raw_rows = work[feature_cols].copy()

    for i in range(len(work)):
        if i == 0:
            pred = initial_soh
        else:
            if 'SOH_lag1' in feature_cols:
                raw_rows.loc[i, 'SOH_lag1'] = preds[i - 1]
            if 'SOH_lag2' in feature_cols:
                raw_rows.loc[i, 'SOH_lag2'] = preds[i - 2] if i >= 2 else initial_soh

            start = max(0, i - lookback + 1)
            for j in range(start, i + 1):
                if 'SOH_lag1' in feature_cols:
                    raw_rows.loc[j, 'SOH_lag1'] = preds[j - 1] if j >= 1 else initial_soh
                if 'SOH_lag2' in feature_cols:
                    raw_rows.loc[j, 'SOH_lag2'] = preds[j - 2] if j >= 2 else initial_soh

            seq_raw = raw_rows.iloc[start:i + 1].values.astype(np.float32)
            if len(seq_raw) < lookback:
                pad = np.repeat(seq_raw[[0]], lookback - len(seq_raw), axis=0)
                seq_raw = np.vstack([pad, seq_raw])
            seq_scaled = x_scaler.transform(seq_raw).astype(np.float32)
            pred_scaled = model.predict(seq_scaled[np.newaxis, :, :], verbose=0)
            pred = float(y_scaler.inverse_transform(
                pred_scaled.reshape(-1, 1))[0, 0])
        preds.append(pred)

    preds = np.asarray(preds)
    y_true = df['SOH'].values.astype(float)

    if skip_first_n > 0 and len(preds) > skip_first_n:
        preds = preds[skip_first_n:]
        y_true = y_true[skip_first_n:]

    return preds, y_true


def run_deep_learning_supplementary(train_df, test_df, feature_cols,
                                    model_name, lookback=5,
                                    standard_common_mask=None,
                                    recursive_skip=None):
    if not TF_AVAILABLE:
        return None

    train_work = train_df.copy()
    test_work = test_df.copy()

    train_valid = train_work.dropna(subset=feature_cols + ['SOH']).copy()
    x_scaler = StandardScaler().fit(train_valid[feature_cols].values)
    y_scaler = StandardScaler().fit(train_valid[['SOH']].values)

    train_scaled = train_work.copy()
    train_scaled[feature_cols] = x_scaler.transform(train_scaled[feature_cols].values)
    train_scaled['SOH'] = y_scaler.transform(train_scaled[['SOH']].values).ravel()

    X_train_seq, y_train_seq = create_sequence_data(
        train_scaled, feature_cols, target_col='SOH', lookback=lookback)
    if len(X_train_seq) == 0:
        return None

    model = train_deep_model(model_name, X_train_seq, y_train_seq)

    y_std, pred_std = deep_learning_standard_prediction(
        model, test_work, feature_cols, x_scaler, y_scaler, lookback)
    metrics_std = evaluate_metrics_only(y_std, pred_std) if len(y_std) else {
        'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}

    if recursive_skip is None:
        recursive_skip = lookback - 1

    pred_rec, y_rec = deep_learning_recursive_prediction(
        model, test_work, feature_cols, x_scaler, y_scaler,
        lookback=lookback, initial_soh=1.0,
        skip_first_n=recursive_skip)
    metrics_rec = evaluate_metrics_only(y_rec, pred_rec)

    return {
        'standard': metrics_std, 'recursive': metrics_rec,
        'standard_true': y_std, 'standard_pred': pred_std,
        'recursive_true': y_rec, 'recursive_pred': pred_rec,
        'n_std': len(y_std), 'n_rec': len(y_rec)
    }

def run_lag_free_ablation_deep(train_df, test_df, feature_cols,
                               model_name, common_test_mask=None,
                               lookback=DL_LOOKBACK):
    if not TF_AVAILABLE:
        return None

    lag_free_features = identify_lag_free_features(feature_cols)
    train_lf = train_df.dropna(subset=lag_free_features + ['SOH']).copy()

    if common_test_mask is not None:
        test_lf = test_df[common_test_mask].dropna(
            subset=lag_free_features + ['SOH']).copy()
    else:
        test_lf = test_df.dropna(subset=lag_free_features + ['SOH']).copy()

    if len(train_lf) < lookback or len(test_lf) < lookback:
        return None

    train_valid = train_lf.dropna(subset=lag_free_features + ['SOH']).copy()
    x_scaler = StandardScaler().fit(train_valid[lag_free_features].values)
    y_scaler = StandardScaler().fit(train_valid[['SOH']].values)

    train_scaled = train_lf.copy()
    train_scaled[lag_free_features] = x_scaler.transform(
        train_scaled[lag_free_features].values)
    train_scaled['SOH'] = y_scaler.transform(
        train_scaled[['SOH']].values).ravel()

    X_train_seq, y_train_seq = create_sequence_data(
        train_scaled, lag_free_features, target_col='SOH', lookback=lookback)
    if len(X_train_seq) == 0:
        return None

    model = train_deep_model(model_name, X_train_seq, y_train_seq)

    y_true, pred = deep_learning_standard_prediction(
        model, test_lf, lag_free_features, x_scaler, y_scaler, lookback)
    if len(y_true) == 0:
        return None

    metrics = evaluate_metrics_only(y_true, pred)

    return {
        'model': model,
        'metrics': metrics,
        'features': lag_free_features,
        'predictions': pred,
        'y_true': y_true,
        'n_test_cycles': len(test_lf)
    }
# ============================================================
# 8. STATISTIC
# ============================================================

def bootstrap_confidence_interval(data, n_bootstrap=10000, ci=95, seed=42):
    data = np.asarray(data).ravel()
    n = len(data)
    if n == 0:
        return {'ci_lower': np.nan, 'ci_upper': np.nan,
                'n_bootstrap': n_bootstrap, 'method': 'standard',
                'boot_mean': np.nan, 'boot_std': np.nan}

    rng = np.random.default_rng(seed)
    boot_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=n, replace=True)
        boot_means.append(np.mean(sample))

    boot_means = np.array(boot_means)
    lower = float(np.percentile(boot_means, (100 - ci) / 2))
    upper = float(np.percentile(boot_means, 100 - (100 - ci) / 2))
    return {'ci_lower': lower, 'ci_upper': upper,
            'n_bootstrap': n_bootstrap, 'method': 'standard',
            'boot_mean': float(np.mean(boot_means)),
            'boot_std': float(np.std(boot_means))}


def statistical_tests_standard_vs_recursive(std_vals, rec_vals, metric_name="RMSE"):
    std_vals = np.asarray(std_vals).ravel()
    rec_vals = np.asarray(rec_vals).ravel()

    if len(std_vals) < 2 or len(rec_vals) < 2:
        return {
            'metric': metric_name, 'n_batteries': int(min(len(std_vals), len(rec_vals))),
            'unit': 'battery-level', 'p_wilcoxon': np.nan,
            'significant_wilcoxon': False, 'cohen_d_z': np.nan,
            'effect_size': 'N/A', 'ci_95_lower': np.nan, 'ci_95_upper': np.nan,
            'bootstrap_n': 10000, 'bootstrap_method': 'standard',
            'mean_std': float(np.mean(std_vals)) if len(std_vals) else np.nan,
            'mean_rec': float(np.mean(rec_vals)) if len(rec_vals) else np.nan,
            'w_stat': np.nan, 'delta': np.nan}

    try:
        w_stat, p_w = wilcoxon(std_vals, rec_vals)
    except Exception:
        w_stat, p_w = np.nan, np.nan

    diff = std_vals - rec_vals
    diff_std = np.std(diff, ddof=1)
    cohen_d = float(np.mean(diff) / diff_std) if diff_std > 0 else 0.0
    effect_size = (
        'Büyük' if abs(cohen_d) > 0.8 else
        'Orta' if abs(cohen_d) > 0.5 else
        'Küçük' if abs(cohen_d) > 0.2 else 'İhmal Edilebilir')

    boot = bootstrap_confidence_interval(diff, n_bootstrap=10000)
    return {
        'metric': metric_name, 'n_batteries': int(len(std_vals)),
        'unit': 'battery-level',
        'p_wilcoxon': float(p_w) if not np.isnan(p_w) else np.nan,
        'significant_wilcoxon': bool(p_w < 0.05) if not np.isnan(p_w) else False,
        'cohen_d_z': cohen_d, 'effect_size': effect_size,
        'ci_95_lower': boot['ci_lower'], 'ci_95_upper': boot['ci_upper'],
        'bootstrap_n': boot['n_bootstrap'], 'bootstrap_method': boot['method'],
        'mean_std': float(np.mean(std_vals)),
        'mean_rec': float(np.mean(rec_vals)),
        'w_stat': float(w_stat) if not np.isnan(w_stat) else np.nan,
        'delta': float(np.mean(rec_vals) - np.mean(std_vals))
    }


def statistical_test_lag_li_vs_lag_free(
        lag_li_rmse_per_battery, lag_free_rmse_per_battery,
        metric_name="RMSE"):
    li = np.asarray(lag_li_rmse_per_battery).ravel()
    lf = np.asarray(lag_free_rmse_per_battery).ravel()

    if len(li) < 2 or len(lf) < 2 or len(li) != len(lf):
        return {'metric': metric_name, 'error': 'Yetersiz veri'}

    try:
        w_stat, p_w = wilcoxon(li, lf)
    except Exception:
        w_stat, p_w = np.nan, np.nan

    diff = li - lf
    diff_std = np.std(diff, ddof=1)
    cohen_d = float(np.mean(diff) / diff_std) if diff_std > 0 else 0.0

    effect_size = (
        'Büyük' if abs(cohen_d) > 0.8 else
        'Orta' if abs(cohen_d) > 0.5 else
        'Küçük' if abs(cohen_d) > 0.2 else 'İhmal Edilebilir')

    boot = bootstrap_confidence_interval(diff, n_bootstrap=10000)

    return {
        'metric': metric_name, 'n_batteries': int(len(li)),
        'unit': 'battery-level',
        'p_wilcoxon': float(p_w) if not np.isnan(p_w) else np.nan,
        'significant_wilcoxon': bool(p_w < 0.05) if not np.isnan(p_w) else False,
        'cohen_d_z': cohen_d, 'effect_size': effect_size,
        'ci_95_lower': boot['ci_lower'], 'ci_95_upper': boot['ci_upper'],
        'mean_lag_li': float(np.mean(li)),
        'mean_lag_free': float(np.mean(lf)),
        'delta': float(np.mean(li) - np.mean(lf)),
        'note': 'n=4 için betimleyici olarak yorumlanmalıdır.'
    }


def friedman_test_with_posthoc(model_results, metric='RMSE',
                               unit='battery', bonferroni=True):
    model_names = list(model_results.keys())
    data = [np.asarray(model_results[m]).ravel() for m in model_names]

    if len(data) >= 3 and all(len(d) == len(data[0]) for d in data):
        stat, p_friedman = friedmanchisquare(*data)
        significant = bool(p_friedman < 0.05)
    else:
        stat, p_friedman = np.nan, np.nan
        significant = False

    posthoc = {}
    posthoc_method = "N/A"
    bonferroni_results = {}
    n_pairs = len(model_names) * (len(model_names) - 1) // 2
    alpha_corrected = 0.05 / n_pairs if n_pairs > 0 else 0.05

    if significant and len(model_names) >= 3:
        if SP_AVAILABLE:
            try:
                data_matrix = pd.DataFrame(
                    {name: data[i] for i, name in enumerate(model_names)})
                nemenyi_result = sp.posthoc_nemenyi_friedman(data_matrix)
                posthoc_method = "Nemenyi (rank-based post-hoc)"
                for i in range(len(model_names)):
                    for j in range(i + 1, len(model_names)):
                        p_val = nemenyi_result.iloc[i, j]
                        posthoc[f"{model_names[i]} vs {model_names[j]}"] = {
                            'p_value': float(p_val),
                            'significant': bool(p_val < 0.05) if not np.isnan(p_val) else False,
                            'method': 'Nemenyi'}
            except Exception as e:
                print(f"  Nemenyi hatası: {e}")

        if bonferroni:
            for i in range(len(model_names)):
                for j in range(i + 1, len(model_names)):
                    try:
                        _, p_pair = wilcoxon(data[i], data[j])
                    except Exception:
                        p_pair = np.nan
                    bonferroni_results[f"{model_names[i]}_vs_{model_names[j]}"] = {
                        'p_raw': float(p_pair) if not np.isnan(p_pair) else np.nan,
                        'p_bonferroni': float(min(p_pair * n_pairs, 1.0))
                        if not np.isnan(p_pair) else np.nan,
                        'significant_bonferroni': bool(p_pair < alpha_corrected)
                        if not np.isnan(p_pair) else False}

    return {
        'metric': metric, 'unit': unit,
        'n_observations': int(len(data[0])) if data else 0,
        'n_models': len(model_names),
        'statistic': float(stat) if not np.isnan(stat) else np.nan,
        'p_value': float(p_friedman) if not np.isnan(p_friedman) else np.nan,
        'significant': significant,
        'posthoc': posthoc, 'posthoc_method': posthoc_method,
        'bonferroni_alpha': float(alpha_corrected),
        'bonferroni_pairs': bonferroni_results
    }


def compute_descriptive_per_battery_rank(results_df, metric='recursive_RMSE',
                                         model_names=['XGBoost', 'LSTM', 'GRU']):
    print("\n" + "=" * 70)
    print(f"DESCRIPTIVE PER-BATTERY RANK (metric={metric})")
    print("=" * 70)

    model_cols = {
        'XGBoost': f'xgb_{metric}', 'LSTM': f'lstm_{metric}',
        'GRU': f'gru_{metric}'}
    available_models = [m for m in model_names if model_cols[m] in results_df.columns]

    if len(available_models) < 2:
        return {}

    batteries = results_df['battery'].values
    rank_matrix = []
    for battery in batteries:
        idx = results_df[results_df['battery'] == battery].index[0]
        vals = [results_df.loc[idx, model_cols[m]] for m in available_models]
        rank_matrix.append(stats.rankdata(vals))

    rank_matrix = np.array(rank_matrix)
    rankings = {}
    for i, model in enumerate(available_models):
        rankings[model] = {
            'mean_rank': float(np.mean(rank_matrix[:, i])),
            'ranks_per_battery': rank_matrix[:, i].tolist(),
            'batteries': [str(b) for b in batteries]}

    sorted_models = sorted(rankings.items(), key=lambda x: x[1]['mean_rank'])
    for rank_pos, (model, info) in enumerate(sorted_models, start=1):
        print(f"  #{rank_pos} {model}: mean rank = {info['mean_rank']:.2f}")
    return rankings


def comprehensive_statistical_report_multi(
        results_df, all_predictions,
        model_names=['XGBoost', 'LSTM', 'GRU']):
    report = {}

    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS: NASA (BATTERY-LEVEL, n=4)")
    print("=" * 70)

    model_map = {
        'XGBoost': ('xgb_standard_RMSE', 'xgb_recursive_RMSE',
                    'xgb_standard_MAE', 'xgb_recursive_MAE',
                    'xgb_standard_MAPE', 'xgb_recursive_MAPE'),
        'LSTM': ('lstm_standard_RMSE', 'lstm_recursive_RMSE',
                 'lstm_standard_MAE', 'lstm_recursive_MAE',
                 'lstm_standard_MAPE', 'lstm_recursive_MAPE'),
        'GRU': ('gru_standard_RMSE', 'gru_recursive_RMSE',
                'gru_standard_MAE', 'gru_recursive_MAE',
                'gru_standard_MAPE', 'gru_recursive_MAPE')}

    for model in model_names:
        if model in model_map:
            std_rmse, rec_rmse, std_mae, rec_mae, std_mape, rec_mape = model_map[model]
            print(f"\n{model}:")
            for metric_name, std_col, rec_col in [
                ('RMSE', std_rmse, rec_rmse),
                ('MAE', std_mae, rec_mae),
                ('MAPE', std_mape, rec_mape)]:
                test = statistical_tests_standard_vs_recursive(
                    results_df[std_col].values, results_df[rec_col].values,
                    metric_name)
                print(f"  {metric_name}: Std={test['mean_std']:.6f}, "
                      f"Rec={test['mean_rec']:.6f}, "
                      f"Cohen's d_z={test['cohen_d_z']:.4f}")
                report[f'{model}_{metric_name}_test'] = test

    if len(results_df) >= 3:
        model_results = {
            'XGBoost': results_df['xgb_recursive_RMSE'].values,
            'LSTM': results_df['lstm_recursive_RMSE'].values,
            'GRU': results_df['gru_recursive_RMSE'].values}
        friedman_results = friedman_test_with_posthoc(
            model_results, metric='RMSE', unit='battery', bonferroni=True)
        report['friedman_test'] = friedman_results
        print(f"\nFriedman chi2={friedman_results['statistic']:.4f}, "
              f"p={friedman_results['p_value']:.6f}")

    report['descriptive_per_battery_rank'] = compute_descriptive_per_battery_rank(
        results_df, metric='recursive_RMSE', model_names=model_names)

    return report


# ============================================================
# 10. HYBRID XGBoost + RIDGE
# ============================================================

from sklearn.linear_model import Ridge

HYB_INIT_SOH = 1.0
HYB_SOH_MIN, HYB_SOH_MAX = 0.5, 1.0
HYB_K_OPTIONS = [10, 20, 30]
HYB_W_FIXED = 0.5
HYB_RIDGE_ALPHA = 10.0
HYB_LAG_NOISE_SD = 0.03
HYB_N_NOISY_COPIES = 2
HYB_PLOT_VARIANT = 'v9'
HYB_ALREADY_RELATIVE = ["voltage_degradation_adaptive", "temp_increase_adaptive",
                        "voltage_drop_rate", "temp_rise_rate"]


def hybrid_make_relative(df, feats, K):

    rel_cols = [c for c in feats if "SOH_lag" not in c and c not in HYB_ALREADY_RELATIVE]
    parts = []
    for _, g in df.groupby("battery_id", sort=False):
        g = g.copy()
        early = pd.Series(np.arange(len(g)) < K, index=g.index)
        for c in rel_cols:
            col = g[c].astype(float)
            cum = col.expanding(min_periods=1).mean()
            fixed = col.iloc[:K].mean()
            ref = cum.where(early, fixed)
            g[c] = col - ref
        parts.append(g)
    return pd.concat(parts).loc[df.index]


def hybrid_make_xgb(cols, monotone=False):
    kw = dict(n_estimators=400, max_depth=4, learning_rate=0.02, subsample=0.8,
              colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
              min_child_weight=3, random_state=42, n_jobs=-1)
    if monotone:
        kw["monotone_constraints"] = tuple(
            1 if c in ("SOH_lag1", "SOH_lag2") else 0 for c in cols)
    return XGBRegressor(**kw)


class HybridBundle:


    def __init__(self, train_df, feats):
        self.feats = feats
        self.sc = StandardScaler()
        X = self.sc.fit_transform(train_df[feats])
        y = train_df["SOH"].values
        self.m = {"xgb": hybrid_make_xgb(feats, False).fit(X, y),
                  "mono": hybrid_make_xgb(feats, True).fit(X, y),
                  "ridge": Ridge(alpha=HYB_RIDGE_ALPHA).fit(X, y)}
        self.j1, self.j2 = feats.index("SOH_lag1"), feats.index("SOH_lag2")

    def rollout(self, df, tree_key, w, init=HYB_INIT_SOH):
        """Gerçek SOH yok. y_hat = w*tree + (1-w)*ridge; lag'ler kendi tahminlerinden beslenir."""
        df = df.reset_index(drop=True)
        Xs = self.sc.transform(df[self.feats].values.astype(float))
        m1, s1 = self.sc.mean_[self.j1], self.sc.scale_[self.j1]
        m2, s2 = self.sc.mean_[self.j2], self.sc.scale_[self.j2]
        n = len(df)
        p = np.empty(n)
        p[0] = np.clip(init, HYB_SOH_MIN, HYB_SOH_MAX)
        for i in range(1, n):
            a1 = p[i - 1]
            a2 = p[i - 2] if i >= 2 else p[0]
            row = Xs[i].copy()
            row[self.j1] = (a1 - m1) / s1
            row[self.j2] = (a2 - m2) / s2
            r = row.reshape(1, -1)
            v = 0.0
            if w > 0:
                v += w * float(self.m[tree_key].predict(r)[0])
            if w < 1:
                v += (1 - w) * float(self.m["ridge"].predict(r)[0])
            p[i] = np.clip(v, HYB_SOH_MIN, HYB_SOH_MAX)
        return p


def hybrid_augment_noisy_lags(train_df, sd=HYB_LAG_NOISE_SD,
                              copies=HYB_N_NOISY_COPIES, seed=0):

    rng = np.random.default_rng(seed)
    parts = [train_df]
    for _ in range(copies):
        c = train_df.copy()
        e = rng.normal(0.0, sd, len(c))
        c["SOH_lag1"] = np.clip(c["SOH_lag1"].values + e + rng.normal(0, sd / 6, len(c)),
                                HYB_SOH_MIN, 1.05)
        c["SOH_lag2"] = np.clip(c["SOH_lag2"].values + e + rng.normal(0, sd / 6, len(c)),
                                HYB_SOH_MIN, 1.05)
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def run_hybrid_xgb_ensemble(train_df, test_df_common, rel_frames, feats):

    tr_raw = train_df.reset_index(drop=True)
    te_raw = test_df_common.reset_index(drop=True)

    bun_raw = HybridBundle(tr_raw, feats)
    bun_raw_n = HybridBundle(hybrid_augment_noisy_lags(tr_raw), feats)
    raw_members = {
        "BASE (XGB)": bun_raw.rollout(te_raw, "xgb", 1.0),
        "RAW hybrid": bun_raw.rollout(te_raw, "mono", HYB_W_FIXED),
        "RAW hybrid noisy-lag": bun_raw_n.rollout(te_raw, "mono", HYB_W_FIXED),
    }

    rel_members = {}
    for K in HYB_K_OPTIONS:
        d = rel_frames[K]
        tr_rel = d.loc[train_df.index].reset_index(drop=True)
        te_rel = d.loc[test_df_common.index].reset_index(drop=True)
        assert len(te_rel) == len(te_raw)
        rel_members[f"REL hybrid K={K}"] = HybridBundle(tr_rel, feats).rollout(
            te_rel, "mono", HYB_W_FIXED)
        rel_members[f"REL hybrid noisy-lag K={K}"] = HybridBundle(
            hybrid_augment_noisy_lags(tr_rel), feats).rollout(te_rel, "mono", HYB_W_FIXED)

    ens = (0.5 * np.mean(list(raw_members.values()), axis=0)
           + 0.5 * np.mean(list(rel_members.values()), axis=0))
    plain_r = [p for k, p in raw_members.items() if 'noisy' not in k]
    plain_l = [p for k, p in rel_members.items() if 'noisy' not in k]
    ens_v8 = 0.5 * np.mean(plain_r, axis=0) + 0.5 * np.mean(plain_l, axis=0)
    return {'ensemble': ens, 'ensemble_v8': ens_v8,
            'members': {**raw_members, **rel_members}}


def plot_figure2_hybrid_recursive(all_predictions, output_dir):
    """Figure 2a-d (ayrı) ve 2x2 birleşik: Actual, XGBoost Recursive (baseline), XGBoost Hybrid."""
    batteries = [b for b in all_predictions if 'hybrid_recursive' in all_predictions[b]]
    letters = "abcdefgh"

    def _rmse(y, p):
        return evaluate_metrics_only(y, p)['RMSE']

    for idx, b in enumerate(batteries):
        ap = all_predictions[b]
        y, base, hyb = ap['true'], ap['recursive'], ap['hybrid_recursive']
        fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
        x = np.arange(len(y))
        ax.plot(x, y, 'b-', lw=1.8, label='Actual SOH')
        ax.plot(x, base, 'r--', lw=1.3,
                label=f'XGBoost Recursive (RMSE={_rmse(y, base):.4f})')
        ax.plot(x, hyb, color='green', lw=1.7,
                label=f'XGBoost Hybrid (RMSE={_rmse(y, hyb):.4f})')
        ax.fill_between(x, y, hyb, color='gray', alpha=0.3, label='Error gap (hybrid)')
        ax.set_title(f'Figure 2{letters[idx]}. Actual vs. predicted SOH for {b}\n'
                     f'(XGBoost Hybrid Recursive)')
        ax.set_xlabel('Cycle Number')
        ax.set_ylabel('SOH')
        ax.set_ylim(0.5, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f'fig2{letters[idx]}_{b}_hybrid.png'))
        plt.close(fig)

    n = len(batteries)
    if n == 0:
        return
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(11, 4.25 * nrows), dpi=300, squeeze=False)
    for idx, b in enumerate(batteries):
        ax = axes[idx // 2][idx % 2]
        ap = all_predictions[b]
        y, base, hyb = ap['true'], ap['recursive'], ap['hybrid_recursive']
        x = np.arange(len(y))
        ax.plot(x, y, 'b-', lw=1.8, label='Actual SOH')
        ax.plot(x, base, 'r--', lw=1.2,
                label=f'XGBoost Recursive (RMSE={_rmse(y, base):.4f})')
        ax.plot(x, hyb, color='green', lw=1.6,
                label=f'XGBoost Hybrid (RMSE={_rmse(y, hyb):.4f})')
        ax.fill_between(x, y, hyb, color='gray', alpha=0.3)
        ax.set_title(f'({letters[idx]}) {b}')
        ax.set_xlabel('Cycle Number')
        ax.set_ylabel('SOH')
        ax.set_ylim(0.5, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc='upper right')
    for j in range(n, nrows * 2):
        axes[j // 2][j % 2].axis('off')
    fig.suptitle('Figure 2. Actual vs. predicted SOH (Recursive, no access to true SOH)')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig2_combined_hybrid.png'))
    plt.close(fig)


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main_pipeline_multi(files):
    print("=" * 70)
    print("MULTI-BATTERY SOH PREDICTION - MAJOR FIX v5")
    print("=" * 70)

    base_path = os.path.dirname(list(files.values())[0])
    output_dir = os.path.join(base_path, "soh_analysis_results_multi_majorfix_v5")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nResults will be saved to: {output_dir}")

    all_data = []
    for name, path in files.items():
        print(f"   Loading {name}...")
        df = pd.read_csv(path)
        df_feat = extract_cycle_features_no_leakage_multi(df)
        df_feat['battery_id'] = name
        all_data.append(df_feat)

    final_df = pd.concat(all_data, ignore_index=True)
    final_df = final_df.sort_values(['battery_id', 'cycle_id'])
    final_df = create_rolling_features_no_leakage_multi(final_df, window=3)
    final_df = final_df.groupby('battery_id').apply(
        add_degradation_features_adaptive_multi).reset_index(drop=True)

    exclude_cols = ['SOH', 'battery_id', 'cycle_id']
    feature_cols = [c for c in final_df.columns if c not in exclude_cols]
    batteries = final_df['battery_id'].unique()

    print(f"\n2. Features: {len(feature_cols)}, Batteries: {batteries}")
    print(f"   Total samples: {len(final_df)}")


    hybrid_feats = feature_cols + ['SOH_lag1', 'SOH_lag2']
    hybrid_full = add_lag_features_no_initial_gt_multi(final_df)
    hybrid_rel_frames = {K: hybrid_make_relative(hybrid_full, hybrid_feats, K)
                         for K in HYB_K_OPTIONS}
    hybrid_member_rows = []

    results = {k: [] for k in [
        'battery',
        'xgb_standard_RMSE', 'xgb_recursive_RMSE',
        'xgb_standard_MAE', 'xgb_recursive_MAE',
        'xgb_standard_MAPE', 'xgb_recursive_MAPE',
        'xgb_beta1_std', 'xgb_beta1_rec',
        'xgb_horizon_std_RMSE_h1', 'xgb_horizon_rec_RMSE_h1',
        'xgb_horizon_std_RMSE_h5', 'xgb_horizon_rec_RMSE_h5',
        'xgb_horizon_std_RMSE_h10', 'xgb_horizon_rec_RMSE_h10',
        'xgb_horizon_std_RMSE_h20', 'xgb_horizon_rec_RMSE_h20',
        'xgb_horizon_std_RMSE_h50', 'xgb_horizon_rec_RMSE_h50',
        'lstm_standard_RMSE', 'lstm_recursive_RMSE',
        'lstm_standard_MAE', 'lstm_recursive_MAE',
        'lstm_standard_MAPE', 'lstm_recursive_MAPE',
        'lstm_beta1_std', 'lstm_beta1_rec',
        'lstm_horizon_std_RMSE_h1', 'lstm_horizon_rec_RMSE_h1',
        'lstm_horizon_std_RMSE_h5', 'lstm_horizon_rec_RMSE_h5',
        'lstm_horizon_std_RMSE_h10', 'lstm_horizon_rec_RMSE_h10',
        'lstm_horizon_std_RMSE_h20', 'lstm_horizon_rec_RMSE_h20',
        'lstm_horizon_std_RMSE_h50', 'lstm_horizon_rec_RMSE_h50',
        'gru_standard_RMSE', 'gru_recursive_RMSE',
        'gru_standard_MAE', 'gru_recursive_MAE',
        'gru_standard_MAPE', 'gru_recursive_MAPE',
        'gru_beta1_std', 'gru_beta1_rec',
        'gru_horizon_std_RMSE_h1', 'gru_horizon_rec_RMSE_h1',
        'gru_horizon_std_RMSE_h5', 'gru_horizon_rec_RMSE_h5',
        'gru_horizon_std_RMSE_h10', 'gru_horizon_rec_RMSE_h10',
        'gru_horizon_std_RMSE_h20', 'gru_horizon_rec_RMSE_h20',
        'gru_horizon_std_RMSE_h50', 'gru_horizon_rec_RMSE_h50',
        'persistence_RMSE', 'persistence_MAE', 'persistence_MAPE']}

    for _k in ['xgb_hybrid_recursive_RMSE', 'xgb_hybrid_recursive_MAE',
               'xgb_hybrid_recursive_MAPE',
               'xgb_hybrid_v8_recursive_RMSE', 'xgb_hybrid_v9_recursive_RMSE']:
        results[_k] = []

    all_predictions = {}
    all_shap_results = {}
    ablation_lag_li = {'XGBoost': {}, 'LSTM': {}, 'GRU': {}}
    ablation_lag_free = {'XGBoost': {}, 'LSTM': {}, 'GRU': {}}
    ablation_shap_results = {}

    for test_battery in batteries:
        print(f"\n{'=' * 50}\nTEST BATTERY: {test_battery}\n{'=' * 50}")

        train_df = final_df[final_df['battery_id'] != test_battery].copy()
        test_df = final_df[final_df['battery_id'] == test_battery].copy()

        train_df = add_lag_features_no_initial_gt_multi(train_df).dropna()
        test_df_full = add_lag_features_no_initial_gt_multi(test_df)

        lag_features = feature_cols + ['SOH_lag1', 'SOH_lag2']
        lag_features = [f for f in lag_features if f in train_df.columns]

        common_test_mask = test_df_full[['SOH_lag1', 'SOH_lag2']].notna().all(axis=1)
        test_df_common = test_df_full[common_test_mask].copy()

        # XGBoost
        print("   XGBoost (lag'li)...")
        X_train = train_df[lag_features]
        y_train = train_df['SOH']
        groups_train = train_df['battery_id']
        model_xgb = tune_xgboost_battery_aware(X_train, y_train, groups_train)

        X_test_common = test_df_common[lag_features]
        y_test_common = test_df_common['SOH']
        pred_xgb_std = model_xgb.predict(X_test_common)
        m_xgb_std = evaluate_metrics_only(y_test_common, pred_xgb_std)

        pred_xgb_rec = recursive_forecast_deployment_realistic_multi(
            model_xgb, test_df_common, lag_features, scaler=None,
            initial_soh_known=False)
        m_xgb_rec = evaluate_metrics_only(
            test_df_common['SOH'].values, pred_xgb_rec)

        horizon_xgb_std = evaluate_horizon_performance_metrics_only(
            test_df_common['SOH'].values, pred_xgb_std)
        horizon_xgb_rec = evaluate_horizon_performance_metrics_only(
            test_df_common['SOH'].values, pred_xgb_rec)

        print(f"   XGB Std (common test) -> RMSE: {m_xgb_std['RMSE']:.6f}, n={m_xgb_std['n']}")
        print(f"   XGB Rec (common test) -> RMSE: {m_xgb_rec['RMSE']:.6f}, n={m_xgb_rec['n']}")
        print(f"   XGB beta1 Std: {horizon_xgb_std.get('absolute_error_temporal_slope_beta1', np.nan):.6f}, "
              f"Rec: {horizon_xgb_rec.get('absolute_error_temporal_slope_beta1', np.nan):.6f}")

        all_predictions[test_battery] = {
            'true': test_df_common['SOH'].values,
            'recursive': pred_xgb_rec, 'standard': pred_xgb_std}

        # --- HYBRID (v9): XGBoost+Ridge topluluğu (Figure 2) ---
        print("   XGBoost Hybrid (v9 topluluk)...")
        hyb_out = run_hybrid_xgb_ensemble(
            train_df, test_df_common, hybrid_rel_frames, hybrid_feats)
        _y = test_df_common['SOH'].values
        _hyb_v9, _hyb_v8 = hyb_out['ensemble'], hyb_out['ensemble_v8']
        _hyb_sel = _hyb_v9 if HYB_PLOT_VARIANT == 'v9' else _hyb_v8
        m_hyb = evaluate_metrics_only(_y, _hyb_sel)
        m_hyb_v8 = evaluate_metrics_only(_y, _hyb_v8)
        m_hyb_v9 = evaluate_metrics_only(_y, _hyb_v9)
        all_predictions[test_battery]['hybrid_recursive'] = _hyb_sel
        all_predictions[test_battery]['hybrid_v8'] = _hyb_v8
        all_predictions[test_battery]['hybrid_v9'] = _hyb_v9
        for _name, _pred in hyb_out['members'].items():
            _mm = evaluate_metrics_only(test_df_common['SOH'].values, _pred)
            hybrid_member_rows.append({'battery': test_battery, 'member': _name, **_mm})
        print(f"   XGB Rec baseline: {m_xgb_rec['RMSE']:.6f} | Hybrid v8: {m_hyb_v8['RMSE']:.6f} "
              f"| Hybrid v9: {m_hyb_v9['RMSE']:.6f}")

        ablation_lag_li['XGBoost'][test_battery] = {
            'standard_RMSE': m_xgb_std['RMSE'],
            'standard_MAE': m_xgb_std['MAE'],
            'recursive_RMSE': m_xgb_rec['RMSE'],
            'recursive_MAE': m_xgb_rec['MAE']}

        print("   XGBoost (lag'siz ablation, tuned)...")
        lag_free_out = run_lag_free_ablation_xgboost(
            train_df, test_df_full, feature_cols,
            use_tuning=True, common_test_mask=common_test_mask)
        if lag_free_out:
            m_xgb_lf_std = lag_free_out['metrics']
            print(f"   XGB Lag-siz Std -> RMSE: {m_xgb_lf_std['RMSE']:.6f}")
            ablation_lag_free['XGBoost'][test_battery] = {
                'standard_RMSE': m_xgb_lf_std['RMSE'],
                'standard_MAE': m_xgb_lf_std['MAE']}

            try:
                X_test_lf = test_df_common[lag_free_out['features']].iloc[:100].values
                ablation_shap_results[test_battery] = shap_lag_free_analysis(
                    lag_free_out['model'], lag_free_out['features'], X_test_lf)
            except Exception as e:
                print(f"   SHAP (lag-free) hatası: {e}")

        try:
            ns = min(100, len(X_test_common))
            shap_res = physical_interpretation_analysis(
                model_xgb, lag_features, X_test_common.iloc[:ns].values)
            all_shap_results[test_battery] = shap_res
        except Exception as e:
            print(f"   SHAP note: {e}")

        y_tp = test_df_common['SOH'].values[1:]
        y_pp = test_df_common['SOH'].shift(1).dropna().values
        m_pers = evaluate_metrics_only(y_tp, y_pp) if len(y_tp) > 0 else {
            'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}

        # LSTM
        if TF_AVAILABLE:
            print("   LSTM (lag'li)...")
            try:
                lstm_out = run_deep_learning_supplementary(
                    train_df, test_df_full, lag_features, 'LSTM', DL_LOOKBACK)
                if lstm_out:
                    m_lstm_std = lstm_out['standard']
                    m_lstm_rec = lstm_out['recursive']
                    all_predictions[test_battery]['lstm_recursive'] = lstm_out['recursive_pred']
                    ablation_lag_li['LSTM'][test_battery] = {
                        'standard_RMSE': m_lstm_std['RMSE'],
                        'standard_MAE': m_lstm_std['MAE'],
                        'recursive_RMSE': m_lstm_rec['RMSE'],
                        'recursive_MAE': m_lstm_rec['MAE']}

                    horizon_lstm_std = evaluate_horizon_performance_metrics_only(
                        lstm_out['standard_true'], lstm_out['standard_pred'])
                    horizon_lstm_rec = evaluate_horizon_performance_metrics_only(
                        lstm_out['recursive_true'], lstm_out['recursive_pred'])

                    print(f"   LSTM Std -> RMSE: {m_lstm_std['RMSE']:.6f}, "
                          f"Rec -> RMSE: {m_lstm_rec['RMSE']:.6f}")
                    print(f"   LSTM beta1 Std: {horizon_lstm_std.get('absolute_error_temporal_slope_beta1', np.nan):.6f}, "
                          f"Rec: {horizon_lstm_rec.get('absolute_error_temporal_slope_beta1', np.nan):.6f}")
                else:
                    raise RuntimeError('No sequence data')
            except Exception as e:
                print(f"   LSTM failed: {e}")
                m_lstm_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
                m_lstm_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
                horizon_lstm_std = {'absolute_error_temporal_slope_beta1': np.nan}
                horizon_lstm_rec = {'absolute_error_temporal_slope_beta1': np.nan}
        else:
            m_lstm_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
            m_lstm_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
            horizon_lstm_std = {'absolute_error_temporal_slope_beta1': np.nan}
            horizon_lstm_rec = {'absolute_error_temporal_slope_beta1': np.nan}

        if TF_AVAILABLE:
            try:
                lstm_lf = run_lag_free_ablation_deep(
                    train_df, test_df_full, feature_cols, 'LSTM',
                    common_test_mask=common_test_mask)
                if lstm_lf:
                    m_lstm_lf = lstm_lf['metrics']
                    ablation_lag_free['LSTM'][test_battery] = {
                        'standard_RMSE': m_lstm_lf['RMSE'],
                        'standard_MAE': m_lstm_lf['MAE']}
            except Exception as e:
                print(f"   LSTM lag-free failed: {e}")

        # GRU
        if TF_AVAILABLE:
            print("   GRU (lag'li)...")
            try:
                gru_out = run_deep_learning_supplementary(
                    train_df, test_df_full, lag_features, 'GRU', DL_LOOKBACK)
                if gru_out:
                    m_gru_std = gru_out['standard']
                    m_gru_rec = gru_out['recursive']
                    all_predictions[test_battery]['gru_recursive'] = gru_out['recursive_pred']
                    ablation_lag_li['GRU'][test_battery] = {
                        'standard_RMSE': m_gru_std['RMSE'],
                        'standard_MAE': m_gru_std['MAE'],
                        'recursive_RMSE': m_gru_rec['RMSE'],
                        'recursive_MAE': m_gru_rec['MAE']}

                    horizon_gru_std = evaluate_horizon_performance_metrics_only(
                        gru_out['standard_true'], gru_out['standard_pred'])
                    horizon_gru_rec = evaluate_horizon_performance_metrics_only(
                        gru_out['recursive_true'], gru_out['recursive_pred'])

                    print(f"   GRU Std -> RMSE: {m_gru_std['RMSE']:.6f}, "
                          f"Rec -> RMSE: {m_gru_rec['RMSE']:.6f}")
                    print(f"   GRU beta1 Std: {horizon_gru_std.get('absolute_error_temporal_slope_beta1', np.nan):.6f}, "
                          f"Rec: {horizon_gru_rec.get('absolute_error_temporal_slope_beta1', np.nan):.6f}")
                else:
                    raise RuntimeError('No sequence data')
            except Exception as e:
                print(f"   GRU failed: {e}")
                m_gru_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
                m_gru_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
                horizon_gru_std = {'absolute_error_temporal_slope_beta1': np.nan}
                horizon_gru_rec = {'absolute_error_temporal_slope_beta1': np.nan}
        else:
            m_gru_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
            m_gru_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
            horizon_gru_std = {'absolute_error_temporal_slope_beta1': np.nan}
            horizon_gru_rec = {'absolute_error_temporal_slope_beta1': np.nan}

        if TF_AVAILABLE:
            try:
                gru_lf = run_lag_free_ablation_deep(
                    train_df, test_df_full, feature_cols, 'GRU',
                    common_test_mask=common_test_mask)
                if gru_lf:
                    m_gru_lf = gru_lf['metrics']
                    ablation_lag_free['GRU'][test_battery] = {
                        'standard_RMSE': m_gru_lf['RMSE'],
                        'standard_MAE': m_gru_lf['MAE']}
            except Exception as e:
                print(f"   GRU lag-free failed: {e}")

        # Sonuçları kaydet
        results['battery'].append(test_battery)
        for prefix, m_std, m_rec in [('xgb', m_xgb_std, m_xgb_rec),
                                     ('lstm', m_lstm_std, m_lstm_rec),
                                     ('gru', m_gru_std, m_gru_rec)]:
            results[f'{prefix}_standard_RMSE'].append(m_std['RMSE'])
            results[f'{prefix}_recursive_RMSE'].append(m_rec['RMSE'])
            results[f'{prefix}_standard_MAE'].append(m_std['MAE'])
            results[f'{prefix}_recursive_MAE'].append(m_rec['MAE'])
            results[f'{prefix}_standard_MAPE'].append(m_std['MAPE'])
            results[f'{prefix}_recursive_MAPE'].append(m_rec['MAPE'])

        results['xgb_beta1_std'].append(horizon_xgb_std.get('absolute_error_temporal_slope_beta1', np.nan))
        results['xgb_beta1_rec'].append(horizon_xgb_rec.get('absolute_error_temporal_slope_beta1', np.nan))
        results['xgb_horizon_std_RMSE_h1'].append(horizon_xgb_std.get('horizon_1_RMSE', np.nan))
        results['xgb_horizon_rec_RMSE_h1'].append(horizon_xgb_rec.get('horizon_1_RMSE', np.nan))
        results['xgb_horizon_std_RMSE_h5'].append(horizon_xgb_std.get('horizon_5_RMSE', np.nan))
        results['xgb_horizon_rec_RMSE_h5'].append(horizon_xgb_rec.get('horizon_5_RMSE', np.nan))
        results['xgb_horizon_std_RMSE_h10'].append(horizon_xgb_std.get('horizon_10_RMSE', np.nan))
        results['xgb_horizon_rec_RMSE_h10'].append(horizon_xgb_rec.get('horizon_10_RMSE', np.nan))
        results['xgb_horizon_std_RMSE_h20'].append(horizon_xgb_std.get('horizon_20_RMSE', np.nan))
        results['xgb_horizon_rec_RMSE_h20'].append(horizon_xgb_rec.get('horizon_20_RMSE', np.nan))
        results['xgb_horizon_std_RMSE_h50'].append(horizon_xgb_std.get('horizon_50_RMSE', np.nan))
        results['xgb_horizon_rec_RMSE_h50'].append(horizon_xgb_rec.get('horizon_50_RMSE', np.nan))

        results['lstm_beta1_std'].append(horizon_lstm_std.get('absolute_error_temporal_slope_beta1', np.nan))
        results['lstm_beta1_rec'].append(horizon_lstm_rec.get('absolute_error_temporal_slope_beta1', np.nan))
        results['lstm_horizon_std_RMSE_h1'].append(horizon_lstm_std.get('horizon_1_RMSE', np.nan))
        results['lstm_horizon_rec_RMSE_h1'].append(horizon_lstm_rec.get('horizon_1_RMSE', np.nan))
        results['lstm_horizon_std_RMSE_h5'].append(horizon_lstm_std.get('horizon_5_RMSE', np.nan))
        results['lstm_horizon_rec_RMSE_h5'].append(horizon_lstm_rec.get('horizon_5_RMSE', np.nan))
        results['lstm_horizon_std_RMSE_h10'].append(horizon_lstm_std.get('horizon_10_RMSE', np.nan))
        results['lstm_horizon_rec_RMSE_h10'].append(horizon_lstm_rec.get('horizon_10_RMSE', np.nan))
        results['lstm_horizon_std_RMSE_h20'].append(horizon_lstm_std.get('horizon_20_RMSE', np.nan))
        results['lstm_horizon_rec_RMSE_h20'].append(horizon_lstm_rec.get('horizon_20_RMSE', np.nan))
        results['lstm_horizon_std_RMSE_h50'].append(horizon_lstm_std.get('horizon_50_RMSE', np.nan))
        results['lstm_horizon_rec_RMSE_h50'].append(horizon_lstm_rec.get('horizon_50_RMSE', np.nan))

        results['gru_beta1_std'].append(horizon_gru_std.get('absolute_error_temporal_slope_beta1', np.nan))
        results['gru_beta1_rec'].append(horizon_gru_rec.get('absolute_error_temporal_slope_beta1', np.nan))
        results['gru_horizon_std_RMSE_h1'].append(horizon_gru_std.get('horizon_1_RMSE', np.nan))
        results['gru_horizon_rec_RMSE_h1'].append(horizon_gru_rec.get('horizon_1_RMSE', np.nan))
        results['gru_horizon_std_RMSE_h5'].append(horizon_gru_std.get('horizon_5_RMSE', np.nan))
        results['gru_horizon_rec_RMSE_h5'].append(horizon_gru_rec.get('horizon_5_RMSE', np.nan))
        results['gru_horizon_std_RMSE_h10'].append(horizon_gru_std.get('horizon_10_RMSE', np.nan))
        results['gru_horizon_rec_RMSE_h10'].append(horizon_gru_rec.get('horizon_10_RMSE', np.nan))
        results['gru_horizon_std_RMSE_h20'].append(horizon_gru_std.get('horizon_20_RMSE', np.nan))
        results['gru_horizon_rec_RMSE_h20'].append(horizon_gru_rec.get('horizon_20_RMSE', np.nan))
        results['gru_horizon_std_RMSE_h50'].append(horizon_gru_std.get('horizon_50_RMSE', np.nan))
        results['gru_horizon_rec_RMSE_h50'].append(horizon_gru_rec.get('horizon_50_RMSE', np.nan))

        results['persistence_RMSE'].append(m_pers['RMSE'])
        results['persistence_MAE'].append(m_pers['MAE'])
        results['persistence_MAPE'].append(m_pers['MAPE'])

        results['xgb_hybrid_recursive_RMSE'].append(m_hyb['RMSE'])
        results['xgb_hybrid_recursive_MAE'].append(m_hyb['MAE'])
        results['xgb_hybrid_recursive_MAPE'].append(m_hyb['MAPE'])
        results['xgb_hybrid_v8_recursive_RMSE'].append(m_hyb_v8['RMSE'])
        results['xgb_hybrid_v9_recursive_RMSE'].append(m_hyb_v9['RMSE'])

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(output_dir, 'results_multi_v5.csv'), index=False)


    print("\n" + "=" * 70)
    print("FIGURE 2: XGBoost Recursive (baseline) vs XGBoost Hybrid (v9)")
    print("=" * 70)
    hyb_cmp = results_df[['battery', 'xgb_recursive_RMSE',
                          'xgb_hybrid_v8_recursive_RMSE', 'xgb_hybrid_v9_recursive_RMSE']].copy()
    hyb_cmp.columns = ['battery', 'baseline', 'hybrid_v8', 'hybrid_v9']
    hyb_cmp['v8_change_%'] = 100.0 * (hyb_cmp['hybrid_v8'] - hyb_cmp['baseline']) / hyb_cmp['baseline']
    hyb_cmp['v9_change_%'] = 100.0 * (hyb_cmp['hybrid_v9'] - hyb_cmp['baseline']) / hyb_cmp['baseline']
    print(hyb_cmp.to_string(index=False))
    _mb = hyb_cmp['baseline'].mean()
    for _v in ['hybrid_v8', 'hybrid_v9']:
        _mv = hyb_cmp[_v].mean()
        print(f"  Ortalama RMSE: baseline={_mb:.6f}  {_v}={_mv:.6f}  "
              f"değişim={100.0 * (_mv - _mb) / _mb:+.2f}%  "
              f"| baseline'ı geçen batarya: {int((hyb_cmp[_v] < hyb_cmp['baseline']).sum())}/{len(hyb_cmp)} "
              f"| en kötü değişim: {(100.0 * (hyb_cmp[_v] - hyb_cmp['baseline']) / hyb_cmp['baseline']).max():+.1f}%")
    print(f"  Figure 2'de çizilen varyant: {HYB_PLOT_VARIANT}")
    hyb_cmp.to_csv(os.path.join(output_dir, 'hybrid_vs_baseline_v9.csv'), index=False)
    pd.DataFrame(hybrid_member_rows).to_csv(
        os.path.join(output_dir, 'hybrid_members_v9.csv'), index=False)
    plot_figure2_hybrid_recursive(all_predictions, output_dir)

    if all_shap_results:
        pd.DataFrame(all_shap_results).T.to_csv(
            os.path.join(output_dir, 'shap_lagli_v5.csv'))

    print("\n" + "=" * 70)
    print("LAG-FREE ABLATION ÖZETİ")
    print("=" * 70)

    ablation_rows = []
    ablation_stat_tests = {}
    for model_name in ['XGBoost', 'LSTM', 'GRU']:
        li = ablation_lag_li.get(model_name, {})
        lf = ablation_lag_free.get(model_name, {})
        if li and lf:
            batteries_list = [b for b in batteries if b in li and b in lf]
            li_vals = [li[b]['standard_RMSE'] for b in batteries_list]
            lf_vals = [lf[b]['standard_RMSE'] for b in batteries_list]

            stat_test = statistical_test_lag_li_vs_lag_free(
                li_vals, lf_vals, metric_name=f'{model_name}_RMSE')
            ablation_stat_tests[model_name] = stat_test

            ablation_rows.append({
                'Model': model_name,
                'Lag-li Std RMSE': np.mean(li_vals),
                'Lag-siz Std RMSE': np.mean(lf_vals),
                'DeltaRMSE': np.mean(li_vals) - np.mean(lf_vals),
                'Wilcoxon p': stat_test.get('p_wilcoxon', np.nan),
                "Cohen's dz": stat_test.get('cohen_d_z', np.nan)})

    ablation_df = pd.DataFrame(ablation_rows)
    if not ablation_df.empty:
        print(ablation_df.to_string(index=False))
        ablation_df.to_csv(os.path.join(output_dir, 'ablation_v5.csv'), index=False)

    model_names = ['XGBoost', 'LSTM', 'GRU'] if TF_AVAILABLE else ['XGBoost']
    stat_report = comprehensive_statistical_report_multi(
        results_df, all_predictions, model_names)
    stat_report['ablation_lag_free'] = {
        'results': ablation_stat_tests,
        'summary_table': ablation_df.to_dict('records') if not ablation_df.empty else []}

    with open(os.path.join(output_dir, 'stat_report_v5.json'),
              'w', encoding='utf-8') as f:
        json.dump(stat_report, f, indent=2, default=str, ensure_ascii=False)

    print("\nAnalysis complete!")
    return results_df, all_predictions, stat_report


# ############################################################################
# PART 2 - REVISION ADDITIONS
# ############################################################################

# -*- coding: utf-8 -*-


import os
import sys
import json
import time
import argparse
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = sys.modules[__name__]  # the original code above, unchanged

from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon

# ============================================================
# 0. CONFIGURATION
# ============================================================

CONFIG = {
    # folder that holds B0005 ... B0036 *_discharge_soh_standardized.csv
    'NASA_DIR': r"C:\Users\LENOVO\Desktop\Transfer Learning Project\Veriler\cleaned_dataset\organized_dataset\25 degree",
    # folder that holds CS2_35 ... CS2_38 *_discharge_soh_standardized.csv
    'CALCE_DIR': None,  # None -> same folder as NASA_DIR
    'OUT_DIR': None,  # None -> <NASA_DIR>/revision_liion_results

    'DATASETS': {
        'NASA': ['B0005', 'B0006', 'B0007', 'B0018', 'B0034', 'B0036'],
        'CALCE': ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38'],
    },
    'NASA_ORIGINAL': ['B0005', 'B0006', 'B0007', 'B0018'],  # cells of the submitted paper
    'NEW_CELLS': ['B0034', 'B0036', 'CS2_35', 'CS2_36', 'CS2_37', 'CS2_38'],

    'TUNE_XGB': True,              # same GroupKFold grid search as the paper
    'SEEDS': [42, 0, 1, 2, 3],     # 42 = seed of the submitted paper
    'RUN_DL': True,
    'DL_EPOCHS': base.DL_EPOCHS,
    'LOOKBACK': base.DL_LOOKBACK,

    'Y0_GRID': [1.0, 0.98, 0.95, 0.90, 'true', 'lagfree'],
    'Y0_GRID_DL': [1.0, 'true'],

    # Frozen hybrid (one definition for every dataset; fixed before the new cells are used)
    'HYB_W_RIDGE': 0.5,            # same blend weight as the paper
    'HYB_RIDGE_ALPHA': 10.0,       # same as the paper
    'HYB_SCREEN_THR': 0.5,         # |corr(feature, SOH)| >= 0.5 on TRAINING data (as CH17 in the paper)
    'HYB_N_COPIES': 2,             # noisy-lag copies (as the paper)
    'HYB_NOISE_GRID': [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10],  # chosen by inner LOBO on training cells only
    'HYB_CLIP': (0.5, 1.05),       # 1.05 = plausibility bound used in data cleaning

    'STEP_CURVE_MAX': 400,         # error-vs-step curves are stored up to this step
}

TF_OK = base.TF_AVAILABLE
if TF_OK:
    import tensorflow as tf
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# ============================================================
# 1. DATA (identical preprocessing to main_pipeline_multi)
# ============================================================

def build_dataset(cells, data_dir):
    parts = []
    for name in cells:
        path = os.path.join(data_dir, f"{name}_discharge_soh_standardized.csv")
        df = pd.read_csv(path)
        f = base.extract_cycle_features_no_leakage_multi(df)
        f['battery_id'] = name
        parts.append(f)
    final_df = pd.concat(parts, ignore_index=True)
    final_df = final_df.sort_values(['battery_id', 'cycle_id'])
    final_df = base.create_rolling_features_no_leakage_multi(final_df, window=3)
    # same as groupby('battery_id').apply(...) in the paper, written as a loop so that
    # newer pandas versions do not drop the grouping column
    final_df = pd.concat(
        [base.add_degradation_features_adaptive_multi(g)
         for _, g in final_df.groupby('battery_id', sort=True)]).reset_index(drop=True)

    feature_cols = [c for c in final_df.columns if c not in ['SOH', 'battery_id', 'cycle_id']]
    # A measurement that the dataset does not have (CALCE CS2 has no temperature) gives
    # all-NaN features; they are removed (otherwise dropna() would remove every row).
    dropped = [c for c in feature_cols if final_df[c].isna().all()]
    final_df = final_df.drop(columns=dropped)
    feature_cols = [c for c in feature_cols if c not in dropped]
    return final_df, feature_cols, dropped


def split_fold(final_df, test_battery):
    """Exactly as main_pipeline_multi."""
    train_df = final_df[final_df['battery_id'] != test_battery].copy()
    test_df = final_df[final_df['battery_id'] == test_battery].copy()
    train_df = base.add_lag_features_no_initial_gt_multi(train_df).dropna()
    test_full = base.add_lag_features_no_initial_gt_multi(test_df)
    mask = test_full[['SOH_lag1', 'SOH_lag2']].notna().all(axis=1)
    return train_df, test_full, mask


# ============================================================
# 2. XGBOOST HELPERS
# ============================================================

DEFAULT_XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8,
                   colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                   min_child_weight=3, random_state=42, n_jobs=-1)


def tuned_params(X, y, groups, tune):
    if tune:
        m = base.tune_xgboost_battery_aware(X, y, groups)  # paper's grid search
        return m.get_params()
    return XGBRegressor(**DEFAULT_XGB).get_params()


def make_xgb(params, seed, **extra):
    p = dict(params)
    p['random_state'] = seed
    p.update(extra)
    return XGBRegressor(**p)


def fast_recursive(model, test_c, features, y0):

    X = test_c[features].to_numpy(dtype=float).copy()
    j1, j2 = features.index('SOH_lag1'), features.index('SOH_lag2')
    p = np.empty(len(X))
    p[0] = y0
    for i in range(1, len(X)):
        X[i, j1] = p[i - 1]
        X[i, j2] = p[i - 2] if i >= 2 else y0
        p[i] = model.predict(X[i:i + 1])[0]
    return p


# ============================================================
# 3. FROZEN HYBRID
# ============================================================

def screen_features_frozen(train_df, features, thr):
    cand = [c for c in features if 'lag' not in c.lower()]
    corr = {}
    for c in cand:
        x = train_df[c].fillna(train_df[c].median())
        if x.std() > 0:
            corr[c] = abs(np.corrcoef(x, train_df['SOH'])[0, 1])
    keep = [c for c, r in corr.items() if r >= thr]
    if not keep:  # fall back to the 4 most correlated features
        keep = [c for c, _ in sorted(corr.items(), key=lambda kv: -kv[1])[:4]]
    return keep


class FrozenHybrid:
    def __init__(self, features, xgb_params, noise_sd, seed, cfg):
        self.f = list(features)
        self.xgb_params = xgb_params
        self.sd = noise_sd
        self.seed = seed
        self.cfg = cfg
        self.j1, self.j2 = self.f.index('SOH_lag1'), self.f.index('SOH_lag2')

    def fit(self, train_df):
        cfg = self.cfg
        X = train_df[self.f].to_numpy(dtype=float)
        y = train_df['SOH'].to_numpy(dtype=float)
        Xa, ya = [X], [y]
        if self.sd > 0:
            rng = np.random.default_rng(self.seed)
            for _ in range(cfg['HYB_N_COPIES']):
                Xn = X.copy()
                common = rng.normal(0, self.sd, len(Xn))
                Xn[:, self.j1] += common + rng.normal(0, self.sd / 6, len(Xn))
                Xn[:, self.j2] += common + rng.normal(0, self.sd / 6, len(Xn))
                Xa.append(Xn)
                ya.append(y)
        Xa, ya = np.vstack(Xa), np.concatenate(ya)
        mono = tuple(1 if c in ('SOH_lag1', 'SOH_lag2') else 0 for c in self.f)
        self.xgb = make_xgb(self.xgb_params, self.seed, monotone_constraints=mono).fit(Xa, ya)

        self.rf = screen_features_frozen(train_df, self.f, cfg['HYB_SCREEN_THR'])
        Xr = train_df[self.rf].to_numpy(dtype=float)
        self.med = np.nanmedian(Xr, axis=0)
        Xr = np.where(np.isnan(Xr), self.med, Xr)
        self.sc = StandardScaler().fit(Xr)
        self.ridge = Ridge(alpha=cfg['HYB_RIDGE_ALPHA']).fit(self.sc.transform(Xr), y)
        return self

    def rollout(self, test_c, y0):
        w = self.cfg['HYB_W_RIDGE']
        lo, hi = self.cfg['HYB_CLIP']
        X = test_c[self.f].to_numpy(dtype=float).copy()
        Xr = test_c[self.rf].to_numpy(dtype=float)
        Xr = np.where(np.isnan(Xr), self.med, Xr)
        r = self.ridge.predict(self.sc.transform(Xr))  # lag-free, does not depend on feedback
        p = np.empty(len(X))
        p[0] = y0
        for i in range(1, len(X)):
            X[i, self.j1] = p[i - 1]
            X[i, self.j2] = p[i - 2] if i >= 2 else y0
            v = (1 - w) * float(self.xgb.predict(X[i:i + 1])[0]) + w * float(r[i])
            p[i] = np.clip(v, lo, hi)
        return p


def select_noise_inner_lobo(train_df, features, xgb_params, cfg, seed):

    cells = list(train_df['battery_id'].unique())
    rows = []
    for sd in cfg['HYB_NOISE_GRID']:
        errs = []
        for c in cells:
            tr = train_df[train_df['battery_id'] != c]
            va = train_df[train_df['battery_id'] == c]
            if len(va) < 5 or tr['battery_id'].nunique() < 1:
                continue
            h = FrozenHybrid(features, xgb_params, sd, seed, cfg).fit(tr)
            p = h.rollout(va, 1.0)
            errs.append(base.evaluate_metrics_only(va['SOH'].values, p)['RMSE'])
        rows.append({'noise_sd': sd, 'inner_RMSE': float(np.mean(errs)), 'n_inner': len(errs)})
    tab = pd.DataFrame(rows)
    best = float(tab.loc[tab['inner_RMSE'].idxmin(), 'noise_sd'])
    return best, tab


# ============================================================
# 4. DEEP LEARNING HELPERS
# ============================================================

def dl_train(train_df, feature_cols, model_name, lookback):
    train_valid = train_df.dropna(subset=feature_cols + ['SOH']).copy()
    xs = StandardScaler().fit(train_valid[feature_cols].values)
    ys = StandardScaler().fit(train_valid[['SOH']].values)
    tr = train_df.copy()
    tr[feature_cols] = xs.transform(tr[feature_cols].values)
    tr['SOH'] = ys.transform(tr[['SOH']].values).ravel()
    Xs, yq = base.create_sequence_data(tr, feature_cols, target_col='SOH', lookback=lookback)
    if len(Xs) == 0:
        return None, None, None
    model = base.train_deep_model(model_name, Xs, yq)
    return model, xs, ys


def dl_recursive_fast(model, test_df, cols, xs, ys, lookback, y0, skip):

    df = test_df.sort_values('cycle_id').reset_index(drop=True)
    F = df[cols].to_numpy(dtype=float).copy()
    i1, i2 = cols.index('SOH_lag1'), cols.index('SOH_lag2')
    F[:, i1] = y0
    F[:, i2] = y0
    preds = []
    for i in range(len(df)):
        if i == 0:
            preds.append(y0)
            continue
        start = max(0, i - lookback + 1)
        for j in range(start, i + 1):
            F[j, i1] = preds[j - 1] if j >= 1 else y0
            F[j, i2] = preds[j - 2] if j >= 2 else y0
        seq = F[start:i + 1].astype(np.float32)
        if len(seq) < lookback:
            seq = np.vstack([np.repeat(seq[[0]], lookback - len(seq), axis=0), seq])
        s = xs.transform(seq).astype(np.float32)
        out = model(s[np.newaxis], training=False).numpy().reshape(-1, 1)
        preds.append(float(ys.inverse_transform(out)[0, 0]))
    preds = np.asarray(preds)
    y = df['SOH'].values.astype(float)
    if skip > 0 and len(preds) > skip:
        preds, y = preds[skip:], y[skip:]
    return preds, y


# ============================================================
# 5. ONE FOLD
# ============================================================

def xgb_block(dataset, cell, seed, train_df, test_full, mask, feature_cols,
              params, params_lf, noise_sd, cfg, rows, steps, check):
    lag_f = feature_cols + ['SOH_lag1', 'SOH_lag2']
    lf_f = base.identify_lag_free_features(feature_cols)
    test_c = test_full[mask].copy()
    y = test_c['SOH'].values
    M = base.evaluate_metrics_only

    def add(model, cond, pred, y_true=y, **kw):
        m = M(y_true, pred)
        rows.append({'dataset': dataset, 'cell': cell, 'seed': seed, 'model': model,
                     'condition': cond, **m, **kw})

    m = make_xgb(params, seed).fit(train_df[lag_f], train_df['SOH'])
    p_std = m.predict(test_c[lag_f])
    add('XGBoost', 'A_standard', p_std)

    train_lf = train_df.dropna(subset=lf_f + ['SOH'])
    mlf = make_xgb(params_lf, seed).fit(train_lf[lf_f], train_lf['SOH'])
    p_lf_all = mlf.predict(test_full[lf_f])
    p_lf = p_lf_all[mask.values]
    add('XGBoost', 'D_lagfree', p_lf)

    est = pd.Series(p_lf_all, index=test_full.index)
    tb = test_c.copy()
    tb['SOH_lag1'] = est.shift(1)[mask].values
    tb['SOH_lag2'] = est.shift(2)[mask].values
    add('XGBoost', 'B_estimated_lags', m.predict(tb[lag_f]))

    y0_map = {}
    for v in cfg['Y0_GRID']:
        if v == 'true':
            y0_map['true'] = float(y[0])
        elif v == 'lagfree':
            y0_map['lagfree'] = float(p_lf[0])
        else:
            y0_map[str(float(v))] = float(v)
    rec = {}
    for k, v in y0_map.items():
        rec[k] = fast_recursive(m, test_c, lag_f, v)
        cond = 'C_recursive' if k == '1.0' else ('Cstar_recursive_true_y0' if k == 'true' else f'recursive_y0_{k}')
        add('XGBoost', cond, rec[k], y0=v)

    if check:  # the fast rollout must equal the paper's function
        ref = base.recursive_forecast_deployment_realistic_multi(
            m, test_c, lag_f, scaler=None, initial_soh_known=False)
        if not np.allclose(ref, rec['1.0'], atol=1e-6):
            raise RuntimeError("fast_recursive differs from the original recursive function")

    # references (R1-5): Persistence = standard only; naive recursive = constant y0
    add('Persistence', 'A_standard', y[:-1], y_true=y[1:])
    add('NaiveConstant', 'C_recursive', np.full_like(y, 1.0))

    # frozen hybrid (R1-3, R1-4)
    hyb = FrozenHybrid(lag_f, params, noise_sd, seed, cfg).fit(train_df)
    ph = hyb.rollout(test_c, 1.0)
    add('Hybrid', 'C_recursive', ph, noise_sd=noise_sd)
    ph_true = hyb.rollout(test_c, float(y[0]))
    add('Hybrid', 'Cstar_recursive_true_y0', ph_true, noise_sd=noise_sd)

    K = min(len(y), cfg['STEP_CURVE_MAX'])
    for name, p in [('XGBoost_y0=1.0', rec['1.0']), ('XGBoost_y0=true', rec['true']),
                    ('XGBoost_estimated_lags', None), ('Hybrid_y0=1.0', ph)]:
        if p is None:
            continue
        e = np.abs(y - p)[:K]
        for k in range(K):
            steps.append({'dataset': dataset, 'cell': cell, 'seed': seed, 'series': name,
                          'k': k, 'abs_err': float(e[k]), 'soh_true': float(y[k])})
    return {'y': y, 'std': p_std, 'rec': rec['1.0'], 'hyb': ph}


def dl_block(dataset, cell, seed, model_name, train_df, test_full, mask, feature_cols,
             cfg, rows, check):
    base.DL_SEED = seed  # the original train_deep_model reads this global
    base.DL_EPOCHS = cfg['DL_EPOCHS']
    lb = cfg['LOOKBACK']
    lag_f = feature_cols + ['SOH_lag1', 'SOH_lag2']
    M = base.evaluate_metrics_only

    def add(cond, m, **kw):
        rows.append({'dataset': dataset, 'cell': cell, 'seed': seed, 'model': model_name,
                     'condition': cond, **m, **kw})

    model, xs, ys = dl_train(train_df, lag_f, model_name, lb)
    if model is None:
        return
    y_std, p_std = base.deep_learning_standard_prediction(model, test_full, lag_f, xs, ys, lb)
    add('A_standard', M(y_std, p_std))
    first_soh = float(test_full.sort_values('cycle_id')['SOH'].iloc[0])


    nonlag = [c for c in lag_f if 'lag' not in c]
    test_fix = test_full.copy()
    test_fix[nonlag] = test_fix[nonlag].fillna(train_df[nonlag].median())
    for v in cfg['Y0_GRID_DL']:
        y0 = first_soh if v == 'true' else float(v)
        tag = 'C_recursive' if v == 1.0 else ('Cstar_recursive_true_y0' if v == 'true' else f'recursive_y0_{v}')
        p_ref, y_ref = base.deep_learning_recursive_prediction(
            model, test_full, lag_f, xs, ys, lookback=lb, initial_soh=y0, skip_first_n=lb - 1)
        add(tag, M(y_ref, p_ref), y0=y0)
        p, yt = dl_recursive_fast(model, test_fix, lag_f, xs, ys, lb, y0, lb - 1)
        add(tag + '_nanfix', M(yt, p), y0=y0)
        if check and v == 1.0:  # on NaN-free input the fast version must equal the original
            p_chk, _ = base.deep_learning_recursive_prediction(
                model, test_fix, lag_f, xs, ys, lookback=lb, initial_soh=1.0, skip_first_n=lb - 1)
            if not np.allclose(p_chk, p, atol=1e-4):
                raise RuntimeError("dl_recursive_fast differs from the original DL recursive function")

    lf = base.run_lag_free_ablation_deep(train_df, test_full, feature_cols, model_name,
                                         common_test_mask=mask, lookback=lb)
    if lf:
        add('D_lagfree', lf['metrics'])


# ============================================================
# 6. STATISTICS
# ============================================================

def wilcoxon_safe(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b) | np.isinf(a) | np.isinf(b))
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return {'n': int(len(a)), 'p': np.nan}
    try:
        w, p = wilcoxon(a, b)
    except Exception:
        w, p = np.nan, np.nan
    d = a - b
    sd = np.std(d, ddof=1)
    return {'n': int(len(a)), 'W': float(w), 'p': float(p),
            'n_b_greater': int((b > a).sum()), 'mean_a': float(a.mean()), 'mean_b': float(b.mean()),
            'cohen_dz': float(d.mean() / sd) if sd > 0 else 0.0,
            'min_attainable_p': float(2 * 0.5 ** len(a))}


def battery_table(res, metric='RMSE'):
    """Seed-mean value per dataset x cell x model x condition."""
    g = res.groupby(['dataset', 'cell', 'model', 'condition'])[metric]
    return g.mean().unstack(['model', 'condition'])


def statistics(res, out_dir, cfg):
    report = {}
    bt = battery_table(res, 'RMSE')
    scopes = {}
    for d in bt.index.get_level_values(0).unique():
        scopes[f'{d} (n={len(bt.loc[d])})'] = bt.loc[d]
    scopes[f'POOLED (n={len(bt)})'] = bt.droplevel(0)
    for scope, t in scopes.items():
        if t is None or len(t) == 0:
            continue
        r = {}
        for model in ['XGBoost', 'LSTM', 'GRU']:
            if (model, 'A_standard') in t.columns and (model, 'C_recursive') in t.columns:
                # same test as the paper (std vs rec, battery level)
                r[f'{model}_std_vs_rec'] = base.statistical_tests_standard_vs_recursive(
                    t[(model, 'A_standard')].values, t[(model, 'C_recursive')].values, 'RMSE')
        x = 'XGBoost'
        pairs = [('A_standard', 'B_estimated_lags', 'loss of true history (A vs B)'),
                 ('B_estimated_lags', 'Cstar_recursive_true_y0', 'error feedback (B vs C*)'),
                 ('Cstar_recursive_true_y0', 'C_recursive', 'initial condition (C* vs C)'),
                 ('D_lagfree', 'C_recursive', 'lag-free vs recursive (D vs C)')]
        for a, b, lab in pairs:
            if (x, a) in t.columns and (x, b) in t.columns:
                r[f'XGB_{lab}'] = wilcoxon_safe(t[(x, a)], t[(x, b)])
        if ('Hybrid', 'C_recursive') in t.columns:
            r['Hybrid_vs_XGB_recursive'] = wilcoxon_safe(t[('XGBoost', 'C_recursive')], t[('Hybrid', 'C_recursive')])
        rec_cols = [(m, 'C_recursive') for m in ['XGBoost', 'LSTM', 'GRU'] if (m, 'C_recursive') in t.columns]
        if len(rec_cols) >= 3 and len(t) >= 3:
            r['friedman_recursive_RMSE'] = base.friedman_test_with_posthoc(
                {m: t[(m, c)].values for m, c in rec_cols}, metric='RMSE', unit='battery')
        report[scope] = r
    with open(os.path.join(out_dir, 'stat_report_revision.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=str, ensure_ascii=False)
    return report


def summaries(res, steps, out_dir):
    # per cell, mean and SD over seeds (R1-4)
    agg = (res.groupby(['dataset', 'cell', 'model', 'condition'])
              .agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'),
                   MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'),
                   MAPE_mean=('MAPE', 'mean'), n_seeds=('seed', 'nunique'), n=('n', 'first'))
              .reset_index())
    agg.to_csv(os.path.join(out_dir, 'per_cell_mean_sd_over_seeds.csv'), index=False)

    # dataset-level means (Table 1/2 style)
    cell_mean = res.groupby(['dataset', 'cell', 'model', 'condition'])[['RMSE', 'MAE', 'MAPE']].mean().reset_index()
    ds = cell_mean.groupby(['dataset', 'model', 'condition'])[['RMSE', 'MAE', 'MAPE']].agg(['mean', 'std']).reset_index()
    ds.columns = ['_'.join(c).strip('_') for c in ds.columns]
    ds.to_csv(os.path.join(out_dir, 'dataset_level_summary.csv'), index=False)

    # decomposition table (R1-2) and y0 table (R1-1)
    x = cell_mean[cell_mean['model'] == 'XGBoost'].pivot_table(
        index=['dataset', 'cell'], columns='condition', values='RMSE')
    x.to_csv(os.path.join(out_dir, 'xgb_decomposition_and_y0_RMSE.csv'))

    # step curves (R1-1)
    st = pd.DataFrame(steps)
    if len(st):
        st.to_csv(os.path.join(out_dir, 'error_vs_step_long.csv'), index=False)
        cur = st.groupby(['dataset', 'series', 'k'])['abs_err'].mean().reset_index()
        cur.to_csv(os.path.join(out_dir, 'error_vs_step_mean.csv'), index=False)
        dsets = list(cur['dataset'].unique())
        fig, axes = plt.subplots(1, len(dsets), figsize=(4.2 * len(dsets), 3.2), squeeze=False)
        for ax, d in zip(axes[0], dsets):
            for s, g in cur[cur['dataset'] == d].groupby('series'):
                ax.plot(g['k'], g['abs_err'], lw=1.2, label=s)
            ax.set_title(f'{d}: mean |error| vs recursive step')
            ax.set_xlabel('Recursive step k (cycles)')
            ax.set_ylabel('Mean absolute error (SOH)')
            ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'fig_error_vs_step.png'), dpi=300)
        plt.close(fig)
    return agg, ds


# ============================================================
# 7. MAIN
# ============================================================

def save_log(df, path):
    """Append rows to a CSV log (header written once)."""
    df.to_csv(path, mode='a', index=False, header=not os.path.exists(path))


def main(cfg, resume=False, reproduce_original=False, quick_cells=None):
    out_dir = cfg['OUT_DIR'] or os.path.join(cfg['NASA_DIR'], 'revision_liion_results')
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, 'raw_results_all_runs.csv')
    step_path = os.path.join(out_dir, 'raw_error_vs_step.csv')
    done = set()
    rows, steps = [], []
    if resume and os.path.exists(raw_path):
        prev = pd.read_csv(raw_path)
        rows = prev.to_dict('records')
        done = set(zip(prev['dataset'], prev['cell'], prev['seed'], prev['model']))
        if os.path.exists(step_path):
            steps = pd.read_csv(step_path).to_dict('records')
        print(f"Resuming: {len(done)} (dataset, cell, seed, model) blocks already done")

    noise_path = os.path.join(out_dir, 'hybrid_noise_selection.csv')
    params_path = os.path.join(out_dir, 'xgb_tuned_params_per_fold.csv')

    def save_progress():

        pd.DataFrame(rows).to_csv(raw_path + '.tmp', index=False)
        os.replace(raw_path + '.tmp', raw_path)
        pd.DataFrame(steps).to_csv(step_path + '.tmp', index=False)
        os.replace(step_path + '.tmp', step_path)

    meta = {'config': {k: (v if not isinstance(v, tuple) else list(v)) for k, v in cfg.items()},
            'tf_available': TF_OK, 'datasets': {}, 'hybrid_noise_selection': []}
    t0 = time.time()
    checked = {'xgb': False, 'dl': False}

    for dataset, cells in cfg['DATASETS'].items():
        data_dir = cfg['NASA_DIR'] if dataset == 'NASA' else (cfg['CALCE_DIR'] or cfg['NASA_DIR'])
        if quick_cells:
            cells = cells[:quick_cells]
        final_df, feature_cols, dropped = build_dataset(cells, data_dir)
        meta['datasets'][dataset] = {'cells': cells, 'n_features': len(feature_cols),
                                     'features': feature_cols, 'dropped_no_measurement': dropped,
                                     'cycles_per_cell': final_df.groupby('battery_id').size().to_dict()}
        print(f"\n=== {dataset}: {cells}; {len(feature_cols)} features; dropped (no measurement): {dropped}")

        for cell in cells:
            train_df, test_full, mask = split_fold(final_df, cell)
            lag_f = feature_cols + ['SOH_lag1', 'SOH_lag2']
            lf_f = base.identify_lag_free_features(feature_cols)
            need_xgb = any((dataset, cell, s, 'XGBoost') not in done for s in cfg['SEEDS'])
            if need_xgb:
                print(f"  [{dataset}/{cell}] tuning XGBoost (lag) ...")
                params = tuned_params(train_df[lag_f], train_df['SOH'], train_df['battery_id'], cfg['TUNE_XGB'])
                tr_lf = train_df.dropna(subset=lf_f + ['SOH'])
                print(f"  [{dataset}/{cell}] tuning XGBoost (lag-free) ...")
                params_lf = tuned_params(tr_lf[lf_f], tr_lf['SOH'], tr_lf['battery_id'], cfg['TUNE_XGB'])
                sd, tab = select_noise_inner_lobo(train_df, lag_f, params, cfg, seed=cfg['SEEDS'][0])
                tab['dataset'], tab['test_cell'], tab['chosen'] = dataset, cell, tab['noise_sd'] == sd
                meta['hybrid_noise_selection'].append(tab.to_dict('records'))
                save_log(tab, noise_path)
                save_log(pd.DataFrame([{'dataset': dataset, 'test_cell': cell, 'which': 'lag', **params},
                                       {'dataset': dataset, 'test_cell': cell, 'which': 'lag_free', **params_lf}]),
                         params_path)
                print(f"  [{dataset}/{cell}] hybrid lag-noise chosen on training cells: sd = {sd}")
                for seed in cfg['SEEDS']:
                    if (dataset, cell, seed, 'XGBoost') in done:
                        continue
                    xgb_block(dataset, cell, seed, train_df, test_full, mask, feature_cols,
                              params, params_lf, sd, cfg, rows, steps, check=not checked['xgb'])
                    checked['xgb'] = True
                    save_progress()
            if cfg['RUN_DL'] and TF_OK:
                for model_name in ['LSTM', 'GRU']:
                    for seed in cfg['SEEDS']:
                        if (dataset, cell, seed, model_name) in done:
                            continue
                        print(f"  [{dataset}/{cell}] {model_name} seed {seed} ...")
                        dl_block(dataset, cell, seed, model_name, train_df, test_full, mask,
                                 feature_cols, cfg, rows, check=not checked['dl'])
                        checked['dl'] = True
                        save_progress()
            save_progress()
            print(f"  [{dataset}/{cell}] saved; elapsed {(time.time() - t0) / 60:.1f} min")

    res = pd.DataFrame(rows)
    res['is_new_cell'] = res['cell'].isin(cfg['NEW_CELLS'])
    res.to_csv(raw_path, index=False)
    summaries(res, steps, out_dir)
    rep = statistics(res, out_dir, cfg)
    with open(os.path.join(out_dir, 'run_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, default=str, ensure_ascii=False)

    # short console summary
    cm = res.groupby(['dataset', 'cell', 'model', 'condition'])['RMSE'].mean().reset_index()
    show = cm[cm['condition'].isin(['A_standard', 'B_estimated_lags', 'Cstar_recursive_true_y0',
                                    'C_recursive', 'D_lagfree'])]
    print("\nMean RMSE over cells (seed-mean per cell):")
    print(show.groupby(['dataset', 'model', 'condition'])['RMSE'].mean().unstack('condition').round(4).to_string())
    for scope, r in rep.items():
        for k in [k for k in r if k.endswith('std_vs_rec')]:
            print(f"  {scope} {k}: p = {r[k].get('p_wilcoxon')}, d_z = {r[k].get('cohen_d_z')}")

    if reproduce_original:
        print("\nRe-running the ORIGINAL 4-cell NASA pipeline (unchanged) ...")
        files = {b: os.path.join(cfg['NASA_DIR'], f"{b}_discharge_soh_standardized.csv")
                 for b in cfg['NASA_ORIGINAL']}
        base.main_pipeline_multi(files)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {out_dir}")
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nasa-dir')
    ap.add_argument('--calce-dir')
    ap.add_argument('--out-dir')
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--skip-dl', action='store_true')
    ap.add_argument('--no-tune', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--reproduce-original', action='store_true')
    ap.add_argument('--quick', action='store_true', help='smoke test: 1 seed, no tuning, 2 epochs, 2 cells per dataset')
    a = ap.parse_args()
    cfg = dict(CONFIG)
    if a.nasa_dir: cfg['NASA_DIR'] = a.nasa_dir
    if a.calce_dir: cfg['CALCE_DIR'] = a.calce_dir
    if a.out_dir: cfg['OUT_DIR'] = a.out_dir
    if a.seeds: cfg['SEEDS'] = a.seeds
    if a.skip_dl: cfg['RUN_DL'] = False
    if a.no_tune: cfg['TUNE_XGB'] = False
    quick_cells = None
    if a.quick:
        cfg.update(TUNE_XGB=False, SEEDS=[42], DL_EPOCHS=2, HYB_NOISE_GRID=[0.0, 0.03],
                   Y0_GRID=[1.0, 0.95, 'true', 'lagfree'], STEP_CURVE_MAX=50)
        quick_cells = 3
    main(cfg, resume=a.resume, reproduce_original=a.reproduce_original, quick_cells=quick_cells)