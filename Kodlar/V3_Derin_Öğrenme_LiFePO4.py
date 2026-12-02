import os as _os
_os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')  # silence TensorFlow C++ log lines

# ############################################################################
# PART 1 - ORIGINAL CODE OF THE SUBMITTED PAPER
# ############################################################################
# ============================================================
# LiFePO4 Dataset
# CH17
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
from scipy.stats import wilcoxon
import statsmodels.api as sm
import statsmodels.formula.api as smf
import shap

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

XGB_PARAMS = {
    'n_estimators': 300, 'max_depth': 4, 'learning_rate': 0.03,
    'subsample': 0.8, 'colsample_bytree': 0.8,
    'reg_alpha': 0.1, 'reg_lambda': 1.0, 'min_child_weight': 3,
    'random_state': 42}

EPSILON = 1e-8
BLOCK_SIZE_DEFAULT = 10
N_BOOTSTRAP_DEFAULT = 10000

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. FEATURE EXTRACTION
# ============================================================

def extract_cycle_features_no_leakage_single(df):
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
        'voltage_range': 'first', 'current_range': 'first',
        'temp_range': 'first', 'SOH': 'first'})
    grouped.columns = ['_'.join(col).rstrip('_') for col in grouped.columns]
    grouped = grouped.reset_index(drop=True)
    grouped['cycle_id'] = grouped.index
    if 'SOH_first' in grouped.columns:
        grouped.rename(columns={'SOH_first': 'SOH'}, inplace=True)
    return grouped


def create_rolling_features_no_leakage_single(df, window=3):
    df = df.copy()
    for col in ['terminal_voltage_mean', 'terminal_current_mean', 'temperature_mean']:
        if col in df.columns:
            shifted = df[col].shift(1)
            df[f'{col}_rolling_{window}'] = shifted.rolling(window, min_periods=1).mean()
            df[f'{col}_rolling_std_{window}'] = shifted.rolling(window, min_periods=1).std()
    return df


def add_degradation_features_adaptive_single(group_df):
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


def add_lag_features_no_initial_gt_single(df):
    df = df.copy()
    df["SOH_lag1"] = df["SOH"].shift(1)
    df["SOH_lag2"] = df["SOH"].shift(2)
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
    importance = {}
    for cat, feat_list in feature_categories.items():
        if feat_list:
            idxs = [i for i, f in enumerate(features) if f in feat_list]
            if idxs:
                importance[cat] = float(np.mean(np.abs(shap_values[:, idxs])))
    return importance


# ============================================================
# 3. RECURSIVE FORECAST
# ============================================================

def recursive_forecast_deployment_realistic_single(
        model, test_df, features, scaler,
        initial_soh_known=False, initial_soh_estimate=None):
    df = test_df.copy().reset_index(drop=True)
    preds = []
    if initial_soh_known:
        current_soh = df['SOH'].iloc[0]
    else:
        current_soh = (initial_soh_estimate if initial_soh_estimate is not None else 1.0)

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
    ytc = y_true[mask]
    ypc = y_pred[mask]
    if len(ytc) == 0:
        return {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf, 'n': 0}
    rmse = np.sqrt(mean_squared_error(ytc, ypc))
    mae = mean_absolute_error(ytc, ypc)
    mape = np.mean(np.abs((ytc - ypc) / (ytc + EPSILON))) * 100
    return {'RMSE': float(rmse), 'MAE': float(mae),
            'MAPE': float(mape), 'n': int(len(ytc))}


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
                    np.abs((y_true_h - y_pred_h) / (y_true_h + EPSILON))) * 100)

    errors = np.abs(y_true - y_pred)
    if len(errors) > 1:
        horizon_results['absolute_error_temporal_slope_beta1'] = float(
            np.polyfit(range(len(errors)), errors, 1)[0])
    else:
        horizon_results['absolute_error_temporal_slope_beta1'] = 0.0
    return horizon_results


# ============================================================
# 5. LAG-FREE ABLATION
# ============================================================

def identify_lag_free_features(feature_cols):
    return [f for f in feature_cols if 'lag' not in f.lower()]


def train_xgboost_lag_free_single(X_train, y_train):
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train)
    return model


def run_lag_free_ablation_xgboost_single(train_df, test_df, feature_cols,
                                         common_test_mask=None):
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
    model_lf = train_xgboost_lag_free_single(X_train, y_train)

    X_test = test_lf[lag_free_features]
    y_test = test_lf['SOH']
    pred_lf = model_lf.predict(X_test)
    metrics_lf = evaluate_metrics_only(y_test, pred_lf)

    return {
        'model': model_lf, 'metrics': metrics_lf,
        'features': lag_free_features,
        'predictions': pred_lf, 'y_true': y_test.values}


def shap_lag_free_analysis(model, feature_cols, X_sample):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        lag_free_features = identify_lag_free_features(feature_cols)
        feature_categories = get_feature_categories(lag_free_features)
        importance = {}
        for cat, feat_list in feature_categories.items():
            if feat_list:
                idxs = [i for i, f in enumerate(lag_free_features) if f in feat_list]
                if idxs:
                    importance[cat] = float(np.mean(np.abs(shap_values[:, idxs])))
        return importance
    except Exception as e:
        print(f"   SHAP (lag-free) hatası: {e}")
        return {}


# ============================================================
# 6. DEEP LEARNING
# ============================================================

def _set_tf_seed(seed=42):
    if TF_AVAILABLE:
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(32, return_sequences=True, input_shape=input_shape),
        Dropout(0.10), LSTM(16), Dropout(0.10),
        Dense(16, activation='relu'), Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='mse')
    return model


def build_gru_model(input_shape):
    model = Sequential([
        GRU(32, return_sequences=True, input_shape=input_shape),
        Dropout(0.10), GRU(16), Dropout(0.10),
        Dense(16, activation='relu'), Dense(1)])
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
    _set_tf_seed(DL_SEED)
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    model = (build_lstm_model(input_shape) if model_name == 'LSTM'
             else build_gru_model(input_shape))
    callbacks = [EarlyStopping(monitor='val_loss', patience=DL_PATIENCE,
                               restore_best_weights=True, verbose=0)]
    model.fit(X_train_seq, y_train_seq, validation_split=0.10,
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
        lookback=lookback, initial_soh=1.0, skip_first_n=recursive_skip)
    metrics_rec = evaluate_metrics_only(y_rec, pred_rec)

    return {'standard': metrics_std, 'recursive': metrics_rec,
            'standard_true': y_std, 'standard_pred': pred_std,
            'recursive_true': y_rec, 'recursive_pred': pred_rec}


def run_lag_free_ablation_deep_single(train_df, test_df, feature_cols,
                                      model_name, common_test_mask=None):
    if not TF_AVAILABLE:
        return None
    lag_free_features = identify_lag_free_features(feature_cols)
    train_lf = train_df.dropna(subset=lag_free_features + ['SOH']).copy()

    if common_test_mask is not None:
        test_lf = test_df[common_test_mask].dropna(
            subset=lag_free_features + ['SOH']).copy()
    else:
        test_lf = test_df.dropna(subset=lag_free_features + ['SOH']).copy()

    if len(train_lf) < DL_LOOKBACK or len(test_lf) < DL_LOOKBACK:
        return None

    x_scaler = StandardScaler().fit(train_lf[lag_free_features].values)
    y_scaler = StandardScaler().fit(train_lf[['SOH']].values)
    train_scaled = train_lf.copy()
    train_scaled[lag_free_features] = x_scaler.transform(
        train_scaled[lag_free_features].values)
    train_scaled['SOH'] = y_scaler.transform(
        train_scaled[['SOH']].values).ravel()
    X_train_seq, y_train_seq = create_sequence_data(
        train_scaled, lag_free_features, target_col='SOH', lookback=DL_LOOKBACK)
    if len(X_train_seq) == 0:
        return None
    model = train_deep_model(model_name, X_train_seq, y_train_seq)
    y_true, pred = deep_learning_standard_prediction(
        model, test_lf, lag_free_features, x_scaler, y_scaler, DL_LOOKBACK)
    if len(y_true) == 0:
        return None
    metrics = evaluate_metrics_only(y_true, pred)
    return {'model': model, 'metrics': metrics,
            'features': lag_free_features,
            'predictions': pred, 'y_true': y_true}


# ============================================================
# 7. STATISCTIC
# ============================================================

def bootstrap_confidence_interval_block(data, n_bootstrap=N_BOOTSTRAP_DEFAULT,
                                        ci=95, block_size=BLOCK_SIZE_DEFAULT,
                                        seed=42):
    data = np.asarray(data).ravel()
    n = len(data)
    if n == 0:
        return {'ci_lower': np.nan, 'ci_upper': np.nan,
                'n_bootstrap': n_bootstrap, 'method': 'block',
                'block_size': block_size}

    rng = np.random.default_rng(seed)
    boot_means = []
    n_blocks = max(2, n // block_size)
    block_indices = np.array_split(np.arange(n), n_blocks)
    for _ in range(n_bootstrap):
        sampled = rng.choice(len(block_indices), size=len(block_indices), replace=True)
        idx = np.concatenate([block_indices[b] for b in sampled])
        boot_means.append(np.mean(data[idx]))
    boot_means = np.array(boot_means)
    lower = float(np.percentile(boot_means, (100 - ci) / 2))
    upper = float(np.percentile(boot_means, 100 - (100 - ci) / 2))
    return {'ci_lower': lower, 'ci_upper': upper,
            'n_bootstrap': n_bootstrap, 'method': 'block',
            'block_size': block_size,
            'boot_mean': float(np.mean(boot_means)),
            'boot_std': float(np.std(boot_means))}


def cycle_level_wilcoxon_lfp(y_true, std_pred, rec_pred,
                             block_size=BLOCK_SIZE_DEFAULT,
                             n_bootstrap=N_BOOTSTRAP_DEFAULT):
    print("\n" + "=" * 70)
    print("CYCLE-LEVEL WILCOXON (Standard vs Recursive)")
    print("=" * 70)

    n = min(len(y_true), len(std_pred), len(rec_pred))
    y_true = np.asarray(y_true[:n])
    std_pred = np.asarray(std_pred[:n])
    rec_pred = np.asarray(rec_pred[:n])

    std_errors = np.abs(y_true - std_pred)
    rec_errors = np.abs(y_true - rec_pred)
    diff = std_errors - rec_errors

    try:
        w_stat, p_raw = wilcoxon(std_errors, rec_errors)
        diff_std = np.std(diff, ddof=1)
        cohen_d = float(np.mean(diff) / diff_std) if diff_std > 0 else 0.0

        if n > 2:
            rho = float(np.corrcoef(diff[:-1], diff[1:])[0, 1])
            if np.isnan(rho):
                rho = 0.0
        else:
            rho = 0.0
        rho = max(min(rho, 0.99), -0.99)
        n_eff = n * (1 - rho) / (1 + rho)
        n_eff = min(n_eff, n)

        boot = bootstrap_confidence_interval_block(
            diff, n_bootstrap=n_bootstrap, ci=95, block_size=block_size)

        effect_size = (
            'Büyük' if abs(cohen_d) > 0.8 else
            'Orta' if abs(cohen_d) > 0.5 else
            'Küçük' if abs(cohen_d) > 0.2 else 'İhmal Edilebilir')

        print(f"  n_cycles: {n}, n_eff (AR(1)): {n_eff:.2f}")
        print(f"  rho (lag-1): {rho:.4f}")
        print(f"  Wilcoxon p (exploratory): {p_raw:.6e}")
        print(f"  Cohen's d_z: {cohen_d:.4f} ({effect_size})")
        print(f"  Block-bootstrap %95 GA: [{boot['ci_lower']:.6f}, {boot['ci_upper']:.6f}]")

        return {
            'metric_unit': 'cycle-level',
            'n_cycles': int(n),
            'n_effective_ar1': float(n_eff),
            'autocorr_lag1': float(rho),
            'p_wilcoxon_raw_exploratory': float(p_raw),
            'cohen_d_z': cohen_d,
            'effect_size': effect_size,
            'ci_95_lower': float(boot['ci_lower']),
            'ci_95_upper': float(boot['ci_upper']),
            'bootstrap_n': boot['n_bootstrap'],
            'bootstrap_method': boot['method'],
            'bootstrap_block_size': boot['block_size'],
            'mean_std_error': float(np.mean(std_errors)),
            'mean_rec_error': float(np.mean(rec_errors))}
    except Exception as e:
        print(f"  Wilcoxon hatası: {e}")
        return {'error': str(e)}


def ablation_cycle_level_wilcoxon_lfp(y_true_li, li_pred, lf_pred,
                                       block_size=BLOCK_SIZE_DEFAULT,
                                       n_bootstrap=N_BOOTSTRAP_DEFAULT):
    n = min(len(y_true_li), len(li_pred), len(lf_pred))
    y_true_li = np.asarray(y_true_li[:n])
    li_pred = np.asarray(li_pred[:n])
    lf_pred = np.asarray(lf_pred[:n])

    li_errors = np.abs(y_true_li - li_pred)
    lf_errors = np.abs(y_true_li - lf_pred)
    diff = li_errors - lf_errors

    try:
        w_stat, p_raw = wilcoxon(li_errors, lf_errors)
    except Exception:
        w_stat, p_raw = np.nan, np.nan

    diff_std = np.std(diff, ddof=1)
    cohen_d = float(np.mean(diff) / diff_std) if diff_std > 0 else 0.0

    effect_size = (
        'Büyük' if abs(cohen_d) > 0.8 else
        'Orta' if abs(cohen_d) > 0.5 else
        'Küçük' if abs(cohen_d) > 0.2 else 'İhmal Edilebilir')

    boot = bootstrap_confidence_interval_block(
        diff, n_bootstrap=n_bootstrap, ci=95, block_size=block_size)

    return {
        'n_cycles': int(n),
        'p_wilcoxon_exploratory': float(p_raw) if not np.isnan(p_raw) else np.nan,
        'cohen_d_z': cohen_d,
        'effect_size': effect_size,
        'ci_95_lower': float(boot['ci_lower']),
        'ci_95_upper': float(boot['ci_upper']),
        'mean_lag_li_error': float(np.mean(li_errors)),
        'mean_lag_free_error': float(np.mean(lf_errors)),
        'delta_error': float(np.mean(li_errors) - np.mean(lf_errors)),
        'note': 'n=1 batarya oldugu icin kesifsel (exploratory).'}


def linear_mixed_model_analysis_lfp(all_predictions,
                                    model_name='XGBoost',
                                    block_size=BLOCK_SIZE_DEFAULT):
    print("\n" + "=" * 70)
    print(f"LMM (blok rastgele etki) - {model_name}")
    print("=" * 70)

    pred_data = None
    for key in ['xgb', 'lstm', 'gru']:
        if key in all_predictions:
            pred_data = all_predictions[key]
            break
    if pred_data is None:
        return {'error': 'Yetersiz veri'}

    n = min(len(pred_data['true']), len(pred_data['standard']),
            len(pred_data['recursive']))
    y_true = np.asarray(pred_data['true'][:n])
    std_pred = np.asarray(pred_data['standard'][:n])
    rec_pred = np.asarray(pred_data['recursive'][:n])

    records = []
    for i in range(n):
        block_id = i // block_size
        records.append({'cycle': i, 'block': block_id,
                        'is_recursive': 0,
                        'abs_error': abs(y_true[i] - std_pred[i])})
        records.append({'cycle': i, 'block': block_id,
                        'is_recursive': 1,
                        'abs_error': abs(y_true[i] - rec_pred[i])})
    df_lmm = pd.DataFrame(records)

    try:
        md = smf.mixedlm("abs_error ~ is_recursive",
                         data=df_lmm, groups=df_lmm["block"],
                         re_formula="~1")
        mdf = md.fit(reml=True, method='lbfgs', maxiter=200)

        coef_key = [k for k in mdf.params.index if 'is_recursive' in k]
        if coef_key:
            coef = float(mdf.params[coef_key[0]])
            se = float(mdf.bse[coef_key[0]])
            pval = float(mdf.pvalues[coef_key[0]])
        else:
            coef, se, pval = np.nan, np.nan, np.nan

        print(f"  beta1: {coef:.8f} (SE: {se:.8f}), p={pval:.6f}")
        print(f"  Yakınsadı: {mdf.converged}")

        return {'coef_recursive': coef, 'se_recursive': se, 'p_value': pval,
                'converged': bool(mdf.converged),
                'n_cycles': int(n),
                'block_size': block_size,
                'significant': bool(pval < 0.05) if not np.isnan(pval) else False}
    except Exception as e:
        print(f"  LMM hatası: {e}")
        return {'error': str(e), 'converged': False}


def comprehensive_statistical_report_lfp(results_df, all_predictions,
                                         ablation_lag_li=None,
                                         ablation_lag_free=None,
                                         model_names=['XGBoost', 'LSTM', 'GRU']):
    report = {}
    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS: LFP (CH17)")
    print("=" * 70)

    model_map = {
        'XGBoost': ('xgb_standard_RMSE', 'xgb_recursive_RMSE',
                    'xgb_standard_MAE', 'xgb_recursive_MAE'),
        'LSTM': ('lstm_standard_RMSE', 'lstm_recursive_RMSE',
                 'lstm_standard_MAE', 'lstm_recursive_MAE'),
        'GRU': ('gru_standard_RMSE', 'gru_recursive_RMSE',
                'gru_standard_MAE', 'gru_recursive_MAE')}

    for model in model_names:
        if model in model_map:
            std_rmse, rec_rmse, std_mae, rec_mae = model_map[model]
            std_val = results_df[std_rmse].values[0]
            rec_val = results_df[rec_rmse].values[0]
            print(f"\n{model}: Std RMSE={std_val:.6f}, Rec RMSE={rec_val:.6f}, "
                  f"DeltaRMSE={rec_val - std_val:.6f}")
            report[f'{model}_RMSE_diff'] = {
                'std': float(std_val), 'rec': float(rec_val),
                'diff': float(rec_val - std_val)}

    print("\n" + "=" * 70)
    print("CYCLE-LEVEL WILCOXON")
    print("=" * 70)
    for model_key, model_name in [('xgb', 'XGBoost'), ('lstm', 'LSTM'), ('gru', 'GRU')]:
        if model_key in all_predictions:
            pred_data = all_predictions[model_key]
            if all(k in pred_data for k in ['true', 'standard', 'recursive']):
                print(f"\n{model_name}:")
                test_result = cycle_level_wilcoxon_lfp(
                    pred_data['true'], pred_data['standard'], pred_data['recursive'])
                report[f'{model_name}_cycle_level_wilcoxon'] = test_result

    lmm_results = {}
    for model_key, model_name in [('xgb', 'XGBoost'), ('lstm', 'LSTM'), ('gru', 'GRU')]:
        if model_key in all_predictions:
            pred_data = all_predictions[model_key]
            if all(k in pred_data for k in ['true', 'standard', 'recursive']):
                lmm_results[model_name] = linear_mixed_model_analysis_lfp(
                    {model_key: pred_data}, model_name=model_name)
    report['lmm_analysis'] = lmm_results

    if ablation_lag_li and ablation_lag_free:
        print("\n" + "=" * 70)
        print("LAG-LI vs LAG-SIZ ABLATION ISTATISTIKSEL TESTI (CH17)")
        print("=" * 70)
        ablation_stats = {}
        for model_name in ['XGBoost', 'LSTM', 'GRU']:
            li = ablation_lag_li.get(model_name, {})
            lf = ablation_lag_free.get(model_name, {})
            if li and lf and 'y_true' in li and 'predicted' in li and \
               'y_true' in lf and 'predicted' in lf:
                print(f"\n{model_name}:")
                stat = ablation_cycle_level_wilcoxon_lfp(
                    li['y_true'], li['predicted'], lf['predicted'])
                ablation_stats[model_name] = stat
                print(f"  n_cycles: {stat['n_cycles']}")
                print(f"  Wilcoxon p (exploratory): {stat['p_wilcoxon_exploratory']:.6e}")
                print(f"  Cohen's d_z: {stat['cohen_d_z']:.4f} ({stat['effect_size']})")
                print(f"  Block-bootstrap %95 GA: [{stat['ci_95_lower']:.6f}, {stat['ci_95_upper']:.6f}]")
                print(f"  Delta error (lag-li - lag-siz): {stat['delta_error']:.6f}")
        report['ablation_statistical_tests'] = ablation_stats

    report['friedman_nemenyi'] = {
        'applied': False,
        'reason': 'CH17 tek batarya + yuksek otokorelasyon'}

    persistence_val = results_df['persistence_RMSE'].values[0]
    xgb_std_val = results_df['xgb_standard_RMSE'].values[0]
    report['persistence_baseline'] = {
        'persistence_rmse': float(persistence_val),
        'xgb_standard_rmse': float(xgb_std_val)}

    return report


# ============================================================
# 9. FIGURE 5 ICIN HIBRIT RECURSIVE (XGBoost / LSTM / GRU)  -
# ============================================================

from sklearn.linear_model import Ridge

HYB_INIT_SOH = 1.0            # Eq. 12
HYB_SOH_MIN, HYB_SOH_MAX = 0.5, 1.0
HYB_W_RIDGE = 0.5
HYB_RIDGE_ALPHA = 10.0
HYB_LAG_NOISE_FRAC = 0.4
HYB_N_NOISY_COPIES = 2
HYB_SEED = 42
SCREEN_THR = 0.5
FIG5_SHOW_RMSE_IN_LEGEND = False


def augment_noisy_lags(X, y, cols, n_copies, noise_sd, rng):

    i1, i2 = cols.index('SOH_lag1'), cols.index('SOH_lag2')
    Xs, ys = [X], [y]
    for _ in range(n_copies):
        Xn = X.copy()
        common = rng.normal(0, noise_sd, len(Xn))
        Xn[:, i1] += common + rng.normal(0, noise_sd / 6, len(Xn))
        Xn[:, i2] += common + rng.normal(0, noise_sd / 6, len(Xn))
        Xs.append(Xn)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


class HybridModel:
    """w_ridge=0 -> yalniz XGB, w_ridge=1 -> yalniz Ridge."""

    def __init__(self, cols, w_ridge, monotone, noisy, soh_std, seed=HYB_SEED,
                 ridge_lagfree=False, ridge_features=None):
        self.cols, self.w, self.monotone, self.noisy = cols, w_ridge, monotone, noisy
        # ridge_lagfree=True: Ridge SOH_lag1/2 KULLANMAZ (yalniz fiziksel olcumler)
        self.ridge_idx = [i for i, c in enumerate(cols)
                          if not (ridge_lagfree and 'lag' in c.lower())]
        if ridge_features is not None:   # yalnizca EGITIM verisiyle secilmis ozellikler
            self.ridge_idx = [i for i, c in enumerate(cols) if c in ridge_features]
        self.soh_std, self.seed = soh_std, seed

    def fit(self, train_df):
        cols = self.cols
        X = train_df[cols].values.astype(float)
        y = train_df['SOH'].values.astype(float)
        self.med = np.nanmedian(X, axis=0)
        if self.noisy:
            rng = np.random.default_rng(self.seed)
            X, y = augment_noisy_lags(
                X, y, cols, HYB_N_NOISY_COPIES,
                HYB_LAG_NOISE_FRAC * self.soh_std, rng)
        self.xgb = None
        if self.w < 1.0:
            params = dict(XGB_PARAMS)
            if self.monotone:
                params['monotone_constraints'] = tuple(
                    1 if c in ('SOH_lag1', 'SOH_lag2') else 0 for c in cols)
            self.xgb = XGBRegressor(**params).fit(X, y)
        self.ridge = None
        if self.w > 0.0:
            Xr = X[:, self.ridge_idx]
            Xi = np.where(np.isnan(Xr), self.med[self.ridge_idx], Xr)
            self.scaler = StandardScaler().fit(Xi)
            self.ridge = Ridge(alpha=HYB_RIDGE_ALPHA).fit(self.scaler.transform(Xi), y)
        return self

    def predict_row(self, row):
        row = np.where(np.isnan(row), self.med, row).reshape(1, -1)
        p = 0.0
        if self.xgb is not None:
            p += (1 - self.w) * float(self.xgb.predict(row)[0])
        if self.ridge is not None:
            rr = row[:, self.ridge_idx]
            p += self.w * float(self.ridge.predict(self.scaler.transform(rr))[0])
        return p

    def rollout(self, test_df, init=HYB_INIT_SOH):
        df = test_df.reset_index(drop=True)
        F = df[self.cols].values.astype(float)
        i1, i2 = self.cols.index('SOH_lag1'), self.cols.index('SOH_lag2')
        preds = []
        for i in range(len(df)):
            if i == 0:
                preds.append(init)
                continue
            row = F[i].copy()
            row[i1] = preds[i - 1]
            row[i2] = preds[i - 2] if i >= 2 else init
            preds.append(float(np.clip(self.predict_row(row), HYB_SOH_MIN, HYB_SOH_MAX)))
        return np.array(preds)


def residual_summary(y_true, y_pred):
    """Figure 5 residual analizi icin ozet: (Actual - Predicted)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    n = min(len(y_true), len(y_pred))
    r = y_true[:n] - y_pred[:n]
    ae = np.abs(r)
    x = np.arange(n)
    return {'resid_mean(bias)': float(np.mean(r)),
            'resid_std': float(np.std(r)),
            'resid_maxabs': float(np.max(ae)),
            'abs_err_slope_beta1': float(np.polyfit(x, ae, 1)[0]) if n > 1 else 0.0,
            'resid_slope': float(np.polyfit(x, r, 1)[0]) if n > 1 else 0.0}


def screen_features(train_df, lag_features, thr=SCREEN_THR):
    feats = [c for c in lag_features if 'lag' not in c.lower()]
    keep = []
    for c in feats:
        x = train_df[c].fillna(train_df[c].median())
        if x.std() > 0 and abs(np.corrcoef(x, train_df['SOH'])[0, 1]) >= thr:
            keep.append(c)
    return keep


def _sequences(X, y, lookback):
    Xs = [X[i - lookback + 1:i + 1] for i in range(lookback - 1, len(X))]
    return (np.asarray(Xs, dtype=np.float32),
            np.asarray(y[lookback - 1:], dtype=np.float32))


def train_dl(model_name, train_df, cols, noisy, soh_std, lookback=DL_LOOKBACK):

    X_raw = train_df[cols].values.astype(float)
    y_raw = train_df['SOH'].values.astype(float)
    x_scaler = StandardScaler().fit(X_raw)
    y_scaler = StandardScaler().fit(y_raw.reshape(-1, 1))
    y_s = y_scaler.transform(y_raw.reshape(-1, 1)).ravel()

    Xseq, yseq = [], []
    xs, ys = _sequences(x_scaler.transform(X_raw), y_s, lookback)
    Xseq.append(xs); yseq.append(ys)
    if noisy:
        rng = np.random.default_rng(HYB_SEED)
        i1, i2 = cols.index('SOH_lag1'), cols.index('SOH_lag2')
        for _ in range(HYB_N_NOISY_COPIES):
            Xn = X_raw.copy()
            sd = HYB_LAG_NOISE_FRAC * soh_std
            common = rng.normal(0, sd, len(Xn))
            Xn[:, i1] += common + rng.normal(0, sd / 6, len(Xn))
            Xn[:, i2] += common + rng.normal(0, sd / 6, len(Xn))
            xs, ys = _sequences(x_scaler.transform(Xn), y_s, lookback)
            Xseq.append(xs); yseq.append(ys)
    model = train_deep_model(model_name, np.concatenate(Xseq), np.concatenate(yseq))
    return model, x_scaler, y_scaler


def deep_hybrid_recursive(model, x_scaler, y_scaler, test_df, cols, ridge_member,
                          w_ridge, lookback=DL_LOOKBACK, init=HYB_INIT_SOH,
                          skip_first_n=None, clip=True):

    if skip_first_n is None:
        skip_first_n = lookback - 1
    df = test_df.sort_values('cycle_id').reset_index(drop=True)
    F = df[cols].values.astype(np.float32).copy()
    i1, i2 = cols.index('SOH_lag1'), cols.index('SOH_lag2')
    F[:, i1] = init
    F[:, i2] = init
    preds = []
    for i in range(len(df)):
        if i == 0:
            preds.append(init)
            continue
        F[i, i1] = preds[i - 1]
        F[i, i2] = preds[i - 2] if i >= 2 else init
        start = max(0, i - lookback + 1)
        for j in range(start, i + 1):
            F[j, i1] = preds[j - 1] if j >= 1 else init
            F[j, i2] = preds[j - 2] if j >= 2 else init
        seq = F[start:i + 1]
        if len(seq) < lookback:
            seq = np.vstack([np.repeat(seq[[0]], lookback - len(seq), axis=0), seq])
        seq_s = x_scaler.transform(seq).astype(np.float32)
        p_dl = float(y_scaler.inverse_transform(
            model.predict(seq_s[np.newaxis], verbose=0).reshape(-1, 1))[0, 0])
        p = p_dl
        if ridge_member is not None and w_ridge > 0:
            p = (1 - w_ridge) * p_dl + w_ridge * ridge_member.predict_row(F[i].astype(float))
        if clip:
            p = float(np.clip(p, HYB_SOH_MIN, HYB_SOH_MAX))
        preds.append(p)
    preds = np.asarray(preds)
    y_true = df['SOH'].values.astype(float)
    return preds[skip_first_n:], y_true[skip_first_n:]


def plot_fig5_paper(y_true, p_hyb, label, save_path):

    n = min(len(y_true), len(p_hyb))
    x = np.arange(n)
    lab = f'{label}-Hybrid Recursive'
    if FIG5_SHOW_RMSE_IN_LEGEND:
        lab += f" (RMSE={evaluate_metrics_only(y_true, p_hyb)['RMSE']:.4f})"
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.plot(x, y_true[:n], 'b-', lw=1.8, label='Actual SOH')
    ax.plot(x, p_hyb[:n], 'r-', lw=1.5, label=lab)
    ax.fill_between(x, y_true[:n], p_hyb[:n], color='red', alpha=0.15, label='Error Gap')
    ax.set_xlabel('Cycle Number'); ax.set_ylabel('SOH'); ax.grid(alpha=0.3)
    ax.set_title(f'{label}-Hybrid (Recursive)')
    ax.legend(loc='lower left', fontsize=8)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def plot_fig5_compare(y_true, p_base, p_hyb, rm_base, rm_hyb, save_path):
    n = len(y_true)
    x = np.arange(n)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    ax = axes[0]
    ax.plot(x, y_true, 'b-', lw=1.8, label='Actual SOH')
    ax.plot(x, p_base, color='orange', ls='--', lw=1.5,
            label=f'XGBoost Recursive (RMSE={rm_base:.4f})')
    ax.plot(x, p_hyb, 'r-', lw=1.6,
            label=f'XGBoost-Hybrid Recursive (RMSE={rm_hyb:.4f})')
    ax.fill_between(x, y_true, p_hyb, color='red', alpha=0.12)
    ax.set_xlabel('Cycle Number'); ax.set_ylabel('SOH'); ax.grid(alpha=0.3)
    ax.set_title('CH17: Actual vs. Predicted SOH'); ax.legend(fontsize=8, loc='lower left')

    ax = axes[1]
    ax.plot(x, y_true - p_base, color='orange', ls='--', lw=1.4, label='XGBoost Recursive')
    ax.plot(x, y_true - p_hyb, 'r-', lw=1.4, label='XGBoost-Hybrid Recursive')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('Cycle Number'); ax.set_ylabel('Residual (Actual - Predicted)')
    ax.grid(alpha=0.3); ax.set_title('Residuals'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def plot_residuals_hybrid(res_dict, save_path):
    """Figure 5 residual paneli: yalnizca hibrit (Actual - Predicted)."""
    k = len(res_dict)
    fig, axes = plt.subplots(1, k, figsize=(5.5 * k, 4.5), dpi=300, squeeze=False)
    for ax, (nm, (y, pf)) in zip(axes[0], res_dict.items()):
        n = min(len(y), len(pf))
        ax.plot(np.arange(n), y[:n] - pf[:n], 'r-', lw=1.3)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_title(f'{nm}-Hybrid (Recursive)'); ax.set_xlabel('Cycle Number')
        ax.set_ylabel('Residual (Actual - Predicted)'); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)


def run_figure5_hybrid(train_df, test_df_full, test_df_common, lag_features,
                       pred_xgb_rec, lstm_out, gru_out, output_dir):

    print("\n" + "=" * 70)
    print("FIGURE 5 - HIBRIT RECURSIVE (XGBoost / LSTM / GRU)")
    print("=" * 70)
    y_true = test_df_common['SOH'].values
    soh_std = float(train_df['SOH'].std())
    kept = screen_features(train_df, lag_features)
    print(f"   Egitim verisiyle secilen ozellikler (|corr|>={SCREEN_THR}): {kept}")

    rows, res_plot = [], {}
    pred_out = pd.DataFrame({'cycle': np.arange(len(y_true)), 'actual': y_true,
                             'xgb_recursive_baseline': pred_xgb_rec})

    def _row(name, y, p_base, p_hyb):
        mb, mh = evaluate_metrics_only(y, p_base), evaluate_metrics_only(y, p_hyb)
        rb, rh = residual_summary(y, p_base), residual_summary(y, p_hyb)
        rows.append({'model': name,
                     'RMSE_baseline': mb['RMSE'], 'RMSE_hybrid': mh['RMSE'],
                     'RMSE_change_%': (mh['RMSE'] - mb['RMSE']) / mb['RMSE'] * 100,
                     'MAE_baseline': mb['MAE'], 'MAE_hybrid': mh['MAE'],
                     'MAE_change_%': (mh['MAE'] - mb['MAE']) / mb['MAE'] * 100,
                     'maxabs_resid_baseline': rb['resid_maxabs'],
                     'maxabs_resid_hybrid': rh['resid_maxabs'],
                     'resid_mean_baseline': rb['resid_mean(bias)'],
                     'resid_mean_hybrid': rh['resid_mean(bias)']})

    # ---- XGBoost ----
    hm = HybridModel(lag_features, HYB_W_RIDGE, True, True, soh_std,
                     ridge_lagfree=True, ridge_features=kept).fit(train_df)
    p_xgb = hm.rollout(test_df_common)
    _row('XGBoost', y_true, pred_xgb_rec, p_xgb)
    pred_out['xgb_hybrid'] = p_xgb
    res_plot['XGBoost'] = (y_true, p_xgb)
    plot_fig5_paper(y_true, p_xgb, 'XGBoost', os.path.join(output_dir, 'Figure5a_xgboost_hybrid.png'))
    plot_fig5_compare(y_true, pred_xgb_rec, p_xgb,
                      rows[-1]['RMSE_baseline'], rows[-1]['RMSE_hybrid'],
                      os.path.join(output_dir, 'internal_compare_xgboost.png'))

    # ---- LSTM / GRU ----
    if TF_AVAILABLE:
        ridge_member = HybridModel(lag_features, 1.0, False, False, soh_std,
                                   ridge_lagfree=True, ridge_features=kept).fit(train_df)
        for key, nm, letter, out in [('lstm', 'LSTM', 'b', lstm_out), ('gru', 'GRU', 'c', gru_out)]:
            if not out:
                continue
            try:
                model, xs, ys = train_dl(nm, train_df, lag_features, True, soh_std)
                p_hyb, y_dl = deep_hybrid_recursive(model, xs, ys, test_df_full, lag_features,
                                                    ridge_member, HYB_W_RIDGE)
                p_base = np.asarray(out['recursive_pred'])
                y_b = np.asarray(out['recursive_true'])
                n = min(len(p_base), len(p_hyb), len(y_b))
                _row(nm, y_b[:n], p_base[:n], p_hyb[-n:])
                res_plot[nm] = (y_b[:n], p_hyb[-n:])
                plot_fig5_paper(y_b[:n], p_hyb[-n:], nm,
                                os.path.join(output_dir, f'Figure5{letter}_{key}_hybrid.png'))
                plot_fig5_compare(y_b[:n], p_base[:n], p_hyb[-n:],
                                  rows[-1]['RMSE_baseline'], rows[-1]['RMSE_hybrid'],
                                  os.path.join(output_dir, f'internal_compare_{key}.png'))
                pred_out[f'{key}_hybrid'] = np.concatenate(
                    [np.full(len(y_true) - n, np.nan), p_hyb[-n:]])[:len(y_true)]
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"   {nm} hibrit hatasi: {e}")

    plot_residuals_hybrid(res_plot, os.path.join(output_dir, 'Figure5_residuals_hybrid.png'))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(os.path.join(output_dir, 'hybrid_vs_baseline_fig5.csv'), index=False)
    pred_out.to_csv(os.path.join(output_dir, 'CH17_predictions_hybrid.csv'), index=False)
    print("\nOZET: BASELINE (orijinal recursive) -> HIBRIT")
    for r in rows:
        print(f"  {r['model']:8s} RMSE {r['RMSE_baseline']:.6f} -> {r['RMSE_hybrid']:.6f} "
              f"({r['RMSE_change_%']:+.1f}%)   MAE {r['MAE_baseline']:.6f} -> {r['MAE_hybrid']:.6f} "
              f"({r['MAE_change_%']:+.1f}%)   max|resid| {r['maxabs_resid_baseline']:.4f} -> "
              f"{r['maxabs_resid_hybrid']:.4f}")
    print("Not: tek batarya, tek 70/30 bolme, tek kosu; sonuc gostergesel (istatistiksel degil).")
    print(f"Hibrit Figure 5 ciktilari: {output_dir}")


# ============================================================
# 8. MAIN PIPELINE
# ============================================================

def main_pipeline_lfp(file_path):
    print("=" * 70)
    print("LFP (CH17) SOH PREDICTION - MAJOR FIX v5")
    print("=" * 70)

    output_dir = os.path.join(os.path.dirname(file_path),
                              "soh_analysis_results_lfp_majorfix_v5")
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(file_path)
    print(f"   Total rows: {len(df):,}")

    df_feat = extract_cycle_features_no_leakage_single(df)
    df_feat['battery_id'] = 'CH17'
    df_feat = df_feat.sort_values(['battery_id', 'cycle_id'])
    df_feat = create_rolling_features_no_leakage_single(df_feat, window=3)
    df_feat = add_degradation_features_adaptive_single(df_feat)

    exclude_cols = ['SOH', 'battery_id', 'cycle_id']
    feature_cols = [c for c in df_feat.columns if c not in exclude_cols]

    n = len(df_feat)
    train_size = int(n * 0.7)
    train_df = df_feat.iloc[:train_size].copy()
    test_df = df_feat.iloc[train_size:].copy()

    train_df = add_lag_features_no_initial_gt_single(train_df).dropna()
    test_df_full = add_lag_features_no_initial_gt_single(test_df)

    lag_features = feature_cols + ['SOH_lag1', 'SOH_lag2']
    lag_features = [f for f in lag_features if f in train_df.columns]

    common_test_mask = test_df_full[['SOH_lag1', 'SOH_lag2']].notna().all(axis=1)
    test_df_common = test_df_full[common_test_mask].copy()
    print(f"   Common test cycles: {len(test_df_common)}")

    shap_results = {}
    ablation_shap_results = {}
    ablation_lag_li = {}
    ablation_lag_free = {}

    # XGBoost
    print("\n" + "=" * 50 + "\nXGBOOST (lag'li)\n" + "=" * 50)
    X_train = train_df[lag_features]
    y_train = train_df['SOH']

    model_xgb = XGBRegressor(**XGB_PARAMS)
    model_xgb.fit(X_train, y_train)

    X_test_common = test_df_common[lag_features]
    y_test_common = test_df_common['SOH']

    pred_xgb_std = model_xgb.predict(X_test_common)
    m_xgb_std = evaluate_metrics_only(y_test_common, pred_xgb_std)

    pred_xgb_rec = recursive_forecast_deployment_realistic_single(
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

    y_tp = test_df_common['SOH'].values[1:]
    y_pp = test_df_common['SOH'].shift(1).dropna().values
    m_pers = evaluate_metrics_only(y_tp, y_pp) if len(y_tp) > 0 else {
        'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}

    ablation_lag_li['XGBoost'] = {
        'standard_RMSE': m_xgb_std['RMSE'],
        'standard_MAE': m_xgb_std['MAE'],
        'recursive_RMSE': m_xgb_rec['RMSE'],
        'recursive_MAE': m_xgb_rec['MAE'],
        'y_true': y_test_common.values,
        'predicted': pred_xgb_std}

    try:
        ns = min(100, len(X_test_common))
        shap_results['CH17'] = physical_interpretation_analysis(
            model_xgb, lag_features, X_test_common.iloc[:ns].values)
    except Exception as e:
        print(f"   SHAP hatası: {e}")

    print("\n" + "=" * 50 + "\nXGBOOST (lag'siz)\n" + "=" * 50)
    lag_free_out = run_lag_free_ablation_xgboost_single(
        train_df, test_df_full, feature_cols,
        common_test_mask=common_test_mask)
    if lag_free_out:
        m_xgb_lf = lag_free_out['metrics']
        print(f"   XGB Lag-siz Std -> RMSE: {m_xgb_lf['RMSE']:.6f}")
        ablation_lag_free['XGBoost'] = {
            'standard_RMSE': m_xgb_lf['RMSE'],
            'standard_MAE': m_xgb_lf['MAE'],
            'y_true': lag_free_out['y_true'],
            'predicted': lag_free_out['predictions']}

        try:
            X_test_lf = test_df_common[lag_free_out['features']].iloc[:100].values
            ablation_shap_results['CH17'] = shap_lag_free_analysis(
                lag_free_out['model'], lag_free_out['features'], X_test_lf)
        except Exception as e:
            print(f"   SHAP (lag-free) hatası: {e}")

    # LSTM
    lstm_out = None
    horizon_lstm_std = {'absolute_error_temporal_slope_beta1': np.nan}
    horizon_lstm_rec = {'absolute_error_temporal_slope_beta1': np.nan}
    if TF_AVAILABLE:
        print("\n" + "=" * 50 + "\nLSTM (lag'li)\n" + "=" * 50)
        try:
            lstm_out = run_deep_learning_supplementary(
                train_df, test_df_full, lag_features, 'LSTM', DL_LOOKBACK)
            if lstm_out:
                m_lstm_std = lstm_out['standard']
                m_lstm_rec = lstm_out['recursive']
                print(f"   LSTM Std -> RMSE: {m_lstm_std['RMSE']:.6f}, "
                      f"Rec -> RMSE: {m_lstm_rec['RMSE']:.6f}")
                ablation_lag_li['LSTM'] = {
                    'standard_RMSE': m_lstm_std['RMSE'],
                    'standard_MAE': m_lstm_std['MAE'],
                    'recursive_RMSE': m_lstm_rec['RMSE'],
                    'recursive_MAE': m_lstm_rec['MAE'],
                    'y_true': lstm_out['standard_true'],
                    'predicted': lstm_out['standard_pred']}

                horizon_lstm_std = evaluate_horizon_performance_metrics_only(
                    lstm_out['standard_true'], lstm_out['standard_pred'])
                horizon_lstm_rec = evaluate_horizon_performance_metrics_only(
                    lstm_out['recursive_true'], lstm_out['recursive_pred'])
                print(f"   LSTM beta1 Std: {horizon_lstm_std.get('absolute_error_temporal_slope_beta1', np.nan):.6f}, "
                      f"Rec: {horizon_lstm_rec.get('absolute_error_temporal_slope_beta1', np.nan):.6f}")
        except Exception as e:
            print(f"   LSTM failed: {e}")
            m_lstm_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
            m_lstm_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
    else:
        m_lstm_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
        m_lstm_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}

    if TF_AVAILABLE:
        try:
            lstm_lf = run_lag_free_ablation_deep_single(
                train_df, test_df_full, feature_cols, 'LSTM',
                common_test_mask=common_test_mask)
            if lstm_lf:
                ablation_lag_free['LSTM'] = {
                    'standard_RMSE': lstm_lf['metrics']['RMSE'],
                    'standard_MAE': lstm_lf['metrics']['MAE'],
                    'y_true': lstm_lf['y_true'],
                    'predicted': lstm_lf['predictions']}
        except Exception as e:
            print(f"   LSTM lag-free failed: {e}")

    # GRU
    gru_out = None
    horizon_gru_std = {'absolute_error_temporal_slope_beta1': np.nan}
    horizon_gru_rec = {'absolute_error_temporal_slope_beta1': np.nan}
    if TF_AVAILABLE:
        print("\n" + "=" * 50 + "\nGRU (lag'li)\n" + "=" * 50)
        try:
            gru_out = run_deep_learning_supplementary(
                train_df, test_df_full, lag_features, 'GRU', DL_LOOKBACK)
            if gru_out:
                m_gru_std = gru_out['standard']
                m_gru_rec = gru_out['recursive']
                print(f"   GRU Std -> RMSE: {m_gru_std['RMSE']:.6f}, "
                      f"Rec -> RMSE: {m_gru_rec['RMSE']:.6f}")
                ablation_lag_li['GRU'] = {
                    'standard_RMSE': m_gru_std['RMSE'],
                    'standard_MAE': m_gru_std['MAE'],
                    'recursive_RMSE': m_gru_rec['RMSE'],
                    'recursive_MAE': m_gru_rec['MAE'],
                    'y_true': gru_out['standard_true'],
                    'predicted': gru_out['standard_pred']}

                horizon_gru_std = evaluate_horizon_performance_metrics_only(
                    gru_out['standard_true'], gru_out['standard_pred'])
                horizon_gru_rec = evaluate_horizon_performance_metrics_only(
                    gru_out['recursive_true'], gru_out['recursive_pred'])
                print(f"   GRU beta1 Std: {horizon_gru_std.get('absolute_error_temporal_slope_beta1', np.nan):.6f}, "
                      f"Rec: {horizon_gru_rec.get('absolute_error_temporal_slope_beta1', np.nan):.6f}")
        except Exception as e:
            print(f"   GRU failed: {e}")
            m_gru_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
            m_gru_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
    else:
        m_gru_std = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}
        m_gru_rec = {'RMSE': np.inf, 'MAE': np.inf, 'MAPE': np.inf}

    if TF_AVAILABLE:
        try:
            gru_lf = run_lag_free_ablation_deep_single(
                train_df, test_df_full, feature_cols, 'GRU',
                common_test_mask=common_test_mask)
            if gru_lf:
                ablation_lag_free['GRU'] = {
                    'standard_RMSE': gru_lf['metrics']['RMSE'],
                    'standard_MAE': gru_lf['metrics']['MAE'],
                    'y_true': gru_lf['y_true'],
                    'predicted': gru_lf['predictions']}
        except Exception as e:
            print(f"   GRU lag-free failed: {e}")

    # Sonuçlar
    results_df = pd.DataFrame({
        'battery': ['CH17'],
        'xgb_standard_RMSE': [m_xgb_std['RMSE']],
        'xgb_recursive_RMSE': [m_xgb_rec['RMSE']],
        'xgb_standard_MAE': [m_xgb_std['MAE']],
        'xgb_recursive_MAE': [m_xgb_rec['MAE']],
        'xgb_beta1_std': [horizon_xgb_std.get('absolute_error_temporal_slope_beta1', np.nan)],
        'xgb_beta1_rec': [horizon_xgb_rec.get('absolute_error_temporal_slope_beta1', np.nan)],
        'xgb_horizon_std_RMSE_h1': [horizon_xgb_std.get('horizon_1_RMSE', np.nan)],
        'xgb_horizon_rec_RMSE_h1': [horizon_xgb_rec.get('horizon_1_RMSE', np.nan)],
        'xgb_horizon_std_RMSE_h5': [horizon_xgb_std.get('horizon_5_RMSE', np.nan)],
        'xgb_horizon_rec_RMSE_h5': [horizon_xgb_rec.get('horizon_5_RMSE', np.nan)],
        'xgb_horizon_std_RMSE_h10': [horizon_xgb_std.get('horizon_10_RMSE', np.nan)],
        'xgb_horizon_rec_RMSE_h10': [horizon_xgb_rec.get('horizon_10_RMSE', np.nan)],
        'xgb_horizon_std_RMSE_h20': [horizon_xgb_std.get('horizon_20_RMSE', np.nan)],
        'xgb_horizon_rec_RMSE_h20': [horizon_xgb_rec.get('horizon_20_RMSE', np.nan)],
        'xgb_horizon_std_RMSE_h50': [horizon_xgb_std.get('horizon_50_RMSE', np.nan)],
        'xgb_horizon_rec_RMSE_h50': [horizon_xgb_rec.get('horizon_50_RMSE', np.nan)],
        'lstm_standard_RMSE': [m_lstm_std['RMSE']],
        'lstm_recursive_RMSE': [m_lstm_rec['RMSE']],
        'lstm_standard_MAE': [m_lstm_std['MAE']],
        'lstm_recursive_MAE': [m_lstm_rec['MAE']],
        'lstm_beta1_std': [horizon_lstm_std.get('absolute_error_temporal_slope_beta1', np.nan)],
        'lstm_beta1_rec': [horizon_lstm_rec.get('absolute_error_temporal_slope_beta1', np.nan)],
        'lstm_horizon_std_RMSE_h1': [horizon_lstm_std.get('horizon_1_RMSE', np.nan)],
        'lstm_horizon_rec_RMSE_h1': [horizon_lstm_rec.get('horizon_1_RMSE', np.nan)],
        'lstm_horizon_std_RMSE_h5': [horizon_lstm_std.get('horizon_5_RMSE', np.nan)],
        'lstm_horizon_rec_RMSE_h5': [horizon_lstm_rec.get('horizon_5_RMSE', np.nan)],
        'lstm_horizon_std_RMSE_h10': [horizon_lstm_std.get('horizon_10_RMSE', np.nan)],
        'lstm_horizon_rec_RMSE_h10': [horizon_lstm_rec.get('horizon_10_RMSE', np.nan)],
        'lstm_horizon_std_RMSE_h20': [horizon_lstm_std.get('horizon_20_RMSE', np.nan)],
        'lstm_horizon_rec_RMSE_h20': [horizon_lstm_rec.get('horizon_20_RMSE', np.nan)],
        'lstm_horizon_std_RMSE_h50': [horizon_lstm_std.get('horizon_50_RMSE', np.nan)],
        'lstm_horizon_rec_RMSE_h50': [horizon_lstm_rec.get('horizon_50_RMSE', np.nan)],
        'gru_standard_RMSE': [m_gru_std['RMSE']],
        'gru_recursive_RMSE': [m_gru_rec['RMSE']],
        'gru_standard_MAE': [m_gru_std['MAE']],
        'gru_recursive_MAE': [m_gru_rec['MAE']],
        'gru_beta1_std': [horizon_gru_std.get('absolute_error_temporal_slope_beta1', np.nan)],
        'gru_beta1_rec': [horizon_gru_rec.get('absolute_error_temporal_slope_beta1', np.nan)],
        'gru_horizon_std_RMSE_h1': [horizon_gru_std.get('horizon_1_RMSE', np.nan)],
        'gru_horizon_rec_RMSE_h1': [horizon_gru_rec.get('horizon_1_RMSE', np.nan)],
        'gru_horizon_std_RMSE_h5': [horizon_gru_std.get('horizon_5_RMSE', np.nan)],
        'gru_horizon_rec_RMSE_h5': [horizon_gru_rec.get('horizon_5_RMSE', np.nan)],
        'gru_horizon_std_RMSE_h10': [horizon_gru_std.get('horizon_10_RMSE', np.nan)],
        'gru_horizon_rec_RMSE_h10': [horizon_gru_rec.get('horizon_10_RMSE', np.nan)],
        'gru_horizon_std_RMSE_h20': [horizon_gru_std.get('horizon_20_RMSE', np.nan)],
        'gru_horizon_rec_RMSE_h20': [horizon_gru_rec.get('horizon_20_RMSE', np.nan)],
        'gru_horizon_std_RMSE_h50': [horizon_gru_std.get('horizon_50_RMSE', np.nan)],
        'gru_horizon_rec_RMSE_h50': [horizon_gru_rec.get('horizon_50_RMSE', np.nan)],
        'persistence_RMSE': [m_pers['RMSE']],
        'persistence_MAE': [m_pers['MAE']]})

    all_predictions = {'xgb': {
        'true': test_df_common['SOH'].values,
        'recursive': pred_xgb_rec, 'standard': pred_xgb_std}}
    if lstm_out:
        all_predictions['lstm'] = {
            'true': lstm_out['recursive_true'],
            'recursive': lstm_out['recursive_pred'],
            'standard': lstm_out['standard_pred']}
    if gru_out:
        all_predictions['gru'] = {
            'true': gru_out['recursive_true'],
            'recursive': gru_out['recursive_pred'],
            'standard': gru_out['standard_pred']}

        # ============================================================
        # CH17 TAHMİNLERİNİ KAYDET (Figure 5d-5f residual analizi için)
        # ============================================================
        try:
            # XGBoost: actual ve recursive aynı uzunlukta
            n_xgb = min(len(all_predictions['xgb']['true']),
                        len(all_predictions['xgb']['recursive']))
            df_xgb = pd.DataFrame({
                'cycle': range(n_xgb),
                'actual': all_predictions['xgb']['true'][:n_xgb],
                'xgb_recursive': all_predictions['xgb']['recursive'][:n_xgb],
            })

            # LSTM ve GRU: recursive_true ve recursive_pred aynı uzunlukta
            if 'lstm' in all_predictions:
                n_lstm = min(len(all_predictions['lstm']['true']),
                             len(all_predictions['lstm']['recursive']))
                df_lstm = pd.DataFrame({
                    'cycle': range(n_lstm),
                    'lstm_recursive': all_predictions['lstm']['recursive'][:n_lstm],
                })
            else:
                df_lstm = pd.DataFrame({'cycle': [], 'lstm_recursive': []})

            if 'gru' in all_predictions:
                n_gru = min(len(all_predictions['gru']['true']),
                            len(all_predictions['gru']['recursive']))
                df_gru = pd.DataFrame({
                    'cycle': range(n_gru),
                    'gru_recursive': all_predictions['gru']['recursive'][:n_gru],
                })
            else:
                df_gru = pd.DataFrame({'cycle': [], 'gru_recursive': []})


            df_out = df_xgb.merge(df_lstm, on='cycle', how='left') \
                .merge(df_gru, on='cycle', how='left')

            out_path = os.path.join(output_dir, 'CH17_predictions.csv')
            df_out.to_csv(out_path, index=False)
            print(f"\n   CH17 predictions kaydedildi: {out_path} ({len(df_out)} satır)")
        except Exception as e:
            print(f"   CH17 predictions kaydetme hatası: {e}")

    results_df.to_csv(os.path.join(output_dir, 'results_lfp_v5.csv'), index=False)


    try:
        run_figure5_hybrid(train_df, test_df_full, test_df_common, lag_features,
                           pred_xgb_rec, lstm_out, gru_out, output_dir)
    except Exception as e:
        print(f"   Figure 5 hibrit hatası: {e}")

    if shap_results:
        pd.DataFrame(shap_results).T.to_csv(
            os.path.join(output_dir, 'shap_lagli_lfp_v5.csv'))

    print("\n" + "=" * 70)
    print("LAG-FREE ABLATION ÖZETİ (CH17)")
    print("=" * 70)

    ablation_rows = []
    for model_name in ['XGBoost', 'LSTM', 'GRU']:
        li = ablation_lag_li.get(model_name, {})
        lf = ablation_lag_free.get(model_name, {})
        if li and lf:
            li_rmse = li.get('standard_RMSE', np.nan)
            lf_rmse = lf.get('standard_RMSE', np.nan)
            li_mae = li.get('standard_MAE', np.nan)
            lf_mae = lf.get('standard_MAE', np.nan)

            ablation_rows.append({
                'Model': model_name,
                'Lag-li Std RMSE': li_rmse,
                'Lag-li Recursive RMSE': li.get('recursive_RMSE', np.nan),
                'Lag-siz Std RMSE': lf_rmse,
                'DeltaRMSE': li_rmse - lf_rmse,
                'DeltaMAE': li_mae - lf_mae})

    ablation_df = pd.DataFrame(ablation_rows)
    if not ablation_df.empty:
        print(ablation_df.to_string(index=False))
        ablation_df.to_csv(os.path.join(output_dir, 'ablation_lfp_v5.csv'), index=False)

    if ablation_shap_results:
        pd.DataFrame(ablation_shap_results).T.to_csv(
            os.path.join(output_dir, 'shap_lagsiz_lfp_v5.csv'))

    model_names = ['XGBoost', 'LSTM', 'GRU'] if TF_AVAILABLE else ['XGBoost']
    stat_report = comprehensive_statistical_report_lfp(
        results_df, all_predictions,
        ablation_lag_li=ablation_lag_li,
        ablation_lag_free=ablation_lag_free,
        model_names=model_names)

    with open(os.path.join(output_dir, 'stat_report_lfp_v5.json'),
              'w', encoding='utf-8') as f:
        json.dump(stat_report, f, indent=2, default=str, ensure_ascii=False)

    print("\nLFP analysis complete!")
    return results_df, all_predictions, stat_report


# ############################################################################
# PART 2 - REVISION ADDITIONS (Reviewer 1).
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
from scipy.stats import ks_2samp, wilcoxon

# ============================================================
# 0. CONFIGURATION  (edit the path)
# ============================================================

CONFIG = {
    'LFP_FILE': r"C:\Users\LENOVO\Desktop\LiFePO4 Veri Setleri\LiFePO4_CH17\duzenlenmis_2018-04-12_batch8_CH17.csv",
    'OUT_DIR': None,  # None -> <folder of LFP_FILE>/revision_lfp_results
    'CELL': 'CH17',

    'SPLITS': [0.5, 0.6, 0.7, 0.8],  # 0.7 = paper
    'MAIN_SPLIT': 0.7,
    'SEEDS': [42, 0, 1, 2, 3],       # 42 = seed of the submitted paper
    'RUN_DL': True,
    'RUN_DL_FROZEN_HYBRID': True,
    'DL_EPOCHS': base.DL_EPOCHS,
    'LOOKBACK': base.DL_LOOKBACK,

    'Y0_GRID': [1.0, 0.98, 0.95, 0.90, 'true', 'lagfree'],
    'Y0_GRID_DL': [1.0, 'true'],

    # Frozen hybrid: same definition and values as revision_liion.py
    'HYB_W_RIDGE': 0.5,
    'HYB_RIDGE_ALPHA': 10.0,
    'HYB_SCREEN_THR': 0.5,
    'HYB_N_COPIES': 2,
    'HYB_NOISE_GRID': [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10],
    'HYB_CLIP': (0.5, 1.05),
    'HYB_INNER_VAL_FRAC': 0.2,  # last 20 % of the TRAINING segment selects the noise level

    'STEP_CURVE_MAX': 600,
}

TF_OK = base.TF_AVAILABLE
if TF_OK:
    import tensorflow as tf
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

M = base.evaluate_metrics_only


# ============================================================
# 1. DATA (identical to main_pipeline_lfp)
# ============================================================

def prepare(path, cell):
    df = pd.read_csv(path)
    f = base.extract_cycle_features_no_leakage_single(df)
    f['battery_id'] = cell
    f = f.sort_values(['battery_id', 'cycle_id'])
    f = base.create_rolling_features_no_leakage_single(f, window=3)
    f = base.add_degradation_features_adaptive_single(f)
    feature_cols = [c for c in f.columns if c not in ['SOH', 'battery_id', 'cycle_id']]
    return f, feature_cols


def split(df_feat, ratio):
    n = len(df_feat)
    ts = int(n * ratio)
    train_df = base.add_lag_features_no_initial_gt_single(df_feat.iloc[:ts].copy()).dropna()
    test_full = base.add_lag_features_no_initial_gt_single(df_feat.iloc[ts:].copy())
    mask = test_full[['SOH_lag1', 'SOH_lag2']].notna().all(axis=1)
    return train_df, test_full, mask


def xgb(seed, **extra):
    p = dict(base.XGB_PARAMS)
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


def delta_recursive(model, test_c, features, y0):
    """dSOH variant: SOH_t = SOH_(t-1) + f(x_t)."""
    X = test_c[features].to_numpy(dtype=float).copy()
    j1, j2 = features.index('SOH_lag1'), features.index('SOH_lag2')
    p = np.empty(len(X))
    p[0] = y0
    for i in range(1, len(X)):
        X[i, j1] = p[i - 1]
        X[i, j2] = p[i - 2] if i >= 2 else y0
        p[i] = p[i - 1] + model.predict(X[i:i + 1])[0]
    return p


# ============================================================
# 2. FROZEN HYBRID (same as revision_liion.py)
# ============================================================

def screen_features_frozen(train_df, features, thr):
    cand = [c for c in features if 'lag' not in c.lower()]
    corr = {}
    for c in cand:
        x = train_df[c].fillna(train_df[c].median())
        if x.std() > 0:
            corr[c] = abs(np.corrcoef(x, train_df['SOH'])[0, 1])
    keep = [c for c, r in corr.items() if r >= thr]
    if not keep:
        keep = [c for c, _ in sorted(corr.items(), key=lambda kv: -kv[1])[:4]]
    return keep


class FrozenHybrid:
    def __init__(self, features, noise_sd, seed, cfg):
        self.f = list(features)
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
        self.xgb = xgb(self.seed, monotone_constraints=mono).fit(Xa, ya)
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
        r = self.ridge.predict(self.sc.transform(Xr))
        p = np.empty(len(X))
        p[0] = y0
        for i in range(1, len(X)):
            X[i, self.j1] = p[i - 1]
            X[i, self.j2] = p[i - 2] if i >= 2 else y0
            v = (1 - w) * float(self.xgb.predict(X[i:i + 1])[0]) + w * float(r[i])
            p[i] = np.clip(v, lo, hi)
        return p


def select_noise_inner_time(train_df, features, cfg, seed):
    """Single cell: the last HYB_INNER_VAL_FRAC of the TRAINING segment is the validation part."""
    n = len(train_df)
    cut = int(n * (1 - cfg['HYB_INNER_VAL_FRAC']))
    tr, va = train_df.iloc[:cut], train_df.iloc[cut:]
    rows = []
    for sd in cfg['HYB_NOISE_GRID']:
        h = FrozenHybrid(features, sd, seed, cfg).fit(tr)
        p = h.rollout(va, 1.0)
        rows.append({'noise_sd': sd, 'inner_RMSE': M(va['SOH'].values, p)['RMSE']})
    tab = pd.DataFrame(rows)
    return float(tab.loc[tab['inner_RMSE'].idxmin(), 'noise_sd']), tab


# ============================================================
# 3. DISTRIBUTION SHIFT (R1-7)
# ============================================================

def shift_diagnostics(train_df, test_c, feature_cols, p_std, ratio):
    ytr, yte = train_df['SOH'].values, test_c['SOH'].values
    summ = {'split': ratio, 'n_train': len(train_df), 'n_test': len(test_c),
            'train_SOH_min': float(ytr.min()), 'train_SOH_max': float(ytr.max()),
            'test_SOH_min': float(yte.min()), 'test_SOH_max': float(yte.max()),
            'share_test_below_train_min': float((yte < ytr.min()).mean()),
            'xgb_std_pred_min': float(np.min(p_std)),
            'xgb_std_pred_floor_gap': float(np.min(p_std) - ytr.min())}
    feats = []
    for c in feature_cols:
        a, b = train_df[c].dropna(), test_c[c].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        ks = ks_2samp(a, b)
        ca = np.corrcoef(train_df[c].fillna(a.median()), ytr)[0, 1] if a.std() > 0 else np.nan
        cb = np.corrcoef(test_c[c].fillna(b.median()), yte)[0, 1] if b.std() > 0 else np.nan
        feats.append({'split': ratio, 'feature': c, 'KS_stat': float(ks.statistic), 'KS_p': float(ks.pvalue),
                      'corr_SOH_train': float(ca), 'corr_SOH_test': float(cb),
                      'train_mean': float(a.mean()), 'test_mean': float(b.mean())})
    return summ, feats


# ============================================================
# 4. DEEP LEARNING HELPERS
# ============================================================

def dl_train(train_df, cols, model_name, lookback):
    tv = train_df.dropna(subset=cols + ['SOH']).copy()
    xs = StandardScaler().fit(tv[cols].values)
    ys = StandardScaler().fit(tv[['SOH']].values)
    tr = train_df.copy()
    tr[cols] = xs.transform(tr[cols].values)
    tr['SOH'] = ys.transform(tr[['SOH']].values).ravel()
    Xs, yq = base.create_sequence_data(tr, cols, target_col='SOH', lookback=lookback)
    if len(Xs) == 0:
        return None, None, None
    return base.train_deep_model(model_name, Xs, yq), xs, ys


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
# 5. BLOCKS
# ============================================================

def xgb_block(ratio, seed, train_df, test_full, mask, feature_cols, noise_sd, cfg, rows, steps,
              shift_rows, feat_rows, keep_preds):
    lag_f = feature_cols + ['SOH_lag1', 'SOH_lag2']
    lf_f = base.identify_lag_free_features(feature_cols)
    test_c = test_full[mask].copy()
    y = test_c['SOH'].values

    def add(model, cond, pred, y_true=y, **kw):
        rows.append({'split': ratio, 'seed': seed, 'model': model, 'condition': cond,
                     **M(y_true, pred), **kw})

    m = xgb(seed).fit(train_df[lag_f], train_df['SOH'])
    p_std = m.predict(test_c[lag_f])
    add('XGBoost', 'A_standard', p_std)

    tr_lf = train_df.dropna(subset=lf_f + ['SOH'])
    mlf = xgb(seed).fit(tr_lf[lf_f], tr_lf['SOH'])
    p_lf_all = mlf.predict(test_full[lf_f])
    p_lf = p_lf_all[mask.values]
    add('XGBoost', 'D_lagfree', p_lf)

    est = pd.Series(p_lf_all, index=test_full.index)
    tb = test_c.copy()
    tb['SOH_lag1'] = est.shift(1)[mask].values
    tb['SOH_lag2'] = est.shift(2)[mask].values
    add('XGBoost', 'B_estimated_lags', m.predict(tb[lag_f]))

    rec = {}
    for v in cfg['Y0_GRID']:
        if v == 'true':
            k, y0 = 'true', float(y[0])
        elif v == 'lagfree':
            k, y0 = 'lagfree', float(p_lf[0])
        else:
            k, y0 = str(float(v)), float(v)
        rec[k] = fast_recursive(m, test_c, lag_f, y0)
        cond = 'C_recursive' if k == '1.0' else ('Cstar_recursive_true_y0' if k == 'true' else f'recursive_y0_{k}')
        add('XGBoost', cond, rec[k], y0=y0)
    if ratio == cfg['MAIN_SPLIT'] and seed == cfg['SEEDS'][0]:
        ref = base.recursive_forecast_deployment_realistic_single(
            m, test_c, lag_f, scaler=None, initial_soh_known=False)
        if not np.allclose(ref, rec['1.0'], atol=1e-6):
            raise RuntimeError("fast_recursive differs from the original recursive function")

    add('Persistence', 'A_standard', y[:-1], y_true=y[1:])
    add('NaiveConstant', 'C_recursive', np.full_like(y, 1.0))

    # dSOH (extrapolation-capable target), R1-7
    d = train_df['SOH'] - train_df['SOH_lag1']
    md = xgb(seed).fit(train_df[lag_f], d)
    add('XGBoost_dSOH', 'A_standard', test_c['SOH_lag1'].values + md.predict(test_c[lag_f]))
    add('XGBoost_dSOH', 'C_recursive', delta_recursive(md, test_c, lag_f, 1.0), y0=1.0)
    add('XGBoost_dSOH', 'Cstar_recursive_true_y0', delta_recursive(md, test_c, lag_f, float(y[0])), y0=float(y[0]))

    # hybrids
    hyb = FrozenHybrid(lag_f, noise_sd, seed, cfg).fit(train_df)
    ph = hyb.rollout(test_c, 1.0)
    add('Hybrid_frozen', 'C_recursive', ph, noise_sd=noise_sd)
    add('Hybrid_frozen', 'Cstar_recursive_true_y0', hyb.rollout(test_c, float(y[0])), noise_sd=noise_sd)
    soh_std = float(train_df['SOH'].std())
    kept = base.screen_features(train_df, lag_f)
    paper = base.HybridModel(lag_f, base.HYB_W_RIDGE, True, True, soh_std, seed=seed,
                             ridge_lagfree=True, ridge_features=kept).fit(train_df)
    pp = paper.rollout(test_c)
    add('Hybrid_paper', 'C_recursive', pp)

    if seed == cfg['SEEDS'][0]:
        s, f = shift_diagnostics(train_df, test_c, feature_cols, p_std, ratio)
        shift_rows.append(s)
        feat_rows.extend(f)
    if ratio == cfg['MAIN_SPLIT']:
        K = min(len(y), cfg['STEP_CURVE_MAX'])
        for name, p in [('XGBoost_y0=1.0', rec['1.0']), ('XGBoost_y0=true', rec['true']),
                        ('Hybrid_frozen_y0=1.0', ph), ('Hybrid_paper_y0=1.0', pp)]:
            e = np.abs(y - p)[:K]
            for k in range(K):
                steps.append({'seed': seed, 'series': name, 'k': k, 'abs_err': float(e[k]),
                              'soh_true': float(y[k])})
        keep_preds.setdefault('xgb', []).append({'true': y, 'standard': p_std, 'recursive': rec['1.0'],
                                                  'hybrid_frozen': ph, 'hybrid_paper': pp})


def dl_block(seed, model_name, train_df, test_full, mask, feature_cols, noise_sd, cfg, rows, keep_preds, check):
    ratio = cfg['MAIN_SPLIT']
    base.DL_SEED = seed
    base.HYB_SEED = seed
    base.DL_EPOCHS = cfg['DL_EPOCHS']
    lb = cfg['LOOKBACK']
    lag_f = feature_cols + ['SOH_lag1', 'SOH_lag2']

    def add(model, cond, m, **kw):
        rows.append({'split': ratio, 'seed': seed, 'model': model, 'condition': cond, **m, **kw})

    model, xs, ys = dl_train(train_df, lag_f, model_name, lb)
    if model is None:
        return
    y_std, p_std = base.deep_learning_standard_prediction(model, test_full, lag_f, xs, ys, lb)
    add(model_name, 'A_standard', M(y_std, p_std))
    first = float(test_full.sort_values('cycle_id')['SOH'].iloc[0])

    # see revision_liion.py: the original function passes NaN rolling features of the first
    # test cycles to model.predict; '_nanfix' fills them with training medians.
    nonlag = [c for c in lag_f if 'lag' not in c]
    test_fix = test_full.copy()
    test_fix[nonlag] = test_fix[nonlag].fillna(train_df[nonlag].median())
    p_rec_paper = None
    for v in cfg['Y0_GRID_DL']:
        y0 = first if v == 'true' else float(v)
        tag = 'C_recursive' if v == 1.0 else 'Cstar_recursive_true_y0'
        p_ref, y_ref = base.deep_learning_recursive_prediction(
            model, test_full, lag_f, xs, ys, lookback=lb, initial_soh=y0, skip_first_n=lb - 1)
        add(model_name, tag, M(y_ref, p_ref), y0=y0)
        if v == 1.0:
            p_rec_paper, y_rec_paper = p_ref, y_ref
        p, yt = dl_recursive_fast(model, test_fix, lag_f, xs, ys, lb, y0, lb - 1)
        add(model_name, tag + '_nanfix', M(yt, p), y0=y0)
        if check and v == 1.0:
            p_chk, _ = base.deep_learning_recursive_prediction(
                model, test_fix, lag_f, xs, ys, lookback=lb, initial_soh=1.0, skip_first_n=lb - 1)
            if not np.allclose(p_chk, p, atol=1e-4):
                raise RuntimeError("dl_recursive_fast differs from the original DL recursive function")

    lf = base.run_lag_free_ablation_deep_single(train_df, test_full, feature_cols, model_name,
                                                common_test_mask=mask)
    if lf:
        add(model_name, 'D_lagfree', lf['metrics'])

    # the paper's DL hybrid (Figure 5b/5c), now with this seed (R1-4)
    soh_std = float(train_df['SOH'].std())
    kept = base.screen_features(train_df, lag_f)
    ridge_member = base.HybridModel(lag_f, 1.0, False, False, soh_std,
                                    ridge_lagfree=True, ridge_features=kept).fit(train_df)
    frac0 = base.HYB_LAG_NOISE_FRAC
    mh, xh, yh = base.train_dl(model_name, train_df, lag_f, True, soh_std)
    p_h, y_h = base.deep_hybrid_recursive(mh, xh, yh, test_full, lag_f, ridge_member, base.HYB_W_RIDGE)
    add(f'{model_name}_Hybrid_paper', 'C_recursive', M(y_h, p_h))
    if cfg['RUN_DL_FROZEN_HYBRID'] and noise_sd > 0:
        base.HYB_LAG_NOISE_FRAC = noise_sd / soh_std  # lag-noise SD chosen on the training segment
        try:
            mf, xf, yf = base.train_dl(model_name, train_df, lag_f, True, soh_std)
            p_f, y_f = base.deep_hybrid_recursive(mf, xf, yf, test_full, lag_f, ridge_member, base.HYB_W_RIDGE)
            add(f'{model_name}_Hybrid_frozen', 'C_recursive', M(y_f, p_f), noise_sd=noise_sd)
        finally:
            base.HYB_LAG_NOISE_FRAC = frac0
    keep_preds.setdefault(model_name.lower(), []).append(
        {'true': y_rec_paper, 'standard': p_std, 'recursive': p_rec_paper})


# ============================================================
# 6. MAIN
# ============================================================

def main(cfg, reproduce_original=False):
    out_dir = cfg['OUT_DIR'] or os.path.join(os.path.dirname(cfg['LFP_FILE']), 'revision_lfp_results')
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    df_feat, feature_cols = prepare(cfg['LFP_FILE'], cfg['CELL'])
    print(f"{cfg['CELL']}: {len(df_feat)} cycles, {len(feature_cols)} features")
    rows, steps, shift_rows, feat_rows, noise_log = [], [], [], [], []
    keep_preds = {}

    for ratio in cfg['SPLITS']:
        train_df, test_full, mask = split(df_feat, ratio)
        lag_f = feature_cols + ['SOH_lag1', 'SOH_lag2']
        sd, tab = select_noise_inner_time(train_df, lag_f, cfg, cfg['SEEDS'][0])
        tab['split'] = ratio
        noise_log.extend(tab.to_dict('records'))
        print(f"  split {ratio}: train {len(train_df)}, test {int(mask.sum())}; hybrid noise sd = {sd}")
        for seed in cfg['SEEDS']:
            xgb_block(ratio, seed, train_df, test_full, mask, feature_cols, sd, cfg, rows, steps,
                      shift_rows, feat_rows, keep_preds)
        if ratio == cfg['MAIN_SPLIT'] and cfg['RUN_DL'] and TF_OK:
            first = True
            for model_name in ['LSTM', 'GRU']:
                for seed in cfg['SEEDS']:
                    print(f"  split {ratio}: {model_name} seed {seed} ...")
                    dl_block(seed, model_name, train_df, test_full, mask, feature_cols, sd, cfg, rows,
                             keep_preds, check=first)
                    first = False
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'raw_results_all_runs.csv'), index=False)
        print(f"  split {ratio} done; elapsed {(time.time() - t0) / 60:.1f} min")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, 'raw_results_all_runs.csv'), index=False)
    agg = (res.groupby(['split', 'model', 'condition'])
              .agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), RMSE_min=('RMSE', 'min'),
                   RMSE_max=('RMSE', 'max'), MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'),
                   MAPE_mean=('MAPE', 'mean'), n_seeds=('seed', 'nunique'), n=('n', 'first'))
              .reset_index())
    agg.to_csv(os.path.join(out_dir, 'summary_mean_sd_over_seeds.csv'), index=False)
    pd.DataFrame(shift_rows).to_csv(os.path.join(out_dir, 'distribution_shift_summary.csv'), index=False)
    pd.DataFrame(feat_rows).to_csv(os.path.join(out_dir, 'distribution_shift_features.csv'), index=False)
    pd.DataFrame(noise_log).to_csv(os.path.join(out_dir, 'hybrid_noise_selection.csv'), index=False)

    st = pd.DataFrame(steps)
    if len(st):
        st.to_csv(os.path.join(out_dir, 'error_vs_step_long.csv'), index=False)
        cur = st.groupby(['series', 'k'])['abs_err'].mean().reset_index()
        cur.to_csv(os.path.join(out_dir, 'error_vs_step_mean.csv'), index=False)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for s, g in cur.groupby('series'):
            ax.plot(g['k'], g['abs_err'], lw=1.2, label=s)
        ax.set_xlabel('Recursive step k (cycles)')
        ax.set_ylabel('Mean absolute error (SOH)')
        ax.set_title(f"{cfg['CELL']}: |error| vs recursive step (split {cfg['MAIN_SPLIT']})")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'fig_error_vs_step.png'), dpi=300)
        plt.close(fig)

    # cycle-level statistics as in the paper, on seed-mean predictions of the main split
    stats = {}
    for key, name in [('xgb', 'XGBoost'), ('lstm', 'LSTM'), ('gru', 'GRU')]:
        if key not in keep_preds:
            continue
        L = keep_preds[key]
        n = min(len(d['recursive']) for d in L)
        y = L[0]['true'][-n:]
        std = np.mean([d['standard'][-n:] for d in L], axis=0)
        rec = np.mean([d['recursive'][-n:] for d in L], axis=0)
        stats[f'{name}_cycle_level_wilcoxon'] = base.cycle_level_wilcoxon_lfp(y, std, rec)
        stats[f'{name}_lmm'] = base.linear_mixed_model_analysis_lfp(
            {key: {'true': y, 'standard': std, 'recursive': rec}}, model_name=name)
    if 'xgb' in keep_preds:
        L = keep_preds['xgb']
        y = L[0]['true']
        for hk in ['hybrid_frozen', 'hybrid_paper']:
            h = np.mean([d[hk] for d in L], axis=0)
            r = np.mean([d['recursive'] for d in L], axis=0)
            e_r, e_h = np.abs(y - r), np.abs(y - h)
            stats[f'XGB_recursive_vs_{hk}_cycle_level'] = base.ablation_cycle_level_wilcoxon_lfp(y, r, h)
    with open(os.path.join(out_dir, 'stat_report_revision_lfp.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, default=str, ensure_ascii=False)

    show = agg[agg['condition'].isin(['A_standard', 'B_estimated_lags', 'Cstar_recursive_true_y0',
                                      'C_recursive', 'D_lagfree'])]
    print("\nRMSE mean (SD) over seeds:")
    for _, r in show.iterrows():
        print(f"  split {r['split']}  {r['model']:<22s} {r['condition']:<26s} "
              f"{r['RMSE_mean']:.4f} ({0 if pd.isna(r['RMSE_sd']) else r['RMSE_sd']:.4f})")

    if reproduce_original:
        print("\nRe-running the ORIGINAL CH17 pipeline (unchanged) ...")
        base.main_pipeline_lfp(cfg['LFP_FILE'])
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {out_dir}")
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lfp-file')
    ap.add_argument('--out-dir')
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--skip-dl', action='store_true')
    ap.add_argument('--reproduce-original', action='store_true')
    ap.add_argument('--quick', action='store_true', help='smoke test: 1 seed, 2 epochs, 2 splits')
    a = ap.parse_args()
    cfg = dict(CONFIG)
    if a.lfp_file: cfg['LFP_FILE'] = a.lfp_file
    if a.out_dir: cfg['OUT_DIR'] = a.out_dir
    if a.seeds: cfg['SEEDS'] = a.seeds
    if a.skip_dl: cfg['RUN_DL'] = False
    if a.quick:
        cfg.update(SEEDS=[42], DL_EPOCHS=2, SPLITS=[0.6, 0.7], HYB_NOISE_GRID=[0.0, 0.03],
                   Y0_GRID=[1.0, 0.95, 'true', 'lagfree'], STEP_CURVE_MAX=50)
    main(cfg, reproduce_original=a.reproduce_original)