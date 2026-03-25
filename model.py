import os
import gc
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import lightgbm as lgb

# =========================
# 1. Load data
# =========================
import os
import glob
import pandas as pd

def find_data_dir():
    # 常见目录
    candidates = [
        "/kaggle/input/predicting-the-price-of-diamond",
        "/kaggle/input/competitions/predicting-the-price-of-diamond",
        "/kaggle/input/diamond-price-prediction",
        "/kaggle/input/competitions/diamond-price-prediction",
    ]
    for d in candidates:
        if os.path.exists(os.path.join(d, "train.csv")) and os.path.exists(os.path.join(d, "test.csv")):
            return d

    # 递归搜索
    train_files = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    test_files = glob.glob("/kaggle/input/**/test.csv", recursive=True)

    candidate_dirs = set(os.path.dirname(x) for x in train_files) & set(os.path.dirname(x) for x in test_files)
    if candidate_dirs:
        return sorted(candidate_dirs)[0]

    raise FileNotFoundError("找不到 train.csv 和 test.csv。请先把比赛数据 add 到当前 Notebook。")

DATA_DIR = find_data_dir()
print("Using DATA_DIR =", DATA_DIR)
print("Files:", os.listdir(DATA_DIR))

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

sub_path = os.path.join(DATA_DIR, "submission.csv")
if os.path.exists(sub_path):
    submit = pd.read_csv(sub_path)
else:
    submit = pd.DataFrame({"id": test["id"], "price": 0.0})

print(train.shape, test.shape, submit.shape)

TARGET = "price"
ID_COL = "id"

print("train:", train.shape)
print("test :", test.shape)
print(train.head())

# =========================
# 2. Minimal but stable feature engineering
# =========================
def safe_div(a, b):
    return a / (b + 1e-6)

def add_features(df):
    df = df.copy()

    # 保留原始类别列，先做有序映射
    if "cut" in df.columns:
        cut_map = {"Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4}
        df["cut_ord"] = df["cut"].map(cut_map)

    if "color" in df.columns:
        color_map = {"J": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D": 6}
        df["color_ord"] = df["color"].map(color_map)

    if "clarity" in df.columns:
        clarity_map = {
            "I1": 0, "SI2": 1, "SI1": 2, "VS2": 3,
            "VS1": 4, "VVS2": 5, "VVS1": 6, "IF": 7
        }
        df["clarity_ord"] = df["clarity"].map(clarity_map)

    # 简单交叉类别
    if "cut" in df.columns and "color" in df.columns:
        df["cut_color"] = df["cut"].astype(str) + "_" + df["color"].astype(str)
    if "cut" in df.columns and "clarity" in df.columns:
        df["cut_clarity"] = df["cut"].astype(str) + "_" + df["clarity"].astype(str)
    if "color" in df.columns and "clarity" in df.columns:
        df["color_clarity"] = df["color"].astype(str) + "_" + df["clarity"].astype(str)

    # 数值列清洗
    for c in ["carat", "depth", "table", "x", "y", "z"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["x", "y", "z"]:
        if c in df.columns:
            df.loc[df[c] <= 0, c] = np.nan

    # 稳定数值特征
    if "carat" in df.columns:
        df["carat2"] = df["carat"] ** 2
        df["log_carat"] = np.log1p(np.clip(df["carat"], 0, None))
        df["sqrt_carat"] = np.sqrt(np.clip(df["carat"], 0, None))

    if all(c in df.columns for c in ["x", "y", "z"]):
        df["volume"] = df["x"] * df["y"] * df["z"]
        df["volume"] = df["volume"].replace([np.inf, -np.inf], np.nan)
        df["log_volume"] = np.log1p(np.clip(df["volume"], 0, None))

        df["xyz_sum"] = df["x"] + df["y"] + df["z"]
        df["xyz_mean"] = df[["x", "y", "z"]].mean(axis=1)
        df["xyz_std"] = df[["x", "y", "z"]].std(axis=1)

        df["x_y_ratio"] = safe_div(df["x"], df["y"])
        df["x_z_ratio"] = safe_div(df["x"], df["z"])
        df["y_z_ratio"] = safe_div(df["y"], df["z"])

    if "carat" in df.columns and "volume" in df.columns:
        df["carat_per_volume"] = safe_div(df["carat"], df["volume"])

    if "depth" in df.columns and "table" in df.columns:
        df["depth_minus_table"] = df["depth"] - df["table"]
        df["depth_plus_table"] = df["depth"] + df["table"]
        df["depth_table_ratio"] = safe_div(df["depth"], df["table"])

    if all(c in df.columns for c in ["cut_ord", "color_ord", "clarity_ord"]):
        df["quality_sum"] = df["cut_ord"] + df["color_ord"] + df["clarity_ord"]

    return df

# 合并后一起做特征，保证 train/test 一致
data = pd.concat([train, test], axis=0, ignore_index=True)
data = add_features(data)

# Label encode categorical features
def encode(df):
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == 'object':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].fillna('N').astype(str))
    return df

data = encode(data)

train_data = data.iloc[:len(train)].copy()
test_data = data.iloc[len(train):].copy()

y = train_data[TARGET].copy()
X = train_data.drop(TARGET, axis=1)
X_test = test_data.drop(TARGET, axis=1)

print("Feature count:", X.shape[1])

# =========================
# 3. Small-range parameter variants around your baseline
# =========================
SEEDS = [42, 2025, 3407]

PARAMS_LIST = [
    # 你的 baseline 近邻版本
    {
        'learning_rate': 0.08925822012051833,
        'num_leaves': 15,
        'max_depth': 3,
        'min_child_samples': 52,
        'feature_fraction': 0.734916416713794,
        'bagging_fraction': 0.6725804874078269,
        'bagging_freq': 3,
        'lambda_l1': 0.0011416222074710496,
        'lambda_l2': 10.036185714981752,
        'n_estimators': 4000,
    },
    # 更平滑一点
    {
        'learning_rate': 0.05,
        'num_leaves': 15,
        'max_depth': 3,
        'min_child_samples': 35,
        'feature_fraction': 0.80,
        'bagging_fraction': 0.80,
        'bagging_freq': 1,
        'lambda_l1': 0.0,
        'lambda_l2': 4.0,
        'n_estimators': 6000,
    },
    # 更慢更稳一点
    {
        'learning_rate': 0.03,
        'num_leaves': 15,
        'max_depth': 3,
        'min_child_samples': 25,
        'feature_fraction': 0.85,
        'bagging_fraction': 0.90,
        'bagging_freq': 1,
        'lambda_l1': 0.0,
        'lambda_l2': 1.5,
        'n_estimators': 9000,
    },
]

# =========================
# 4. Greedy blend on OOF
# =========================
def greedy_blend(pred_dict, y_true, top_k=5, max_rounds=20, tol=1e-8):
    scores = {k: r2_score(y_true, v) for k, v in pred_dict.items()}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    names = [k for k, _ in ranked]

    best_name = names[0]
    current_pred = pred_dict[best_name].copy()
    current_score = r2_score(y_true, current_pred)
    weights = {best_name: 1.0}

    print(f"\n[Blend] start from {best_name}, score={current_score:.8f}")

    improved = True
    round_id = 0

    while improved and round_id < max_rounds:
        improved = False
        best_candidate = None

        for name in names:
            cand = pred_dict[name]
            for w in np.linspace(0.05, 0.95, 19):
                merged = (1 - w) * current_pred + w * cand
                score = r2_score(y_true, merged)
                if score > current_score + tol:
                    current_score = score
                    best_candidate = (name, w, merged, score)

        if best_candidate is not None:
            name, w, merged, score = best_candidate

            for k in list(weights.keys()):
                weights[k] *= (1 - w)
            weights[name] = weights.get(name, 0.0) + w

            s = sum(weights.values())
            for k in weights:
                weights[k] /= s

            current_pred = merged
            round_id += 1
            improved = True
            print(f"[Blend] round={round_id:02d}, add={name}, w={w:.2f}, score={score:.8f}")

    return weights, current_pred, current_score

# =========================
# 5. Train all models
# =========================
print("Training with 10-fold CV...")
kf = KFold(n_splits=10, shuffle=True, random_state=42)

oof_dict = {}
preds_dict = {}

model_no = 0

for seed in SEEDS:
    for p in PARAMS_LIST:
        model_no += 1
        model_name = f"lgb_{model_no}_seed{seed}_lr{p['learning_rate']}_mcs{p['min_child_samples']}"
        print("\n" + "=" * 90)
        print("Training", model_name)
        print("=" * 90)

        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'random_state': seed,
            'verbosity': -1,
            'n_jobs': -1,
            **p
        }

        oof = np.zeros(len(X))
        preds = np.zeros(len(X_test))

        for fold, (tr_idx, val_idx) in enumerate(kf.split(X), 1):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(200, verbose=False),
                    lgb.log_evaluation(0)
                ]
            )

            oof[val_idx] = model.predict(X_val, num_iteration=model.best_iteration_)
            preds += model.predict(X_test, num_iteration=model.best_iteration_) / 10

            fold_r2 = r2_score(y_val, oof[val_idx])
            print(f"{model_name} | Fold {fold}: R2 = {fold_r2:.5f}")

            del model
            gc.collect()

        full_r2 = r2_score(y, oof)
        print(f"{model_name} | FULL OOF R2 = {full_r2:.8f}")

        oof_dict[model_name] = oof
        preds_dict[model_name] = preds

# =========================
# 6. Rank base models
# =========================
base_scores = {k: r2_score(y, v) for k, v in oof_dict.items()}
base_scores = dict(sorted(base_scores.items(), key=lambda x: x[1], reverse=True))

print("\nBase model ranking:")
for k, v in base_scores.items():
    print(f"{k:40s} {v:.8f}")

# =========================
# 7. Greedy blend top models
# =========================
weights, ensemble_oof, ensemble_score = greedy_blend(
    oof_dict, y, top_k=5, max_rounds=20, tol=1e-8
)

print("\nFinal weights:")
for k, v in sorted(weights.items(), key=lambda x: x[1], reverse=True):
    print(f"{k:40s} {v:.6f}")

ensemble_test = np.zeros(len(X_test))
for name, w in weights.items():
    ensemble_test += w * preds_dict[name]

print(f"\nFinal Ensemble OOF R2 = {ensemble_score:.8f}")

# =========================
# 8. Save submission
# =========================
submit['price'] = np.clip(ensemble_test, 0, None)

print("\nSubmission sanity check:")
print(submit["price"].describe())
print("Unique predicted values:", submit["price"].nunique())

submit.to_csv('submission.csv', index=False)
print(f"\nSaved: submission.csv (Ensemble OOF R2: {ensemble_score:.8f})")
print(submit.head())
