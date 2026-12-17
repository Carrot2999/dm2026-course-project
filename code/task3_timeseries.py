# -*- coding: utf-8 -*-
"""任务三：气象时间序列预测（用过去 12 个时间点预测下一时刻 CO2）。"""
import os
import time
import numpy as np
import pandas as pd

import common as C
from common import DATA, FIG, RES

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn import metrics as M

L = 12          # 输入窗口：过去 2 小时
SENT = -9999.0


def load_clean():
    fn = os.path.join(DATA, "weather.csv")
    df = pd.read_csv(fn)
    df["date"] = pd.to_datetime(df["date"], format="%Y/%m/%d %H:%M")
    df = df.drop_duplicates(subset="date").sort_values("date").set_index("date")
    df = df.replace(SENT, np.nan)
    full = pd.date_range(df.index.min(), df.index.max(), freq="10min")
    df = df.reindex(full)
    df = df.interpolate(method="time").ffill().bfill()
    n_missing = int(df.isna().sum().sum())
    return df, n_missing


def make_windows(A, y, L):
    n = len(A) - L
    X = np.empty((n, L, A.shape[1]), dtype=np.float32)
    for i in range(n):
        X[i] = A[i:i + L]
    return X, y[L:]


def report(y_true, y_pred, name):
    rmse = float(np.sqrt(M.mean_squared_error(y_true, y_pred)))
    mae = float(M.mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    r2 = float(M.r2_score(y_true, y_pred))
    print("  %-22s RMSE=%.4f MAE=%.4f MAPE=%.3f%% R2=%.5f" % (name, rmse, mae, mape, r2))
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


def torch_models(Xtr, ytr, Xva, yva, Xte, yte, arch="LSTM", epochs=30):
    """LSTM 与一维卷积两种序列模型。"""
    import torch
    import torch.nn as nn
    torch.set_num_threads(max(1, os.cpu_count() - 1))

    class LSTMNet(nn.Module):
        def __init__(self, d, h=64):
            super(LSTMNet, self).__init__()
            self.lstm = nn.LSTM(d, h, num_layers=1, batch_first=True)
            self.fc = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.fc(o[:, -1]).squeeze(-1)

    class CNNNet(nn.Module):
        def __init__(self, d, c=64):
            super(CNNNet, self).__init__()
            self.net = nn.Sequential(
                nn.Conv1d(d, c, 3, padding=1), nn.ReLU(),
                nn.Conv1d(c, c, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                nn.Linear(c, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            return self.net(x.transpose(1, 2)).squeeze(-1)

    out = {}
    models = [("LSTM", LSTMNet(Xtr.shape[2]))] if arch == "LSTM" else [("1D-CNN", CNNNet(Xtr.shape[2]))]
    for name, model in models:
        t0 = time.time()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=12, gamma=0.5)
        lossf = nn.MSELoss()
        tr = torch.utils.data.TensorDataset(torch.from_numpy(Xtr),
                                            torch.from_numpy(np.asarray(ytr, dtype=np.float32)))
        dl = torch.utils.data.DataLoader(tr, batch_size=256, shuffle=True)
        xva = torch.from_numpy(Xva)
        yva_t = torch.from_numpy(np.asarray(yva, dtype=np.float32))
        hist, best, best_state = [], 1e9, None
        for ep in range(epochs):
            model.train()
            tot = 0.0
            for xb, yb in dl:
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot += loss.item() * len(xb)
            sch.step()
            model.eval()
            with torch.no_grad():
                v = float(np.sqrt(lossf(model(xva), yva_t).item()))
            hist.append(v)
            if v < best:
                best = v
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(Xte)).numpy().astype(np.float64)
        out[name] = {"pred": pred, "hist": hist, "best_val": best, "time": time.time() - t0}
        print("  %-22s trained %d epochs, best val RMSE=%.4f (%.1fs)" % (name, epochs, best, time.time() - t0))
    return out


def main():
    plt = C.setup_mpl()
    df, n_missing = load_clean()
    cols = list(df.columns)
    A = df.values.astype(np.float32)
    target = cols.index("CO2 (ppm)")
    print("cleaned shape:", A.shape, "columns:", len(cols), "missing:", n_missing)
    print("time span:", df.index.min(), "->", df.index.max())

    y_raw = A[:, target].astype(np.float64)
    F_raw = A.copy()

    # ---- 时间特征（可选）：日内周期
    tod = (df.index.hour * 60 + df.index.minute).values / 1440.0
    sin_t, cos_t = np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)

    # ---- 切分（时间顺序 7:1.5:1.5）
    n = len(A)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.15)
    idx_tr = np.arange(0, n_tr)
    idx_va = np.arange(n_tr, n_tr + n_va)
    idx_te = np.arange(n_tr + n_va, n)

    # ---- 标准化：只用训练段拟合
    sx = StandardScaler().fit(F_raw[idx_tr])
    sy = StandardScaler().fit(y_raw[idx_tr].reshape(-1, 1))
    Fz = sx.transform(F_raw)
    yz = sy.transform(y_raw.reshape(-1, 1)).ravel()

    def build(extra=False):
        FF = Fz if not extra else np.column_stack([Fz, sin_t, cos_t])
        X, y = make_windows(FF, yz, L)
        yr = make_windows(FF, y_raw, L)[1]
        lagz = yz[L - 1:-1]
        # 窗口 i 覆盖原始下标 i..i+L-1，目标为 i+L
        off = L
        tr = np.arange(0, n_tr - off)
        va = np.arange(n_tr - off, n_tr + n_va - off)
        te = np.arange(n_tr + n_va - off, n - off)
        return X[tr], y[tr], X[va], y[va], X[te], y[te], yr[te], lagz[tr], lagz[va], lagz[te]

    Xtr, ytr, Xva, yva, Xte, yte, yte_raw, lagz_tr, lagz_va, lagz_te = build()
    print("windows: train %d, val %d, test %d, dim %d" %
          (Xtr.shape[0], Xva.shape[0], Xte.shape[0], Xtr.shape[2]))
    Xtr2, Xva2, Xte2 = Xtr.reshape(len(Xtr), -1), Xva.reshape(len(Xva), -1), Xte.reshape(len(Xte), -1)

    res = {
        "n_raw": int(len(df)), "n_features": len(cols), "L": L,
        "split": {"train": int(n_tr), "val": int(n_va), "test": int(n - n_tr - n_va)},
        "train_range": [str(df.index[0]), str(df.index[n_tr - 1])],
        "test_range": [str(df.index[n_tr + n_va]), str(df.index[-1])],
    }
    preds = {}

    # ---- 1 持续性基线
    persist = yte_raw - (F_raw[n_tr + n_va - 1:n - 1, target].astype(np.float64) -
                         F_raw[n_tr + n_va:n, target].astype(np.float64))
    last = F_raw[np.arange(n_tr + n_va - 1, n - 1), target].astype(np.float64)
    res["model"] = {}
    res["model"]["Persistence"] = report(yte_raw, last, "Persistence")

    # ---- 2 岭回归
    t0 = time.time()
    ridge = Ridge(alpha=1.0).fit(Xtr2, ytr)
    p = sy.inverse_transform(ridge.predict(Xte2).reshape(-1, 1)).ravel()
    res["model"]["Ridge"] = report(yte_raw, p, "Ridge")
    res["model"]["Ridge"]["time"] = time.time() - t0
    preds["Ridge"] = p

    # ---- 3 随机森林
    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=300, max_features=0.4, min_samples_leaf=2,
                               n_jobs=-1, random_state=0).fit(Xtr2, ytr)
    p = sy.inverse_transform(rf.predict(Xte2).reshape(-1, 1)).ravel()
    res["model"]["RandomForest"] = report(yte_raw, p, "RandomForest")
    res["model"]["RandomForest"]["time"] = time.time() - t0
    preds["RandomForest"] = p

    # ---- 3b 随机森林（预测 CO2 增量，缓解树模型无法外推的问题）
    t0 = time.time()
    rfd = RandomForestRegressor(n_estimators=300, max_features=0.4, min_samples_leaf=2,
                                n_jobs=-1, random_state=0).fit(Xtr2, ytr - lagz_tr)
    p = sy.inverse_transform((rfd.predict(Xte2) + lagz_te).reshape(-1, 1)).ravel()
    res["model"]["RF (dCO2)"] = report(yte_raw, p, "RF (delta CO2)")
    res["model"]["RF (dCO2)"]["time"] = time.time() - t0
    preds["RF (dCO2)"] = p

    # ---- 4 梯度提升树
    t0 = time.time()
    gb = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                   subsample=0.8, random_state=0).fit(Xtr2, ytr)
    p = sy.inverse_transform(gb.predict(Xte2).reshape(-1, 1)).ravel()
    res["model"]["GBDT"] = report(yte_raw, p, "GBDT")
    res["model"]["GBDT"]["time"] = time.time() - t0
    preds["GBDT"] = p

    # ---- 4b GBDT（增量目标）
    t0 = time.time()
    gbd = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                    subsample=0.8, random_state=0).fit(Xtr2, ytr - lagz_tr)
    p = sy.inverse_transform((gbd.predict(Xte2) + lagz_te).reshape(-1, 1)).ravel()
    res["model"]["GBDT (dCO2)"] = report(yte_raw, p, "GBDT (delta CO2)")
    res["model"]["GBDT (dCO2)"]["time"] = time.time() - t0
    preds["GBDT (dCO2)"] = p

    # ---- 5 MLP
    t0 = time.time()
    mlp = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3,
                       learning_rate_init=1e-3, batch_size=256, max_iter=60,
                       early_stopping=True, random_state=0)
    mlp.fit(Xtr2, ytr)
    p = sy.inverse_transform(mlp.predict(Xte2).reshape(-1, 1)).ravel()
    res["model"]["MLP"] = report(yte_raw, p, "MLP")
    res["model"]["MLP"]["time"] = time.time() - t0
    preds["MLP"] = p

    # ---- 6 SVR（核方法在样本多时较慢，训练段随机取 6000 个窗口）
    t0 = time.time()
    rng = np.random.RandomState(0)
    sub = rng.choice(len(Xtr2), min(6000, len(Xtr2)), replace=False)
    svr = SVR(C=10.0, epsilon=1e-3, gamma=1.0 / Xtr2.shape[1], cache_size=600).fit(Xtr2[sub], ytr[sub])
    p = sy.inverse_transform(svr.predict(Xte2).reshape(-1, 1)).ravel()
    res["model"]["SVR"] = report(yte_raw, p, "SVR")
    res["model"]["SVR"]["time"] = time.time() - t0
    res["model"]["SVR"]["n_fit"] = int(len(sub))
    preds["SVR"] = p

    # ---- 7 深度序列模型（绝对浓度与增量两种目标）
    curves = {}
    for arch in ["LSTM", "1D-CNN"]:
        for tag, dy_tr, dy_va, dy_te, base in [
                (arch, ytr, yva, yte, None),
                (arch + " (dCO2)", ytr - lagz_tr, yva - lagz_va, yte - lagz_te, lagz_te)]:
            tm = torch_models(Xtr, dy_tr, Xva, dy_va, Xte, dy_te, arch=arch)[arch]
            z = tm["pred"] if base is None else tm["pred"] + base
            p = sy.inverse_transform(z.reshape(-1, 1)).ravel()
            res["model"][tag] = report(yte_raw, p, tag)
            res["model"][tag]["epochs"] = len(tm["hist"])
            res["model"][tag]["curve"] = tm["hist"]
            res["model"][tag]["time"] = tm["time"]
            if base is None:
                curves[arch] = tm["hist"]
            preds[tag] = p
    tmath = {"LSTM": {"hist": curves.get("LSTM", [])},
             "1D-CNN": {"hist": curves.get("1D-CNN", [])}}

    best = min([k for k in res["model"] if k != "Persistence"],
               key=lambda k: res["model"][k]["RMSE"])
    res["best"] = best
    np.save(os.path.join(RES, "weather_y_true.npy"), yte_raw)
    for k, v in preds.items():
        tag = "".join(ch for ch in k if ch.isalnum())
        np.save(os.path.join(RES, "weather_pred_%s.npy" % tag), v)
    print("\nbest model:", best)

    # ---- 图：预测曲线
    m = 500
    fig, ax = plt.subplots(figsize=(6.9, 2.3))
    ax.plot(yte_raw[:m], color="black", lw=1.0, label="Observed")
    ax.plot(preds[best][:m], color="0.35", lw=0.9, ls="--", label="Predicted (%s)" % best)
    ax.plot(last[:m], color="0.65", lw=0.7, ls=":", label="Persistence")
    ax.set_xlabel("Test time step (10 min)"); ax.set_ylabel("CO$_2$ (ppm)")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.savefig(os.path.join(FIG, "task3_curve.png")); plt.close(fig)

    # ---- 图：散点
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.scatter(yte_raw, preds[best], s=2, c="0.25", alpha=0.5, linewidths=0)
    lo, hi = yte_raw.min(), yte_raw.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel("Observed CO$_2$ (ppm)"); ax.set_ylabel("Predicted CO$_2$ (ppm)")
    ax.set_title("%s: RMSE=%.3f" % (best, res["model"][best]["RMSE"]))
    fig.savefig(os.path.join(FIG, "task3_scatter.png")); plt.close(fig)

    # ---- 图：模型对比
    names = [k for k in res["model"] if k != "Persistence"]
    rmse = [res["model"][k]["RMSE"] for k in names]
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    ax.barh(range(len(names)), rmse, color=["0.35" if k != best else "black" for k in names], height=0.6)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.invert_yaxis(); ax.set_xlabel("Test RMSE (ppm)")
    for i, v in enumerate(rmse):
        ax.text(v * 1.01, i, "%.3f" % v, va="center", fontsize=6)
    ax.set_xlim(0, max(rmse) * 1.15)
    fig.savefig(os.path.join(FIG, "task3_models.png")); plt.close(fig)

    # ---- 图：误差分布 + 残差随 CO2 水平
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2))
    err = preds[best] - yte_raw
    axes[0].hist(err, bins=60, color="0.4")
    axes[0].set_xlabel("Prediction error (ppm)"); axes[0].set_ylabel("Count")
    axes[0].set_title("(a) Error distribution")
    axes[1].scatter(yte_raw, err, s=2, c="0.3", alpha=0.4, linewidths=0)
    axes[1].axhline(0, color="k", lw=0.8, ls="--")
    axes[1].set_xlabel("Observed CO$_2$ (ppm)"); axes[1].set_ylabel("Error (ppm)")
    axes[1].set_title("(b) Residuals vs. level")
    fig.savefig(os.path.join(FIG, "task3_error.png")); plt.close(fig)

    # ---- 图：训练曲线
    fig, ax = plt.subplots(figsize=(2.8, 2.2))
    ax.plot(range(1, len(tmath["LSTM"]["hist"]) + 1), tmath["LSTM"]["hist"], "k-", lw=1, label="LSTM")
    ax.plot(range(1, len(tmath["1D-CNN"]["hist"]) + 1), tmath["1D-CNN"]["hist"], "0.5", lw=1, ls="--", label="1D-CNN")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation RMSE (normalized)")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(FIG, "task3_traincurve.png")); plt.close(fig)

    # ---- 特征重要性（RF，按时间步聚合）
    imp = rf.feature_importances_.reshape(L, len(cols))
    by_step = imp.sum(axis=1)
    by_col = imp.sum(axis=0)
    res["rf_importance_by_step"] = [float(v) for v in by_step]
    res["rf_importance_top"] = sorted([(cols[i], float(by_col[i])) for i in range(len(cols))],
                                      key=lambda t: -t[1])[:8]
    fig, ax = plt.subplots(figsize=(2.9, 2.2))
    ax.bar(range(1, L + 1), by_step, color="0.4")
    ax.set_xlabel("Lag $\\tau$ (10 min)"); ax.set_ylabel("Total importance")
    fig.savefig(os.path.join(FIG, "task3_lag.png")); plt.close(fig)

    C.save_json(res, "task3_results.json")


if __name__ == "__main__":
    main()

