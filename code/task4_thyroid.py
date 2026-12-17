# -*- coding: utf-8 -*-
"""任务四：甲状腺疾病的无监督判断（训练集只有正常样本）。"""
import os
import time
import numpy as np
import pandas as pd

import common as C
from common import DATA, FIG, RES

from sklearn.preprocessing import StandardScaler
from sklearn.covariance import EmpiricalCovariance, MinCovDet, LedoitWolf
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn import metrics as M

SEED = 0


def load():
    root = os.path.join(DATA, "thyroid_ds", "thyroid")
    tr = pd.read_csv(os.path.join(root, "train-set.csv"))
    te = pd.read_csv(os.path.join(root, "test-set.csv"))
    cols = [c for c in tr.columns if c != "label"]
    return tr[cols].values.astype(np.float64), te[cols].values.astype(np.float64), \
        te["label"].values.astype(int), cols


def gauss_scores(Xtr, Xte, cov="full"):
    if cov == "full":
        m = EmpiricalCovariance().fit(Xtr)
    elif cov == "lw":
        m = LedoitWolf().fit(Xtr)
    else:
        m = MinCovDet(random_state=SEED).fit(Xtr)
    return m.mahalanobis(Xte)          # 马氏距离越大越异常


def ae_scores(Xtr, Xte, epochs=300):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    d = Xtr.shape[1]

    class AE(nn.Module):
        def __init__(self):
            super(AE, self).__init__()
            self.enc = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, 4), nn.Tanh())
            self.dec = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, d))

        def forward(self, x):
            return self.dec(self.enc(x))

    model = AE()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=100, gamma=0.5)
    x = torch.from_numpy(Xtr.astype(np.float32))
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, x), batch_size=128, shuffle=True)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = ((model(xb) - yb) ** 2).mean()
            loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        sch.step()
        hist.append(tot / len(x))
    model.eval()
    with torch.no_grad():
        def rec(A):
            t = torch.from_numpy(A.astype(np.float32))
            return ((model(t) - t) ** 2).sum(1).numpy()
        return rec(Xte), hist


def main():
    plt = C.setup_mpl()
    Xtr, Xte, yte, cols = load()
    print("train", Xtr.shape, "test", Xte.shape, "pos", int(yte.sum()))
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    res = {"n_train": len(Xtr), "n_test": len(Xte), "n_pos": int(yte.sum()),
           "features": cols, "pos_rate": float(yte.mean())}

    # ---------- 数据特点：各特征在正常/患病上的差异
    d = {}
    for i, c in enumerate(cols):
        a, b = Ztr[:, i], Zte[yte == 1, i]
        d[c] = {"train_mean": float(Ztr[:, i].mean()), "train_std": float(Ztr[:, i].std()),
                "test_pos_mean": float(b.mean()), "test_neg_mean": float(Zte[yte == 0, i].mean()),
                "cohen_d": float((b.mean() - Ztr[:, i].mean()) / (Ztr[:, i].std() + 1e-12))}
    res["feature_stats"] = d

    preds = {}
    t0 = time.time()
    preds["Gaussian (MLE)"] = gauss_scores(Ztr, Zte, "full")
    preds["Gaussian (Ledoit-Wolf)"] = gauss_scores(Ztr, Zte, "lw")
    preds["Gaussian (MCD)"] = gauss_scores(Ztr, Zte, "mcd")

    knn = NearestNeighbors(n_neighbors=5).fit(Ztr)
    preds["kNN distance"] = knn.kneighbors(Zte)[0].mean(1)

    ocsvm = OneClassSVM(kernel="rbf", gamma=1.0 / Ztr.shape[1], nu=0.05).fit(Ztr)
    preds["One-Class SVM"] = -ocsvm.decision_function(Zte)

    lof = LocalOutlierFactor(n_neighbors=20).fit(np.vstack([Ztr, Zte]))
    preds["LOF"] = -lof.negative_outlier_factor_[len(Ztr):]

    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=SEED).fit(Ztr)
    preds["Isolation Forest"] = -iso.decision_function(Zte)

    pca = PCA(n_components=4, random_state=SEED).fit(Ztr)
    rec = pca.inverse_transform(pca.transform(Zte))
    preds["PCA reconstruction"] = ((Zte - rec) ** 2).sum(1)

    ae, hist = ae_scores(Ztr, Zte)
    preds["Autoencoder"] = ae
    print("all models fitted in %.1fs" % (time.time() - t0))

    # ---------- 评估
    def tpr_at_fpr(y, s, fpr):
        f, t, th = M.roc_curve(y, s)
        i = np.searchsorted(f, fpr, side="left")
        i = min(i, len(t) - 1)
        return float(t[i])

    table = {}
    for k, s in preds.items():
        mm = C.binary_metrics(yte, s)
        mm["TPR@FPR5"] = tpr_at_fpr(yte, s, 0.05)
        mm["TPR@FPR10"] = tpr_at_fpr(yte, s, 0.10)
        # 无监督阈值：训练正常样本分数的 95 分位
        thr95 = float(np.percentile(
            (s if k in ("kNN distance", "Autoencoder", "PCA reconstruction", "LOF") else s), 95))
        table[k] = mm
        print("  %-24s AUC=%.4f AP=%.4f F1=%.4f TPR5=%.3f" %
              (k, mm["AUC"], mm["AP"], mm["F1"], mm["TPR@FPR5"]))
    res["models"] = table

    # 训练集内分数（用于无监督阈值）
    in_scores = {}
    in_scores["Gaussian (Ledoit-Wolf)"] = LedoitWolf().fit(Ztr).mahalanobis(Ztr)
    in_scores["kNN distance"] = NearestNeighbors(n_neighbors=5).fit(Ztr).kneighbors(Ztr)[0].mean(1)
    in_scores["Autoencoder"] = None
    res["train_score_q95"] = {}
    for k in ["Gaussian (Ledoit-Wolf)", "kNN distance"]:
        q = float(np.percentile(in_scores[k], 95))
        res["train_score_q95"][k] = q
        pred = (preds[k] >= q).astype(int)
        res["models"][k]["q95_threshold"] = q
        res["models"][k]["F1@q95"] = float(M.f1_score(yte, pred))
        res["models"][k]["Precision@q95"] = float(M.precision_score(yte, pred))
        res["models"][k]["Recall@q95"] = float(M.recall_score(yte, pred))

    best = max(table, key=lambda k: table[k]["AUC"])
    res["best"] = best
    print("best:", best, table[best]["AUC"])
    np.save(os.path.join(RES, "thyroid_scores.npy"), np.column_stack([yte, preds[best]]))
    np.save(os.path.join(RES, "thyroid_ae_hist.npy"), np.array(hist))

    # ---------- 图：PCA 散点
    p2 = PCA(n_components=2, random_state=SEED).fit(Ztr)
    E = p2.transform(Zte)
    fig, ax = plt.subplots(figsize=(2.8, 2.4))
    ax.scatter(E[yte == 0, 0], E[yte == 0, 1], s=3, c="0.65", label="normal (test)", linewidths=0)
    ax.scatter(E[yte == 1, 0], E[yte == 1, 1], s=8, c="black", marker="^", label="disease (test)")
    ax.set_xlabel("PC 1 (%.1f%%)" % (p2.explained_variance_ratio_[0] * 100))
    ax.set_ylabel("PC 2 (%.1f%%)" % (p2.explained_variance_ratio_[1] * 100))
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(os.path.join(FIG, "task4_pca.png")); plt.close(fig)

    # ---------- 图：分数分布
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.2))
    for ax, k in zip(axes, ["Gaussian (Ledoit-Wolf)", best]):
        s = preds[k]
        lo, hi = np.percentile(s, 0.5), np.percentile(s, 99.5)
        bins = np.linspace(lo, hi, 50)
        ax.hist(s[yte == 0], bins=bins, color="0.7", label="normal", density=True)
        ax.hist(s[yte == 1], bins=bins, color="black", alpha=0.75, label="disease", density=True)
        ax.set_xlabel("Anomaly score"); ax.set_ylabel("Density")
        ax.set_title(k)
    axes[0].legend(frameon=False)
    fig.savefig(os.path.join(FIG, "task4_scores.png")); plt.close(fig)

    # ---------- 图：ROC
    fig, ax = plt.subplots(figsize=(2.8, 2.5))
    for k, style in zip(["Gaussian (Ledoit-Wolf)", "kNN distance", "One-Class SVM", "Autoencoder", "Isolation Forest"],
                        ["k-", "0.45", "0.6", "k--", "k:"]):
        f, t, _ = M.roc_curve(yte, preds[k])
        ax.plot(f, t, style, lw=1, label="%s (%.3f)" % (k, table[k]["AUC"]))
    ax.plot([0, 1], [0, 1], color="0.8", lw=0.7, ls="--")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.savefig(os.path.join(FIG, "task4_roc.png")); plt.close(fig)

    # ---------- 图：特征标准化差异
    order = sorted(cols, key=lambda c: -abs(d[c]["cohen_d"]))
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.barh(range(len(order)), [d[c]["cohen_d"] for c in order], color="0.4", height=0.6)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    ax.invert_yaxis(); ax.set_xlabel("Standardized mean difference (Cohen's $d$)")
    ax.axvline(0, color="k", lw=0.6)
    fig.savefig(os.path.join(FIG, "task4_featdiff.png")); plt.close(fig)

    C.save_json(res, "task4_results.json")


if __name__ == "__main__":
    main()
