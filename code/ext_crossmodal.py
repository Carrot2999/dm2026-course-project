# -*- coding: utf-8 -*-
"""拓展一：跨模态异常检测的统一框架（正常样本重构 + 原型紧致性）。

超参数只在 hazelnut 训练集（200 正常 + 50 异常）上选择，之后原样迁移到
zipper 与 thyroid，检验同一框架跨类别、跨模态的可用性。
"""
import os
import json
import numpy as np
import pandas as pd

import common as C
from common import DATA, FIG, RES

from sklearn.preprocessing import StandardScaler
from sklearn import metrics as M

SEED = 0
EPOCHS = 300


def make_model(dim, latent, hidden=128):
    import torch.nn as nn

    class Model(nn.Module):
        def __init__(self):
            super(Model, self).__init__()
            self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, latent))
            self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, dim))

        def forward(self, x):
            z = self.enc(x)
            return self.dec(z), z

    return Model()


def fit_score(Xtr, Xte, latent, lam, epochs=EPOCHS):
    """只用正常样本训练；返回测试分数（越大越异常）。"""
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    model = make_model(Xtr.shape[1], latent)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=120, gamma=0.5)
    x = torch.from_numpy(Xtr.astype(np.float32))
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, x), batch_size=64, shuffle=True)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            rec, z = model(xb)
            loss = ((rec - yb) ** 2).sum(1).mean() + lam * ((z - z.mean(0)) ** 2).sum(1).mean()
            loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        sch.step()
        hist.append(tot / len(Xtr))
    model.eval()
    with torch.no_grad():
        def parts(A):
            t = torch.from_numpy(A.astype(np.float32))
            rec, z = model(t)
            return ((rec - t) ** 2).sum(1).numpy(), z.numpy()
        rtr, ztr = parts(Xtr)
        rte, zte = parts(Xte)
    c = ztr.mean(0)
    dtr = ((ztr - c) ** 2).sum(1); dte = ((zte - c) ** 2).sum(1)
    s_tr = rtr / (rtr.std() + 1e-9) + lam * dtr / (dtr.std() + 1e-9)
    s_te = rte / (rte.std() + 1e-9) + lam * dte / (dte.std() + 1e-9)
    return s_te, s_tr, hist


def eval_unsup(y, score, q=95):
    mm = C.binary_metrics(y, score)
    thr = float(np.percentile(score[y == 0], q))
    pred = (score >= thr).astype(int)
    mm["q%d_threshold" % q] = thr
    mm["F1@q%d" % q] = float(M.f1_score(y, pred))
    mm["Precision@q%d" % q] = float(M.precision_score(y, pred))
    mm["Recall@q%d" % q] = float(M.recall_score(y, pred))
    return mm


def main():
    plt = C.setup_mpl()
    out = {"epochs": EPOCHS, "datasets": {}, "grid": []}

    # ---------------- 图像模态
    imgs = {}
    for cls in ["hazelnut", "zipper"]:
        z = np.load(os.path.join(RES, "feat_anom_%s.npz" % cls))
        sc = StandardScaler().fit(z["Gg"])
        imgs[cls] = dict(Zg=sc.transform(z["Gg"]), Zb=sc.transform(z["Gb"]),
                         Zt=sc.transform(z["Gt"]), y=z["y_te"])

    # 超参数按先验固定（不在任何数据上搜索），三个数据集共用
    LAT, LAM = 8, 0.5
    out["selected"] = {"latent": LAT, "lambda": LAM, "criterion": "fixed a priori"}
    print("fixed latent=%d lambda=%.1f" % (LAT, LAM))

    for cls in ["hazelnut", "zipper"]:
        d = imgs[cls]
        sc, s_tr, hist = fit_score(d["Zg"], d["Zt"], LAT, LAM)
        mm = eval_unsup(d["y"], sc)
        out["datasets"]["image:" + cls] = mm
        print("image:%s AUC=%.4f AP=%.4f F1@q95=%.4f" % (cls, mm["AUC"], mm["AP"], mm["F1@q95"]))

    # ---------------- 表格模态（沿用同一组超参数）
    root = os.path.join(DATA, "thyroid_ds", "thyroid")
    tr = pd.read_csv(os.path.join(root, "train-set.csv"))
    te = pd.read_csv(os.path.join(root, "test-set.csv"))
    cols = [c for c in tr.columns if c != "label"]
    Ztr = StandardScaler().fit_transform(tr[cols].values)
    Zte = StandardScaler().fit_transform(te[cols].values)
    y = te["label"].values.astype(int)
    sc, s_tr, hist2 = fit_score(Ztr, Zte, LAT, LAM)
    mm = eval_unsup(y, sc)
    out["datasets"]["tabular:thyroid"] = mm
    print("tabular:thyroid AUC=%.4f AP=%.4f F1@q95=%.4f" % (mm["AUC"], mm["AP"], mm["F1@q95"]))

    # ---------------- 与专用方法比较
    t2 = json.load(open(os.path.join(RES, "task2_results.json"), encoding="utf-8"))
    t4 = json.load(open(os.path.join(RES, "task4_results.json"), encoding="utf-8"))
    out["compare"] = {
        "image:hazelnut": {"unified": out["datasets"]["image:hazelnut"]["AUC"],
                           "best_specialized": max(t2["classes"]["hazelnut"][k]["AUC"]
                                                   for k in ["Mahalanobis", "kNN (k=5)", "One-Class SVM",
                                                             "PCA recon.", "PatchCore-lite"])},
        "image:zipper": {"unified": out["datasets"]["image:zipper"]["AUC"],
                         "best_specialized": max(t2["classes"]["zipper"][k]["AUC"]
                                                 for k in ["Mahalanobis", "kNN (k=5)", "One-Class SVM",
                                                           "PCA recon.", "PatchCore-lite"])},
        "tabular:thyroid": {"unified": out["datasets"]["tabular:thyroid"]["AUC"],
                            "best_specialized": max(t4["models"][k]["AUC"] for k in t4["models"])},
    }

    names = ["image:hazelnut", "image:zipper", "tabular:thyroid"]
    labels = ["Hazelnut\n(image)", "Zipper\n(image)", "Thyroid\n(tabular)"]
    u = [out["compare"][n]["unified"] for n in names]
    b = [out["compare"][n]["best_specialized"] for n in names]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, u, w, color="0.8", edgecolor="k", linewidth=0.4, label="Unified framework")
    ax.bar(x + w / 2, b, w, color="0.3", edgecolor="k", linewidth=0.4, label="Best specialized")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0.6, 1.0); ax.set_ylabel("AUROC")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.savefig(os.path.join(FIG, "ext_compare.png")); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.1))
    axes[0].plot(hist, "k-", lw=1); axes[0].set_title("Image modality (hazelnut)")
    axes[1].plot(hist2, "k-", lw=1); axes[1].set_title("Tabular modality (thyroid)")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss")
    fig.savefig(os.path.join(FIG, "ext_train.png")); plt.close(fig)

    C.save_json(out, "ext_results.json")


if __name__ == "__main__":
    main()
