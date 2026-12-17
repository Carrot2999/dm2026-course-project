# -*- coding: utf-8 -*-
"""任务二：图像异常检测（hazelnut / zipper）。"""
import os
import json
import time
import numpy as np

import common as C
from common import DATA, FIG, RES

from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as M

ROOT = os.path.join(DATA, "anomaly_ds", "Image_Anomaly_Detection")
CLASSES = ["hazelnut", "zipper"]
SIZE = 256
GRID = 16
SEED = 0


def collect(cls):
    d = os.path.join(ROOT, cls)
    tr_good = sorted([os.path.join(d, "train", "good", f) for f in os.listdir(os.path.join(d, "train", "good"))])
    tr_bad = sorted([os.path.join(d, "train", "bad", f) for f in os.listdir(os.path.join(d, "train", "bad"))])
    te_dir = os.path.join(d, "test")
    te = sorted([os.path.join(te_dir, f) for f in os.listdir(te_dir)])
    with open(os.path.join(ROOT, "image_anomaly_labels.json"), encoding="utf-8") as f:
        lab = json.load(f)
    y_te = [1 if lab["%s/test/%s" % (cls, os.path.basename(p))]["label"] == "bad" else 0 for p in te]
    return tr_good, tr_bad, te, np.array(y_te)


def extract(paths):
    """一次前向同时得到全局特征与 16x16 patch 特征。"""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18
    from torchvision import transforms
    torch.set_num_threads(max(1, os.cpu_count() - 1))

    model = resnet18(pretrained=True)
    model.fc = nn.Identity()
    model.eval()
    store = {}

    def h2(m, i, o):
        store["l2"] = o

    def h3(m, i, o):
        store["l3"] = o

    model.layer2.register_forward_hook(h2)
    model.layer3.register_forward_hook(h3)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    G, P = [], []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            batch = paths[i:i + 16]
            x = torch.stack([tf(C._pil_loader(p, SIZE, crop_pad=0)) for p in batch])
            g = model(x)
            p2 = nn.functional.adaptive_avg_pool2d(store["l2"], (GRID, GRID))
            p = torch.cat([p2, store["l3"]], 1)                     # B x 384 x 16 x 16
            P.append(p.permute(0, 2, 3, 1).reshape(len(batch), GRID * GRID, -1).numpy())
            G.append(g.numpy())
    return np.concatenate(G).astype(np.float32), np.concatenate(P).astype(np.float32)


def get_features(cls):
    fn = os.path.join(RES, "feat_anom_%s.npz" % cls)
    if os.path.exists(fn):
        z = np.load(fn)
        return {k: z[k] for k in z.files}
    tr_good, tr_bad, te, y_te = collect(cls)
    print("  extracting %s: %d train-good, %d train-bad, %d test" %
          (cls, len(tr_good), len(tr_bad), len(te)))
    Gg, Pg = extract(tr_good)
    Gb, Pb = extract(tr_bad)
    Gt, Pt = extract(te)
    z = dict(Gg=Gg, Pg=Pg, Gb=Gb, Pb=Pb, Gt=Gt, Pt=Pt, y_te=y_te)
    np.savez_compressed(fn, **z)
    return z


def topk_mean(s, frac=0.02):
    k = max(1, int(round(len(s) * frac)))
    return np.sort(s)[-k:].mean()


def patch_scores(Pg, Pt, dim=128):
    """PatchCore 式记忆库：对正常图像的局部特征做 kNN 距离。"""
    rng = np.random.RandomState(SEED)
    ref = []
    for i in range(len(Pg)):
        idx = rng.choice(Pg.shape[1], 32, replace=False)
        ref.append(Pg[i][idx])
    ref = np.concatenate(ref, 0)
    pca = PCA(n_components=dim, whiten=True, random_state=SEED).fit(ref)
    R = pca.transform(ref)
    nn = NearestNeighbors(n_neighbors=1).fit(R)
    maps, scores = [], []
    for i in range(len(Pt)):
        Q = pca.transform(Pt[i])
        d = nn.kneighbors(Q)[0][:, 0]
        maps.append(d.reshape(GRID, GRID))
        scores.append(topk_mean(d))
    return np.array(scores), np.array(maps)


def eval_all(y, scores):
    out = C.binary_metrics(y, scores)
    return out


def main():
    plt = C.setup_mpl()
    res = {"classes": {}, "n": {}}
    all_gt, all_sc = {}, {}
    maps_store = {}
    t0 = time.time()

    for cls in CLASSES:
        z = get_features(cls)
        Gg, Gb, Gt, y_te = z["Gg"], z["Gb"], z["Gt"], z["y_te"]
        print("\n%s: train good %d, train bad %d, test %d (pos %d)" %
              (cls, len(Gg), len(Gb), len(Gt), int(y_te.sum())))
        res["n"][cls] = {"train_good": int(len(Gg)), "train_bad": int(len(Gb)),
                         "test": int(len(Gt)), "test_pos": int(y_te.sum())}

        # 全局特征 L2 归一化，使余弦/欧氏距离可比
        f = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        Ag, Ab, At = f(Gg), f(Gb), f(Gt)

        scores = {}
        lw = LedoitWolf().fit(Ag)
        scores["Mahalanobis"] = lw.mahalanobis(At)

        knn = NearestNeighbors(n_neighbors=5).fit(Ag)
        scores["kNN (k=5)"] = knn.kneighbors(At)[0].mean(1)

        oc = OneClassSVM(kernel="rbf", gamma=1.0 / Ag.shape[1], nu=0.05).fit(Ag)
        scores["One-Class SVM"] = -oc.decision_function(At)

        pca = PCA(n_components=64, whiten=True, random_state=SEED).fit(Ag)
        rec = pca.inverse_transform(pca.transform(At))
        scores["PCA recon."] = ((At - rec) ** 2).sum(1)

        ps, pmaps = patch_scores(z["Pg"], z["Pt"])
        scores["PatchCore-lite"] = ps
        maps_store[cls] = pmaps

        # 有监督上界（仅作参考，不用于最终方法）
        Xs = np.vstack([f(Gg), f(Gb)])
        ys = np.array([0] * len(Gg) + [1] * len(Gb))
        lr = LogisticRegression(C=1.0, class_weight="balanced", random_state=SEED).fit(Xs, ys)
        scores["Supervised LR (ref.)"] = lr.predict_proba(At)[:, 1]

        table = {}
        for k, s in scores.items():
            table[k] = eval_all(y_te, s)
            # 无监督阈值：正常训练样本分数的 95 分位
            if k != "Supervised LR (ref.)":
                q = float(np.percentile(s if k in ("Mahalanobis", "kNN (k=5)", "One-Class SVM",
                                                 "PCA recon.", "PatchCore-lite") else s, 95))
            print("  %-20s AUC=%.4f AP=%.4f F1=%.4f" %
                  (k, table[k]["AUC"], table[k]["AP"], table[k]["F1"]))
        res["classes"][cls] = table
        all_gt[cls] = y_te
        for k in scores:
            all_sc.setdefault(k, {})[cls] = scores[k]

    # ---------- 宏平均
    macro = {}
    for k in all_sc:
        macro[k] = {m: float(np.mean([res["classes"][c][k][m] for c in CLASSES]))
                    for m in ["AUC", "AP", "F1", "Precision", "Recall", "Accuracy"]}
    res["macro"] = macro
    print("\n== macro average ==")
    for k, v in macro.items():
        print("  %-20s AUC=%.4f AP=%.4f F1=%.4f" % (k, v["AUC"], v["AP"], v["F1"]))
    res["runtime"] = time.time() - t0

    # ---------- 图：分数分布
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2))
    for ax, cls in zip(axes, CLASSES):
        s = all_sc["PatchCore-lite"][cls]
        y = all_gt[cls]
        bins = np.linspace(np.percentile(s, 0.5), np.percentile(s, 99.5), 40)
        ax.hist(s[y == 0], bins=bins, color="0.72", label="normal", density=True)
        ax.hist(s[y == 1], bins=bins, color="black", alpha=0.8, label="anomalous", density=True)
        ax.set_title(cls)
        ax.set_xlabel("Anomaly score"); ax.set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=6)
    fig.savefig(os.path.join(FIG, "task2_scores.png")); plt.close(fig)

    # ---------- 图：方法对比
    order = ["Mahalanobis", "kNN (k=5)", "One-Class SVM", "PCA recon.", "PatchCore-lite", "Supervised LR (ref.)"]
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    x = np.arange(len(order)); w = 0.38
    for j, cls in enumerate(CLASSES):
        ax.bar(x + (j - 0.5) * w, [res["classes"][cls][k]["AUC"] for k in order], w,
               color=["0.35", "0.75"][j], label=cls, edgecolor="k", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("AUROC")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(os.path.join(FIG, "task2_methods.png")); plt.close(fig)

    # ---------- 图：ROC
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for ax, cls in zip(axes, CLASSES):
        for k, st in zip(["Mahalanobis", "kNN (k=5)", "One-Class SVM", "PatchCore-lite"],
                         ["k:", "0.55", "k-.", "k-"]):
            fpr, tpr, _ = M.roc_curve(all_gt[cls], all_sc[k][cls])
            ax.plot(fpr, tpr, st, lw=1, label="%s (%.3f)" % (k, res["classes"][cls][k]["AUC"]))
        ax.plot([0, 1], [0, 1], color="0.85", lw=0.7, ls="--")
        ax.set_title(cls); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.savefig(os.path.join(FIG, "task2_roc.png")); plt.close(fig)

    # ---------- 图：异常热力图（每个类别取 2 个异常 + 1 个正常）
    from PIL import Image
    fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.3))
    for r, cls in enumerate(CLASSES):
        _, _, te, y_te = collect(cls)
        mp = maps_store[cls]
        sc = all_sc["PatchCore-lite"][cls]
        pos = np.where(y_te == 1)[0][:2]
        neg = np.where(y_te == 0)[0][:1]
        for j, idx in enumerate(list(pos) + list(neg)):
            img = Image.open(te[idx]).convert("RGB").resize((256, 256))
            m = mp[idx]
            m = (m - m.min()) / (m.max() - m.min() + 1e-9)
            axes[r, j].imshow(img)
            axes[r, j].imshow(np.kron(m, np.ones((16, 16))), cmap="jet", alpha=0.45)
            axes[r, j].axis("off")
            axes[r, j].set_title("%s %s (%.2f)" % (cls, "bad" if y_te[idx] else "good", sc[idx]), fontsize=6)
    fig.savefig(os.path.join(FIG, "task2_maps.png")); plt.close(fig)

    for cls in CLASSES:
        np.save(os.path.join(RES, "anom_scores_%s.npy" % cls),
                np.column_stack([all_gt[cls], all_sc["PatchCore-lite"][cls],
                                 all_sc["Mahalanobis"][cls], all_sc["kNN (k=5)"][cls]]))
    C.save_json(res, "task2_results.json")


if __name__ == "__main__":
    main()
