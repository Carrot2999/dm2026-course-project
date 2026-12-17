# -*- coding: utf-8 -*-
"""任务一：图像无监督聚类（6 类，每类 100 张）。"""
import os
import json
import time
import numpy as np

import common as C
from common import DATA, FIG, CLASS_NAMES

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn import metrics as M


def load_paths():
    root = os.path.join(DATA, "cluster_ds", "Cluster")
    with open(os.path.join(root, "cluster_labels.json"), encoding="utf-8") as f:
        lab = json.load(f)
    names = sorted(lab.keys())
    paths = [os.path.join(root, "dataset", n) for n in names]
    y = [CLASS_NAMES.index(lab[n]) for n in names]
    return paths, np.array(y), [lab[n] for n in names]


def norm_l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def pixel_features(paths, size=48):
    from PIL import Image
    X = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)
        X.append(np.asarray(im, dtype=np.float32).ravel() / 255.0)
    return np.array(X)


def color_features(paths, bins=12):
    """HSV 颜色直方图 + 3x3 空间网格平均颜色。"""
    from PIL import Image
    X = []
    for p in paths:
        im = Image.open(p).convert("HSV").resize((96, 96), Image.BICUBIC)
        a = np.asarray(im, dtype=np.float32)
        h = [np.histogram(a[:, :, k], bins=bins, range=(0, 256), density=True)[0] for k in range(3)]
        g = a.reshape(3, 32, 3, 32, 3).mean(axis=(1, 3)).ravel() / 255.0
        X.append(np.concatenate(h + [g]))
    return np.array(X, dtype=np.float32)


def hog_features(paths, size=128, cell=16, nbins=9):
    """自实现 HOG：梯度方向直方图 + 2x2 块 L2-Hys 归一化。"""
    from PIL import Image
    X = []
    for p in paths:
        g = np.asarray(Image.open(p).convert("L").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        gx = np.zeros_like(g); gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        mag = np.sqrt(gx ** 2 + gy ** 2)
        ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
        nc = size // cell
        hist = np.zeros((nc, nc, nbins), dtype=np.float32)
        idx = np.minimum((ang // (180.0 / nbins)).astype(int), nbins - 1)
        for i in range(nc):
            for j in range(nc):
                mm = mag[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
                ii = idx[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
                hist[i, j] = np.bincount(ii, weights=mm, minlength=nbins)
        out = []
        for i in range(nc - 1):
            for j in range(nc - 1):
                v = hist[i:i + 2, j:j + 2].ravel()
                v = v / (np.linalg.norm(v) + 1e-6)
                v = np.minimum(v, 0.2)
                out.append(v / (np.linalg.norm(v) + 1e-6))
        X.append(np.concatenate(out))
    return np.array(X, dtype=np.float32)


def project(X, whiten=False, dim=64):
    dim = min(dim, X.shape[1], X.shape[0] - 1)
    return PCA(n_components=dim, whiten=whiten, random_state=0).fit_transform(X)


def run(X, y, algo, k=6, seed=0, metric="euclidean"):
    t0 = time.time()
    if algo == "KMeans":
        yp = KMeans(n_clusters=k, n_init=30, random_state=seed).fit_predict(X)
    elif algo == "GMM":
        m = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=seed).fit(X)
        yp = m.predict(X)
    elif algo == "Ward":
        yp = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    elif algo == "Spectral":
        yp = SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=12,
                                assign_labels="kmeans", random_state=seed).fit_predict(X)
    else:
        raise ValueError(algo)
    sc = C.clustering_scores(y, yp, X, metric=metric)
    sc["time"] = time.time() - t0
    return sc, yp


def main():
    plt = C.setup_mpl()
    paths, y, names = load_paths()
    print("images:", len(paths))
    res = {"n": len(paths), "classes": CLASS_NAMES,
           "counts": {c: int((y == i).sum()) for i, c in enumerate(CLASS_NAMES)}}

    # ---------------- 特征
    print("[1/4] deep features")
    F_deep = norm_l2(C.cached_features("cluster_resnet18", paths, size=224))
    print("[2/4] pixel features")
    F_pix = pixel_features(paths)
    print("[3/4] color features")
    F_col = color_features(paths)
    print("[4/4] hog features")
    F_hog = hog_features(paths)

    feats = {
        "RawPixel(48x48)": project(StandardScaler().fit_transform(F_pix)),
        "ColorHist+HSV": project(StandardScaler().fit_transform(F_col)),
        "HOG": project(StandardScaler().fit_transform(F_hog)),
        "ResNet18-GAP": project(F_deep),
    }

    # ---------------- 不同特征 + KMeans
    print("\n== KMeans on different features ==")
    table = {}
    for name, Z in feats.items():
        metric = "cosine" if name == "ResNet18-GAP" else "euclidean"
        sc, yp = run(Z, y, "KMeans", metric=metric)
        table[name] = sc
        print("  %-16s ARI=%.4f NMI=%.4f ACC=%.4f Sil=%.4f" %
              (name, sc["ARI"], sc["NMI"], sc["ACC"], sc["Sil"]))
    res["features"] = table

    # ---------------- 深度特征 + 不同算法
    Zd = feats["ResNet18-GAP"]
    print("\n== different algorithms on ResNet18-GAP ==")
    algos, parts = {}, {}
    for algo in ["KMeans", "GMM", "Ward", "Spectral"]:
        sc, yp = run(Zd, y, algo, metric="cosine")
        algos[algo] = sc
        parts[algo] = yp
        print("  %-9s ARI=%.4f NMI=%.4f ACC=%.4f Sil=%.4f (%.1fs)" %
              (algo, sc["ARI"], sc["NMI"], sc["ACC"], sc["Sil"], sc["time"]))
    res["algorithms"] = algos

    # ---------------- 是否白化
    print("\n== whitening ablation ==")
    Zw = project(F_deep, whiten=True)
    ab = {}
    for tag, Z in [("PCA (no whitening)", Zd), ("PCA + whitening", Zw)]:
        sc, _ = run(Z, y, "KMeans", metric="cosine")
        ab[tag] = sc
        print("  %-20s ARI=%.4f ACC=%.4f" % (tag, sc["ARI"], sc["ACC"]))
    res["whitening"] = ab

    # ---------------- k 选择
    print("\n== k scan ==")
    ks, sil, ari, acc, sse = [], [], [], [], []
    for k in range(2, 13):
        m = KMeans(n_clusters=k, n_init=30, random_state=0).fit(Zd)
        ks.append(k)
        sil.append(M.silhouette_score(Zd, m.labels_, metric="cosine"))
        ari.append(M.adjusted_rand_score(y, m.labels_))
        acc.append(C.cluster_accuracy(y, m.labels_))
        sse.append(m.inertia_)
        print("  k=%2d sil=%.4f ARI=%.4f ACC=%.4f SSE=%.1f" % (k, sil[-1], ari[-1], acc[-1], sse[-1]))
    res["k_scan"] = {"k": ks, "silhouette": sil, "ARI": ari, "ACC": acc, "SSE": sse}

    # ---------------- 稳定性：重复子采样
    rng = np.random.RandomState(0)
    stab = []
    for rep in range(5):
        idx = rng.choice(len(y), int(0.6 * len(y)), replace=False)
        yp = KMeans(n_clusters=6, n_init=30, random_state=rep).fit_predict(Zd[idx])
        stab.append(float(M.adjusted_rand_score(y[idx], yp)))
    res["stability_ARI_60pct"] = stab
    print("stability ARI (60%% subsets):", ["%.3f" % v for v in stab])

    # ---------------- 图表
    print("\n== figures ==")
    from sklearn.manifold import TSNE
    E = TSNE(n_components=2, perplexity=30, learning_rate=200, n_iter=1200,
             init="pca", random_state=0).fit_transform(Zd)
    np.save(os.path.join(C.RES, "cluster_embed.npy"), E)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    mk = ["o", "s", "^", "D", "v", "P"]
    ydisp = C.remap_labels(y, parts["KMeans"])
    for c in range(6):
        m = y == c
        axes[0].scatter(E[m, 0], E[m, 1], s=5, marker=mk[c], alpha=0.8, linewidths=0,
                        label=CLASS_NAMES[c])
        m2 = ydisp == c
        axes[1].scatter(E[m2, 0], E[m2, 1], s=5, marker=mk[c], alpha=0.8, linewidths=0)
    axes[0].legend(markerscale=1.5, loc="lower left", frameon=False, fontsize=6,
                   handletextpad=0.2, borderpad=0.1)
    axes[0].set_title("(a) Ground-truth labels")
    axes[1].set_title("(b) K-Means clusters")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(os.path.join(FIG, "task1_tsne.png")); plt.close(fig)

    cm = np.zeros((6, 6), dtype=int)
    for a, b in zip(y, ydisp):
        cm[a, b] += 1
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted cluster"); ax.set_ylabel("True class")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.savefig(os.path.join(FIG, "task1_confusion.png")); plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(3.2, 2.4))
    ax1.plot(ks, sil, "o-", color="black", ms=3, lw=1, label="Silhouette (cosine)")
    ax1.set_xlabel("Number of clusters $k$")
    ax1.set_ylabel("Silhouette coefficient")
    ax2 = ax1.twinx()
    ax2.plot(ks, ari, "s--", color="0.5", ms=3, lw=1, label="ARI")
    ax2.set_ylabel("Adjusted Rand index")
    ax1.axvline(6, color="0.75", lw=0.8, ls=":")
    fig.savefig(os.path.join(FIG, "task1_kselect.png")); plt.close(fig)

    fig, axes = plt.subplots(3, 6, figsize=(6.4, 3.4))
    from PIL import Image
    for j, cname in enumerate(CLASS_NAMES):
        idx = [i for i, n in enumerate(names) if n == cname][:3]
        for i, ii in enumerate(idx):
            axes[i, j].imshow(Image.open(paths[ii]).convert("RGB").resize((128, 128)))
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(cname)
    fig.savefig(os.path.join(FIG, "task1_samples.png")); plt.close(fig)

    for name, yp in parts.items():
        np.save(os.path.join(C.RES, "cluster_pred_%s.npy" % name), yp)
    np.save(os.path.join(C.RES, "cluster_true.npy"), y)

    C.save_json(res, "task1_results.json")


if __name__ == "__main__":
    main()
