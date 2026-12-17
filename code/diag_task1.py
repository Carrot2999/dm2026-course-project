# -*- coding: utf-8 -*-
"""任务一诊断：比较不同的降维/归一化流程。"""
import numpy as np
import common as C
from task1_cluster import load_paths, norm_l2
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn import metrics as M

paths, y, names = load_paths()
F = norm_l2(C.cached_features("cluster_resnet18", paths, size=224))
print("F", F.shape)


def ev(name, X, algo, metric="euclidean"):
    try:
        if algo == "KMeans":
            yp = KMeans(n_clusters=6, n_init=30, random_state=0).fit_predict(X)
        elif algo == "Ward":
            yp = AgglomerativeClustering(n_clusters=6, linkage="ward").fit_predict(X)
        else:
            yp = GaussianMixture(n_components=6, covariance_type="full", n_init=5, random_state=0).fit_predict(X)
        sil = M.silhouette_score(X, yp, metric=metric)
        print("  %-24s %-7s ARI=%.4f NMI=%.4f ACC=%.4f Sil=%.3f" %
              (name, algo, M.adjusted_rand_score(y, yp), M.normalized_mutual_info_score(y, yp),
               C.cluster_accuracy(y, yp), sil))
    except Exception as e:
        print("  %-24s %-7s FAILED %s" % (name, algo, e))


print("== raw L2 deep ==")
for a in ["KMeans", "Ward"]:
    ev("L2-deep (512)", F, a, "cosine")

P64 = PCA(n_components=64, whiten=False, random_state=0).fit_transform(F)
P128 = PCA(n_components=128, whiten=False, random_state=0).fit_transform(F)
print("== PCA no whiten ==")
ev("PCA64", P64, "KMeans"); ev("PCA64", P64, "Ward"); ev("PCA64", P64, "GMM")
ev("PCA128", P128, "KMeans"); ev("PCA128", P128, "Ward"); ev("PCA128", P128, "GMM")

print("== PCA whiten (对照) ==")
for d in [64, 96]:
    P = PCA(n_components=d, whiten=True, random_state=0).fit_transform(F)
    ev("PCA%d-whiten" % d, P, "KMeans"); ev("PCA%d-whiten" % d, P, "Ward")

print("== 子采样稳定性 (60%) ==")
rng = np.random.RandomState(0)
for rep in range(3):
    idx = rng.choice(len(y), int(0.6 * len(y)), replace=False)
    yp = KMeans(n_clusters=6, n_init=30, random_state=0).fit_predict(F[idx])
    print("   rep%d ARI=%.4f" % (rep, M.adjusted_rand_score(y[idx], yp)))
