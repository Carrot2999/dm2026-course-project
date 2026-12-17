# -*- coding: utf-8 -*-
"""公共工具：图像读取、深度特征提取、聚类评价指标与绘图设置。"""
import os
import json
import typing
import collections
import warnings

warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

# Python 3.7.0 的 typing 缺少 OrderedDict，torchvision 0.14 需要它
for _name in ("OrderedDict", "Literal", "TypedDict", "Final"):
    if not hasattr(typing, _name):
        setattr(typing, _name, getattr(collections, _name, object))

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

CLASS_NAMES = ["bottle", "cable", "leather", "pill", "tile", "transistor"]


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": False,
        "mathtext.fontset": "stix",
    })
    return plt


# ---------------------------------------------------------------- 特征提取
def _pil_loader(path, size=224, crop_pad=32):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s))
    im = im.resize((size + crop_pad, size + crop_pad), Image.BICUBIC)
    c = crop_pad // 2
    im = im.crop((c, c, c + size, c + size))
    return im


def deep_features(paths, size=224, batch_size=32, arch="resnet18", verbose=True):
    """用 ImageNet 预训练 ResNet 提取全局平均池化特征。"""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18, resnet34, resnet50
    from torchvision import transforms

    model = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}[arch](pretrained=True)
    model.fc = nn.Identity()
    model.eval()
    torch.set_num_threads(max(1, os.cpu_count() - 1))

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = paths[i:i + batch_size]
            x = torch.stack([tf(_pil_loader(p, size)) for p in batch])
            f = model(x).numpy()
            feats.append(f)
            if verbose and (i // batch_size) % 5 == 0:
                print("  feature batch %d/%d" % (i, len(paths)), flush=True)
    return np.concatenate(feats, 0).astype(np.float32)


def cached_features(tag, paths, **kw):
    fn = os.path.join(RES, "feat_%s.npy" % tag)
    if os.path.exists(fn):
        return np.load(fn)
    f = deep_features(paths, **kw)
    np.save(fn, f)
    return f


# ---------------------------------------------------------------- 指标
def cluster_accuracy(y_true, y_pred):
    """用匈牙利算法对簇标签做最优重排后的准确率。"""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    d = max(yt.max(), yp.max()) + 1
    w = np.zeros((d, d), dtype=np.int64)
    for a, b in zip(yt, yp):
        w[a, b] += 1
    r, c = linear_sum_assignment(-w)
    return w[r, c].sum() / float(len(yt))


def remap_labels(y_true, y_pred):
    """用匈牙利匹配把簇编号对齐到真实类编号（仅用于展示）。"""
    yt = np.asarray(y_true); yp = np.asarray(y_pred)
    d = max(yt.max(), yp.max()) + 1
    w = np.zeros((d, d), dtype=np.int64)
    for a, b in zip(yt, yp):
        w[a, b] += 1
    r, c = linear_sum_assignment(-w)
    m = {int(b): int(a) for a, b in zip(r, c)}
    return np.array([m.get(int(v), int(v)) for v in yp])


def clustering_scores(y_true, y_pred, X=None, metric="euclidean"):
    from sklearn import metrics as M
    out = {
        "ARI": float(M.adjusted_rand_score(y_true, y_pred)),
        "NMI": float(M.normalized_mutual_info_score(y_true, y_pred)),
        "ACC": float(cluster_accuracy(y_true, y_pred)),
    }
    if X is not None and len(set(y_pred)) > 1:
        try:
            out["Sil"] = float(M.silhouette_score(X, y_pred, metric=metric))
        except Exception:
            out["Sil"] = float("nan")
    return out


def binary_metrics(y_true, score, thr=None):
    """二分类/异常检测指标；thr 为空时用最佳 F1 阈值。"""
    from sklearn import metrics as M
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    auc = float(M.roc_auc_score(y_true, score))
    ap = float(M.average_precision_score(y_true, score))
    if thr is None:
        precision, recall, ths = M.precision_recall_curve(y_true, score)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        k = int(np.nanargmax(f1[:-1])) if len(ths) else 0
        thr = float(ths[k]) if len(ths) else 0.0
        best_f1 = float(f1[k])
    else:
        pred = (score >= thr).astype(int)
        best_f1 = float(M.f1_score(y_true, pred))
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = M.confusion_matrix(y_true, pred).ravel()
    return {
        "AUC": auc, "AP": ap, "F1": best_f1, "threshold": float(thr),
        "Precision": float(tp / max(tp + fp, 1)), "Recall": float(tp / max(tp + fn, 1)),
        "Accuracy": float((tp + tn) / len(y_true)), "TP": int(tp), "FP": int(fp),
        "FN": int(fn), "TN": int(tn),
    }


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def save_json(obj, name):
    fn = os.path.join(RES, name)
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    print("saved", fn)
