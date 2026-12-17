# -*- coding: utf-8 -*-
"""修正滞后重要性的方向：令 tau=1 表示窗口中最新的时刻，并重绘柱状图。"""
import json
import os
import numpy as np
import common as C
from common import RES, FIG

fn = os.path.join(RES, "task3_results.json")
d = json.load(open(fn, encoding="utf-8"))
old = np.array(d["rf_importance_by_step"], dtype=float)   # 旧：下标 0 为最早时刻
new = old[::-1]                                            # 新：tau=1 为最新时刻
d["rf_importance_by_step"] = [float(v) for v in new]
json.dump(d, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
print("importance (tau=1..12):", np.round(new, 3).tolist())
print("tau1+tau2 = %.3f" % (new[0] + new[1]))

plt = C.setup_mpl()
fig, ax = plt.subplots(figsize=(2.9, 2.2))
ax.bar(range(1, len(new) + 1), new, color="0.4")
ax.set_xlabel("Lag $\\tau$ (10 min, $\\tau=1$ is the latest)")
ax.set_ylabel("Total importance")
fig.savefig(os.path.join(FIG, "task3_lag.png"))
print("figure updated")
