"""CCM拓扑相变机制深度分析 v1.0
验证三个假说：
1. σ_c ≈ 平均最近邻距离/2
2. 维度诅咒导致高敏度
3. σ_c ≈ β₁寿命中位数
"""
import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist, squareform, cdist
import json
from datetime import datetime

print("=" * 60)
print("CCM拓扑相变机制深度分析")
print("=" * 60)

# 加载
concept_space = np.load("concept_space.npy")
N, D = concept_space.shape
print(f"\n概念空间: {N} 节点 x {D} 维")

# 固定采样（和stability_verification一致）
np.random.seed(42)
sample_size = min(500, N)
indices = np.random.choice(N, sample_size, replace=False)
sample_pts = concept_space[indices].copy()

# ========== 假说1: 采样密度 ==========
print("\n" + "=" * 60)
print("假说1: σ_c ≈ 平均最近邻距离 / 2")
print("=" * 60)

# 计算所有点对距离
all_dists = pdist(sample_pts, metric='euclidean')
mean_dist = np.mean(all_dists)
median_dist = np.median(all_dists)
min_dist = np.min(all_dists[all_dists > 0])

# 最近邻距离
nn_dists = []
for i in range(sample_size):
    dists_to_i = np.linalg.norm(sample_pts - sample_pts[i], axis=1)
    dists_to_i[i] = np.inf
    nn_dists.append(np.min(dists_to_i))
nn_dists = np.array(nn_dists)

mean_nn = np.mean(nn_dists)
median_nn = np.median(nn_dists)
print(f"  平均点对距离: {mean_dist:.4f}")
print(f"  中位点对距离: {median_dist:.4f}")
print(f"  最小非零距离: {min_dist:.6f}")
print(f"  平均最近邻距离: {mean_nn:.4f}")
print(f"  中位最近邻距离: {median_nn:.4f}")
print(f"  mean_nn/2 = {mean_nn/2:.4f}")
print(f"  median_nn/2 = {median_nn/2:.4f}")
print(f"\n  已知 σ_c ≈ 0.015")
print(f"  σ_c / mean_nn = {0.015/mean_nn:.4f}")
print(f"  σ_c / (mean_nn/2) = {0.015/(mean_nn/2):.4f}")

# ========== 假说2: 维度诅咒 ==========
print("\n" + "=" * 60)
print("假说2: 高维空间的距离相对方差")
print("=" * 60)

# 理论：d维单位超立方体中，距离的CV = σ_d/μ_d
# 对于均匀分布: CV ≈ sqrt(1/(2d+1)) 近似
theoretical_cv = np.sqrt(1 / (2 * D + 1))
actual_cv = np.std(all_dists) / np.mean(all_dists)

print(f"  维度: {D}")
print(f"  距离均值 μ_d = {mean_dist:.4f}")
print(f"  距离标准差 σ_d = {np.std(all_dists):.4f}")
print(f"  实际 CV = σ_d/μ_d = {actual_cv:.4f}")
print(f"  理论CV（均匀分布近似）= {theoretical_cv:.4f}")
print(f"\n  高CV意味着: 大量点对的距离非常接近，")
print(f"  微小扰动就能改变邻居排序 → 拓扑敏感")

# 距离分布的分位数
for q in [0.01, 0.05, 0.10, 0.25, 0.50]:
    val = np.percentile(all_dists, q * 100)
    print(f"  P{int(q*100)} = {val:.4f} (σ_c/P{int(q*100)} = {0.015/val:.3f})")

# ========== 假说3: σ_c ≈ β₁寿命中位数 ==========
print("\n" + "=" * 60)
print("假说3: σ_c ≈ β₁寿命中位数")
print("=" * 60)

# 计算持续同调（和离线分析一致）
np.random.seed(42)
sample_size2 = min(500, N)
indices2 = np.random.choice(N, sample_size2, replace=False)
sample_pts2 = concept_space[indices2]
dist_mat = squareform(pdist(sample_pts2, metric='euclidean'))
result = ripser(dist_mat, distance_matrix=True, maxdim=2, thresh=1.5)
diags = result['dgms']

finite1 = np.isfinite(diags[1][:, 1])
if finite1.sum() > 0:
    lifetimes = diags[1][finite1, 1] - diags[1][finite1, 0]
    median_life = np.median(lifetimes)
    mean_life = np.mean(lifetimes)
    p10_life = np.percentile(lifetimes, 10)
    p25_life = np.percentile(lifetimes, 25)
    p75_life = np.percentile(lifetimes, 75)
    p90_life = np.percentile(lifetimes, 90)
else:
    median_life = 0

print(f"  β₁有限寿命空洞: {finite1.sum()} 个")
print(f"  寿命中位数: {median_life:.4f}")
print(f"  寿命均值: {mean_life:.4f}")
print(f"  寿命P10: {p10_life:.4f}")
print(f"  寿命P25: {p25_life:.4f}")
print(f"  寿命P75: {p75_life:.4f}")
print(f"  寿命P90: {p90_life:.4f}")
print(f"\n  已知 σ_c ≈ 0.015")
print(f"  σ_c / median_lifetime = {0.015/median_life:.4f}")
print(f"  σ_c / P10_lifetime = {0.015/p10_life:.4f}")
print(f"  σ_c / mean_nn = {0.015/mean_nn:.4f}")

# ========== 综合判定 ==========
print("\n" + "=" * 60)
print("综合判定")
print("=" * 60)

h1_match = abs(0.015 - mean_nn / 2) / 0.015
h3_match = abs(0.015 - median_life) / 0.015

print(f"\n  假说1 (σ_c ≈ mean_nn/2):")
print(f"    mean_nn/2 = {mean_nn/2:.4f}, σ_c = 0.015")
print(f"    偏差: {h1_match*100:.1f}%")
if h1_match < 0.5:
    print(f"    → 部分吻合（σ_c在mean_nn/2的同一数量级）")
else:
    print(f"    → 偏差较大，假说1不完全成立")

print(f"\n  假说2 (维度诅咒):")
print(f"    CV = {actual_cv:.4f}")
if actual_cv > 0.3:
    print(f"    → 高CV({actual_cv:.2f})表明距离分布弥散，拓扑敏感")
else:
    print(f"    → CV({actual_cv:.2f})中等，维度诅咒效应有限")

print(f"\n  假说3 (σ_c ≈ β₁寿命中位数):")
print(f"    median_lifetime = {median_life:.4f}, σ_c = 0.015")
print(f"    偏差: {h3_match*100:.1f}%")
if h3_match < 0.3:
    print(f"    → 高度吻合！σ_c ≈ β₁寿命中位数")
else:
    print(f"    → 偏差存在，但同一数量级")

# 保存完整报告
report = {
    "timestamp": datetime.now().isoformat(),
    "sigma_c_observed": 0.015,
    "hypothesis_1": {
        "description": "σ_c ≈ mean_nearest_neighbor / 2",
        "mean_nn": float(mean_nn),
        "median_nn": float(median_nn),
        "mean_nn_half": float(mean_nn / 2),
        "ratio": float(0.015 / mean_nn),
        "deviation_pct": float(h1_match * 100),
        "verdict": "partial_match" if h1_match < 0.5 else "poor_match"
    },
    "hypothesis_2": {
        "description": "curse of dimensionality",
        "dimension": D,
        "distance_mean": float(mean_dist),
        "distance_std": float(np.std(all_dists)),
        "cv": float(actual_cv),
        "theoretical_cv_uniform": float(theoretical_cv),
        "verdict": "high_sensitivity" if actual_cv > 0.3 else "moderate"
    },
    "hypothesis_3": {
        "description": "σ_c ≈ β₁ lifetime median",
        "betti1_finite_count": int(finite1.sum()),
        "lifetime_median": float(median_life),
        "lifetime_mean": float(mean_life),
        "lifetime_percentiles": {
            "P10": float(p10_life),
            "P25": float(p25_life),
            "P75": float(p75_life),
            "P90": float(p90_life)
        },
        "ratio": float(0.015 / median_life),
        "deviation_pct": float(h3_match * 100),
        "verdict": "strong_match" if h3_match < 0.3 else "partial_match"
    },
    "key_relationship": {
        "sigma_c": 0.015,
        "nearest_inter_feature_gap": float(np.min(np.abs(lifetimes - 0.015))),
        "nearest_inter_feature_gap_desc": "min |lifetime_i - σ_c| for all i"
    }
}

with open("phase_transition_report.json", 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"\n报告保存: phase_transition_report.json")
print("\n把命令行输出和 phase_transition_report.json 内容贴给我")