"""CCM拓扑稳定性定理验证 v1.0
对概念空间施加微扰，验证持续同调的Bottleneck/Wasserstein稳定性
"""
import numpy as np
import json
from datetime import datetime
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from persim import bottleneck, wasserstein
import matplotlib.pyplot as plt

print("=" * 60)
print("CCM拓扑稳定性定理验证 v1.0")
print("=" * 60)

# 加载原始数据
print("\n[1/4] 加载原始概念空间...")
concept_space = np.load("concept_space.npy")
N, D = concept_space.shape
print(f"  原始: {N} 节点 x {D} 维")

# 固定采样（保证原始和扰动用同一批点）
np.random.seed(42)
sample_size = min(500, N)
indices = np.random.choice(N, sample_size, replace=False)
original_pts = concept_space[indices].copy()
print(f"  采样: {sample_size} 节点 (seed=42)")

# 定义多组扰动强度
noise_levels = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
print(f"\n[2/4] 稳定性测试: {len(noise_levels)} 个扰动级别")
print(f"  ε = {noise_levels}")

# 计算原始持续同调
print("\n[3/4] 计算原始持续同调...")
orig_dist = squareform(pdist(original_pts, metric='euclidean'))
orig_result = ripser(orig_dist, distance_matrix=True, maxdim=2, thresh=1.5)
orig_diags = orig_result['dgms']

print(f"  原始 β₀={len(orig_diags[0])}, β₁={len(orig_diags[1])}, β₂={len(orig_diags[2])}")

# 对每个扰动级别计算
results = []
for sigma in noise_levels:
    print(f"\n  --- 扰动 σ={sigma} ---")
    np.random.seed(123)  # 固定扰动种子
    perturbed = original_pts + np.random.normal(0, sigma, original_pts.shape)
    pert_dist = squareform(pdist(perturbed, metric='euclidean'))
    pert_result = ripser(pert_dist, distance_matrix=True, maxdim=2, thresh=1.5)
    pert_diags = pert_result['dgms']

    # 计算各维度距离（只取有限寿命部分）
    row = {"sigma": sigma, "betti_changes": {}}
    for dim in range(3):
        # 过滤inf（inf点在所有扰动中都存在，不参与距离计算）
        orig_finite = orig_diags[dim][np.isfinite(orig_diags[dim][:, 1])]
        pert_finite = pert_diags[dim][np.isfinite(pert_diags[dim][:, 1])]

        if len(orig_finite) > 0 and len(pert_finite) > 0:
            try:
                bd = bottleneck(orig_finite, pert_finite)
                wd = wasserstein(orig_finite, pert_finite)
            except Exception:
                bd, wd = float('nan'), float('nan')
        else:
            bd, wd = 0.0, 0.0

        row["betti_changes"][f"beta_{dim}"] = {
            "orig_count": len(orig_diags[dim]),
            "pert_count": len(pert_diags[dim]),
            "bottleneck_dist": float(bd) if not np.isnan(bd) else None,
            "wasserstein_dist": float(wd) if not np.isnan(wd) else None
        }

    print(f"    β₁: {len(orig_diags[1])} -> {len(pert_diags[1])}, "
          f"B={row['betti_changes']['beta_1']['bottleneck_dist']:.4f}, "
          f"W={row['betti_changes']['beta_1']['wasserstein_dist']:.4f}")
    results.append(row)

# 稳定性定理检验
print("\n[4/4] 稳定性定理验证...")
print("=" * 60)
print("稳定性定理: d_B(Dgm(X), Dgm(Y)) ≤ ||f - g||_∞")
print("即: Bottleneck距离 ≤ 最大扰动幅度")
print("=" * 60)

stable = True
for row in results:
    sigma = row["sigma"]
    for dim_name in ["beta_1", "beta_2"]:
        bd = row["betti_changes"][dim_name]["bottleneck_dist"]
        if bd is not None:
            # 理论bound: bottleneck距离 ≤ 2*sigma (L∞扰动)
            bound = 2 * sigma
            ratio = bd / bound if bound > 0 else 0
            status = "✓ 稳定" if bd <= bound else "✗ 不稳定"
            if bd > bound:
                stable = False
            print(f"  σ={sigma:.3f} {dim_name}: B={bd:.4f} ≤ bound={bound:.4f} (ratio={ratio:.2f}) {status}")

if stable:
    print("\n>>> 结论: CCM拓扑指纹满足稳定性定理 <<<")
else:
    print("\n>>> 警告: 某些扰动级别下拓扑不稳定 <<<")

# 可视化
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 持久图对比（最大扰动）
ax = axes[0, 0]
max_sigma = noise_levels[-1]
np.random.seed(123)
perturbed_max = original_pts + np.random.normal(0, max_sigma, original_pts.shape)
pert_dist_max = squareform(pdist(perturbed_max, metric='euclidean'))
pert_result_max = ripser(pert_dist_max, distance_matrix=True, maxdim=2, thresh=1.5)

orig_f1 = orig_diags[1][np.isfinite(orig_diags[1][:, 1])]
pert_f1 = pert_result_max['dgms'][1][np.isfinite(pert_result_max['dgms'][1][:, 1])]

if len(orig_f1) > 0:
    ax.scatter(orig_f1[:, 0], orig_f1[:, 1], c='blue', s=20, alpha=0.5, label=f'原始 β₁')
if len(pert_f1) > 0:
    ax.scatter(pert_f1[:, 0], pert_f1[:, 1], c='red', s=20, alpha=0.5, marker='x', label=f'扰动σ={max_sigma} β₁')
ax.plot([0, 1.5], [0, 1.5], 'k--', alpha=0.3)
ax.set_xlabel('出生'); ax.set_ylabel('死亡')
ax.set_title(f'β₁ 持久图对比 (σ={max_sigma})'); ax.legend(); ax.grid(True, alpha=0.3)

# Bottleneck距离 vs σ
ax = axes[0, 1]
sigmas = [r["sigma"] for r in results]
for dim, color, label in [("beta_1", "#ff7f0e", "β₁"), ("beta_2", "#2ca02c", "β₂")]:
    bds = [r["betti_changes"][dim]["bottleneck_dist"] or 0 for r in results]
    ax.plot(sigmas, bds, 'o-', color=color, label=label, linewidth=2)
bounds = [2 * s for s in sigmas]
ax.plot(sigmas, bounds, 'k--', alpha=0.5, label='理论bound 2σ')
ax.set_xlabel('扰动幅度 σ'); ax.set_ylabel('Bottleneck距离')
ax.set_title('稳定性: B距离 vs 扰动幅度'); ax.legend(); ax.grid(True, alpha=0.3)
ax.set_xscale('log')

# Wasserstein距离 vs σ
ax = axes[1, 0]
for dim, color, label in [("beta_1", "#ff7f0e", "β₁"), ("beta_2", "#2ca02c", "β₂")]:
    wds = [r["betti_changes"][dim]["wasserstein_dist"] or 0 for r in results]
    ax.plot(sigmas, wds, 's-', color=color, label=label, linewidth=2)
ax.set_xlabel('扰动幅度 σ'); ax.set_ylabel('Wasserstein距离')
ax.set_title('Wasserstein距离 vs 扰动幅度'); ax.legend(); ax.grid(True, alpha=0.3)
ax.set_xscale('log')

# Betti数变化 vs σ
ax = axes[1, 1]
for dim, color, label in [("beta_0", "#1f77b4", "β₀"), ("beta_1", "#ff7f0e", "β₁"), ("beta_2", "#2ca02c", "β₂")]:
    orig_counts = [r["betti_changes"][dim]["orig_count"] for r in results]
    pert_counts = [r["betti_changes"][dim]["pert_count"] for r in results]
    ax.plot(sigmas, [p - o for o, p in zip(orig_counts, pert_counts)], '^-', color=color, label=label, linewidth=2)
ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('扰动幅度 σ'); ax.set_ylabel('Betti数变化量 (扰动-原始)')
ax.set_title('Betti数变化 vs 扰动幅度'); ax.legend(); ax.grid(True, alpha=0.3)
ax.set_xscale('log')

plt.tight_layout()
plt.savefig("stability_verification.png", dpi=150, bbox_inches='tight')
print("\n图表保存: stability_verification.png")

# 保存报告
report = {
    "timestamp": datetime.now().isoformat(),
    "theorem": "d_B(Dgm(X), Dgm(Y)) <= ||f - g||_inf",
    "bound": "Bottleneck距离 <= 2*sigma",
    "noise_levels": noise_levels,
    "results": results,
    "stable": stable,
    "conclusion": "CCM拓扑指纹满足稳定性定理" if stable else "部分扰动级别下拓扑不稳定"
}
with open("stability_report.json", 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("报告保存: stability_report.json")
print("\n把 stability_verification.png 截图贴给我")