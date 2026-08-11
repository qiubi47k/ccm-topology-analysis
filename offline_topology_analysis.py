"""
CCM概念空间拓扑分析 v1.0
分析当前概念空间的持续同调特征，生成拓扑指纹图
"""
import numpy as np
import json
import os
from datetime import datetime

try:
    from ripser import ripser
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    rcParams['axes.unicode_minus'] = False
except ImportError as e:
    print(f"缺少依赖: {e}")
    print("运行: pip install ripser matplotlib")
    exit(1)

print("="*60)
print("CCM概念空间拓扑分析 v1.0")
print("="*60)

# 加载数据
print("\n[1/5] 加载数据...")
cs_path = "concept_space.npy"
edges_path = "edges.npy"

if not os.path.exists(cs_path):
    print(f"错误: 找不到 {cs_path}")
    exit(1)

concept_space = np.load(cs_path)
N, D = concept_space.shape
print(f"  概念空间: {N} 节点 x {D} 维")

# 加载边（如果有）
edges = None
if os.path.exists(edges_path):
    edges = np.load(edges_path, allow_pickle=True)
    print(f"  边数据: {len(edges)} 条")
else:
    print(f"  警告: {edges_path} 不存在，跳过边分析")

# 计算距离矩阵（全量太慢，抽样）
print("\n[2/5] 计算距离矩阵（抽样）...")
sample_size = min(500, N)  # 最多500个节点
if N > sample_size:
    indices = np.random.choice(N, sample_size, replace=False)
    sample_pts = concept_space[indices]
    print(f"  抽样: {sample_size}/{N} 节点")
else:
    sample_pts = concept_space
    indices = np.arange(N)
    print(f"  全量: {N} 节点")

# 计算距离矩阵
from scipy.spatial.distance import pdist, squareform
dist_matrix = pdist(sample_pts, metric='euclidean')
print(f"  距离矩阵: {len(dist_matrix)} 对")

# 计算持续同调
print("\n[3/5] 计算持续同调（ripser）...")
print("  这可能需要几分钟...")
result = ripser(dist_matrix, distance_matrix=True, maxdim=2, thresh=1.5)
diagrams = result['dgms']

print(f"  β₀ (连通分量): {len(diagrams[0])} 个特征")
print(f"  β₁ (空洞/环): {len(diagrams[1])} 个特征")
if len(diagrams) > 2:
    print(f"  β₂ (空腔): {len(diagrams[2])} 个特征")

# 计算Betti数曲线
print("\n[4/5] 生成Betti曲线...")
thresholds = np.linspace(0, 1.5, 100)
betti_curves = {0: [], 1: [], 2: []}

for thresh in thresholds:
    betti = [0, 0, 0]
    for dim, dgm in enumerate(diagrams):
        if dim > 2:
            break
        # 计算在thresh时存活的特征数
        alive = 0
        for birth, death in dgm:
            if birth <= thresh and (death > thresh or np.isinf(death)):
                alive += 1
        betti[dim] = alive
    betti_curves[0].append(betti[0])
    betti_curves[1].append(betti[1])
    betti_curves[2].append(betti[2])

# 可视化
print("\n[5/5] 生成可视化图表...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Betti曲线
ax1 = axes[0, 0]
ax1.plot(thresholds, betti_curves[0], label='β₀ (连通分量)', linewidth=2)
ax1.plot(thresholds, betti_curves[1], label='β₁ (空洞)', linewidth=2)
ax1.plot(thresholds, betti_curves[2], label='β₂ (空腔)', linewidth=2)
ax1.set_xlabel('距离阈值 ε')
ax1.set_ylabel('Betti数')
ax1.set_title('Betti数曲线 - CCM概念空间拓扑指纹')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.axvline(x=1.0, color='r', linestyle='--', alpha=0.5, label='架桥阈值')

# 持久图 - β₁
ax2 = axes[0, 1]
if len(diagrams[1]) > 0:
    births = diagrams[1][:, 0]
    deaths = diagrams[1][:, 1]
    lifetimes = deaths - births
    # 过滤inf
    finite_mask = np.isfinite(deaths)
    if finite_mask.sum() > 0:
        ax2.scatter(births[finite_mask], deaths[finite_mask], 
                   c=lifetimes[finite_mask], cmap='viridis', 
                   s=50, alpha=0.7, edgecolors='black')
        ax2.plot([0, 1.5], [0, 1.5], 'k--', alpha=0.3, label='对角线')
        ax2.set_xlabel('出生时间')
        ax2.set_ylabel('死亡时间')
        ax2.set_title(f'β₁ 持久图 ({finite_mask.sum()} 个有限寿命空洞)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, '所有β₁特征寿命无限', ha='center', va='center', fontsize=12)
        ax2.set_title('β₁ 持久图')
else:
    ax2.text(0.5, 0.5, '无β₁特征', ha='center', va='center', fontsize=12)
    ax2.set_title('β₁ 持久图')

# 条码图 - β₁
ax3 = axes[1, 0]
if len(diagrams[1]) > 0:
    finite_mask = np.isfinite(diagrams[1][:, 1])
    finite_dgm = diagrams[1][finite_mask]
    if len(finite_dgm) > 0:
        # 按出生时间排序
        sorted_idx = np.argsort(finite_dgm[:, 0])
        finite_dgm = finite_dgm[sorted_idx]
        
        y_pos = np.arange(len(finite_dgm))
        for i, (birth, death) in enumerate(finite_dgm):
            ax3.plot([birth, death], [i, i], 'b-', linewidth=2)
        ax3.set_xlabel('尺度 ε')
        ax3.set_ylabel('特征索引')
        ax3.set_title(f'β₁ 条码图 (前{min(50, len(finite_dgm))}个)')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, '无有限寿命β₁特征', ha='center', va='center')
else:
    ax3.text(0.5, 0.5, '无β₁特征', ha='center', va='center')

# 寿命分布
ax4 = axes[1, 1]
if len(diagrams[1]) > 0:
    finite_mask = np.isfinite(diagrams[1][:, 1])
    if finite_mask.sum() > 0:
        lifetimes = diagrams[1][finite_mask, 1] - diagrams[1][finite_mask, 0]
        ax4.hist(lifetimes, bins=30, edgecolor='black', alpha=0.7)
        ax4.set_xlabel('特征寿命 (death - birth)')
        ax4.set_ylabel('频数')
        ax4.set_title('β₁ 特征寿命分布')
        ax4.axvline(np.median(lifetimes), color='r', linestyle='--', 
                   label=f'中位数: {np.median(lifetimes):.3f}')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, '无有限寿命特征', ha='center', va='center')
else:
    ax4.text(0.5, 0.5, '无β₁特征', ha='center', va='center')

plt.tight_layout()
output_png = "topology_fingerprint.png"
plt.savefig(output_png, dpi=150, bbox_inches='tight')
print(f"  图表已保存: {output_png}")

# 保存JSON报告
print("\n" + "="*60)
print("生成分析报告...")
report = {
    "timestamp": datetime.now().isoformat(),
    "concept_space": {
        "total_nodes": int(N),
        "dimension": int(D),
        "sample_size": int(sample_size)
    },
    "topology": {
        "betti_0": int(len(diagrams[0])),
        "betti_1": int(len(diagrams[1])),
        "betti_2": int(len(diagrams[2])) if len(diagrams) > 2 else 0
    },
    "betti_1_finite": {
        "count": int(np.sum(np.isfinite(diagrams[1][:, 1]))) if len(diagrams[1]) > 0 else 0,
        "median_lifetime": float(np.median(diagrams[1][np.isfinite(diagrams[1][:, 1]), 1] - 
                                          diagrams[1][np.isfinite(diagrams[1][:, 1]), 0])) 
                          if len(diagrams[1]) > 0 and np.sum(np.isfinite(diagrams[1][:, 1])) > 0 else 0,
        "max_lifetime": float(np.max(diagrams[1][np.isfinite(diagrams[1][:, 1]), 1] - 
                                    diagrams[1][np.isfinite(diagrams[1][:, 1]), 0])) 
                        if len(diagrams[1]) > 0 and np.sum(np.isfinite(diagrams[1][:, 1])) > 0 else 0
    },
    "interpretation": {
        "betti_0_desc": f"β₀={len(diagrams[0])}: 在阈值ε=1.5时，概念空间有{len(diagrams[0])}个连通分量。" + 
                       ("结构高度连通。" if len(diagrams[0]) <= 5 else "存在多个分离的簇。"),
        "betti_1_desc": f"β₁={len(diagrams[1])}: 检测到{len(diagrams[1])}个拓扑空洞/环结构。" + 
                       ("这些空洞是CCM架桥操作的目标。" if len(diagrams[1]) > 0 else "概念空间拓扑简单。"),
        "significance": "高β₁值表明概念空间存在丰富的非平凡拓扑结构，" +
                       "这些结构对应于认知空间中的'空洞'——即架桥操作的潜在目标区域。"
    }
}

output_json = "topology_report.json"
with open(output_json, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"  报告已保存: {output_json}")

# 打印摘要
print("\n" + "="*60)
print("分析完成！")
print("="*60)
print(f"\n概念空间: {N} 节点 x {D} 维")
print(f"拓扑特征:")
print(f"  β₀ (连通分量): {len(diagrams[0])}")
print(f"  β₁ (空洞/环): {len(diagrams[1])}")
if len(diagrams) > 2:
    print(f"  β₂ (空腔): {len(diagrams[2])}")

if len(diagrams[1]) > 0:
    finite_mask = np.isfinite(diagrams[1][:, 1])
    finite_count = finite_mask.sum()
    print(f"\nβ₁ 详细分析:")
    print(f"  有限寿命空洞: {finite_count}")
    if finite_count > 0:
        lifetimes = diagrams[1][finite_mask, 1] - diagrams[1][finite_mask, 0]
        print(f"  寿命中位数: {np.median(lifetimes):.3f}")
        print(f"  寿命最大值: {np.max(lifetimes):.3f}")
        print(f"  寿命均值: {np.mean(lifetimes):.3f}")

print(f"\n可视化图表: {output_png}")
print(f"完整报告: {output_json}")
print("\n下一步:")
print("  1. 查看 topology_fingerprint.png 了解拓扑结构")
print("  2. 查看 topology_report.json 获取详细数据")
print("  3. 如果β₁显著 > 0，说明CCM确实产生了非平凡拓扑结构")
print("  4. 这些结构可以作为Δβ₁适应度函数的验证基础")
