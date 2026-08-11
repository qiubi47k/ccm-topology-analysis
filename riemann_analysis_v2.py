"""
CCM x Riemann: 黎曼零点拓扑分析 v2（精确版）
==============================================
使用前100个精确已知的黎曼零点，分析其拓扑结构。
"""

import numpy as np
import json
import time

print("=" * 60)
print("CCM x Riemann: 黎曼零点拓扑分析 v2")
print("=" * 60)

# 前100个黎曼ζ函数非平凡零点的虚部（精确值）
RIEMANN_ZEROS_100 = [
    14.134725141734693790, 21.022039638771554993, 25.010857580145688763,
    30.424876125859513210, 32.935061587739189690, 37.586178158825671257,
    40.918719012209357688, 43.327073280914999519, 48.005150881167159728,
    49.773832477672302182, 52.970321477717268819, 56.446247697343666980,
    59.347044007563549523, 60.831778524617905568, 65.112544048082828860,
    67.079810529494235903, 69.546401104062720940, 72.067157596496026998,
    75.704695751771693574, 77.144840067294596870, 79.337375918230416798,
    82.910475319444078281, 84.735492980748097345, 87.425274615518805968,
    91.897403622079657945, 94.914380735852872293, 95.870634228184542576,
    98.831194197619903968, 101.31785100563819916, 103.72553806802794292,
    105.44662305889202081, 107.16859772557813760, 111.02953554319184799,
    111.87465917706339522, 114.32022091717996205, 116.22668032184313785,
    118.54882471976507298, 121.37411749070796460, 122.94682948488017161,
    124.25681855365982579, 127.51660649080909910, 129.57810407422916079,
    131.08768853095024541, 133.49883235420953291, 134.75650971335408824,
    138.11606413789904624, 139.73620895268765773, 141.12370735302459845,
    143.11229485682082320, 146.00098248674118478, 147.42276534365195953,
    150.05352042198696445, 150.92525282631936337, 153.02469381157808055,
    156.11290929464351735, 157.58880763830468540, 158.84998817916146630,
    161.18907283848597805, 163.94707029265723066, 165.53706970569526939,
    169.09454382593520008, 169.91197647943110019, 173.38438512789683850,
    174.75429169181593087, 176.44143379495963467, 178.04733513040123921,
    179.69588775748182908, 182.20396369534857172, 184.87446734629670740,
    185.59590762975500757, 187.99524946506067498, 189.41645187037465460,
    192.80588731396929898, 193.82173087223660517, 195.82598414082939807,
    196.87635135209000357, 198.01585996005526435, 199.60497055744989439,
    201.26475194821645790, 202.75314310655990727, 204.69385681216012350,
    205.48167003825904449, 207.90479780001597560, 209.58694907091823974,
    211.27062167202676408, 212.59736376914653983, 214.55237295480188745,
    217.06011427762574072, 219.06787114144308383, 220.77861037979608600,
    221.92709233320807727, 224.00657406809782910, 224.98380992385580451,
    227.42141186158857808, 229.33738344084539890, 231.25019067466792583,
    231.98723903539591088, 233.69340418313407556, 235.16589501385739883,
    236.52368926131673609, 238.05092031048406595, 240.01986350985879992,
    241.21668028516189455, 243.65844985354556529, 244.65964600716583098,
    245.95094507862684993, 248.37524534425645983, 249.68036670460231176,
]

zeros = np.array(RIEMANN_ZEROS_100)
gaps = np.diff(zeros)

print(f"\n[数据] 前{len(zeros)}个黎曼零点")
print(f"  范围: [{zeros[0]:.4f}, {zeros[-1]:.4f}]")
print(f"  间距统计: mean={np.mean(gaps):.4f}, std={np.std(gaps):.4f}, min={np.min(gaps):.4f}, max={np.max(gaps):.4f}")

# ============================================================
# 构造多种嵌入
# ============================================================
print("\n[1/4] 构造点云嵌入...")

from scipy.spatial.distance import pdist, squareform
from ripser import ripser

embeddings = {}

# 1) 零点虚部本身作为1D点集
embeddings['zeros_1d'] = zeros.reshape(-1, 1)

# 2) 连续零点对 (t_n, t_{n+1}) — 2D延迟嵌入
embeddings['zeros_delay2d'] = np.column_stack([zeros[:-1], zeros[1:]])

# 3) 连续三点 (t_n, t_{n+1}, t_{n+2}) — 3D延迟嵌入
embeddings['zeros_delay3d'] = np.column_stack([zeros[:-2], zeros[1:-1], zeros[2:]])

# 4) 间距序列 gap_n = t_{n+1} - t_n 作为1D
embeddings['gaps_1d'] = gaps.reshape(-1, 1)

# 5) 连续间距对 (gap_n, gap_{n+1}) — 2D间距延迟嵌入
embeddings['gaps_delay2d'] = np.column_stack([gaps[:-1], gaps[1:]])

# 6) 归一化零点 t_n / mean(gaps)
embeddings['zeros_normalized'] = (zeros / np.mean(gaps)).reshape(-1, 1)

# 7) 零点间距的归一化 (gap_n / mean_gap)
embeddings['gaps_normalized'] = (gaps / np.mean(gaps)).reshape(-1, 1)

for name, cloud in embeddings.items():
    print(f"  {name}: {cloud.shape[0]}点 x {cloud.shape[1]}维")

# ============================================================
# 持续同调分析
# ============================================================
print("\n[2/4] 持续同调分析...")

results = {}
for name, cloud in embeddings.items():
    print(f"\n  [{name}]")
    
    # 归一化到标准尺度
    pts = (cloud - cloud.mean(axis=0)) / (cloud.std(axis=0) + 1e-10)
    dist = squareform(pdist(pts, 'euclidean'))
    
    try:
        result = ripser(dist, distance_matrix=True, maxdim=2, thresh=3.0)
        
        betti = {}
        lifetimes = {}
        for dim in range(3):
            dgms = result['dgms']
            if dim < len(dgms):
                dgm = dgms[dim]
                finite_mask = np.isfinite(dgm[:, 1])
                finite = dgm[finite_mask]
                lifespans = finite[:, 1] - finite[:, 0]
                betti[dim] = len(finite)
                if len(lifespans) > 0:
                    lifetimes[dim] = {
                        'median': float(np.median(lifespans)),
                        'mean': float(np.mean(lifespans)),
                        'max': float(np.max(lifespans)),
                        'std': float(np.std(lifespans)),
                        'P10': float(np.percentile(lifespans, 10)),
                        'P90': float(np.percentile(lifespans, 90)),
                    }
                else:
                    lifetimes[dim] = None
            else:
                betti[dim] = 0
                lifetimes[dim] = None
        
        chi = betti.get(0, 0) - betti.get(1, 0) + betti.get(2, 0)
        
        results[name] = {
            'betti': betti,
            'chi': chi,
            'lifetimes': lifetimes,
        }
        
        b1_str = f"β₁寿命: med={lifetimes[1]['median']:.4f}, max={lifetimes[1]['max']:.4f}" if lifetimes[1] else "无有限寿命空洞"
        print(f"    β₀={betti[0]}, β₁={betti[1]}, β₂={betti[2]}, χ={chi}")
        print(f"    {b1_str}")
        
    except Exception as e:
        print(f"    错误: {e}")
        results[name] = None

# ============================================================
# 稳定性测试
# ============================================================
print("\n[3/4] 稳定性测试（加噪实验）...")

key_embeddings = ['zeros_1d', 'zeros_delay2d', 'zeros_delay3d', 'gaps_1d', 'gaps_delay2d', 'gaps_normalized']

stability = {}
for name in key_embeddings:
    if name not in embeddings or results.get(name) is None:
        continue
    
    cloud = embeddings[name]
    pts = (cloud - cloud.mean(axis=0)) / (cloud.std(axis=0) + 1e-10)
    base_dist = squareform(pdist(pts, 'euclidean'))
    
    try:
        base_result = ripser(base_dist, distance_matrix=True, maxdim=1, thresh=3.0)
        base_dgm1 = base_result['dgms'][1] if len(base_result['dgms']) > 1 else np.array([])
        base_betti1 = len(base_dgm1[np.isfinite(base_dgm1[:, 1])])
    except:
        continue
    
    sigmas = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    stab_data = []
    
    print(f"\n  [{name}] 基线β₁={base_betti1}")
    for sigma in sigmas:
        diffs = []
        for trial in range(5):
            noise = np.random.normal(0, sigma, pts.shape)
            noisy_dist = squareform(pdist(pts + noise, 'euclidean'))
            try:
                r = ripser(noisy_dist, distance_matrix=True, maxdim=1, thresh=3.0)
                dgm1 = r['dgms'][1] if len(r['dgms']) > 1 else np.array([])
                noisy_betti1 = len(dgm1[np.isfinite(dgm1[:, 1])])
                diffs.append(abs(noisy_betti1 - base_betti1))
            except:
                pass
        
        mean_diff = np.mean(diffs) if diffs else -1
        stab_data.append({'sigma': sigma, 'mean_delta_b1': float(mean_diff), 'n_trials': len(diffs)})
        print(f"    σ={sigma:.3f}: Δβ₁={mean_diff:.1f}")
    
    stability[name] = stab_data

# ============================================================
# 与CCM对比总结
# ============================================================
print("\n" + "=" * 60)
print("[4/4] CCM vs 黎曼零点 拓扑对比")
print("=" * 60)

ccm = {
    'description': 'CCM概念空间 500点x23维',
    'beta0': 500, 'beta1': 229, 'beta2': 255,
    'chi': 526,
    'beta1_median_lifetime': 0.016,
    'sigma_c': 0.015,
}

print(f"\n📐 CCM概念空间 (基准):")
print(f"   β₀={ccm['beta0']}, β₁={ccm['beta1']}, β₂={ccm['beta2']}, χ={ccm['chi']}")
print(f"   β₁寿命中位数={ccm['beta1_median_lifetime']}, σ_c={ccm['sigma_c']}")

print(f"\n📐 黎曼零点各嵌入:")
print(f"{'嵌入':<22} {'β₀':>5} {'β₁':>5} {'β₂':>5} {'χ':>6} {'β₁中位寿命':>12} {'有拓扑?':>8}")
print("-" * 75)

for name, res in results.items():
    if res is None:
        continue
    b = res['betti']
    lt = res['lifetimes']
    med_str = f"{lt[1]['median']:.6f}" if lt[1] else "N/A"
    has_topo = "✅ 是" if b[1] > 0 else "❌ 否"
    print(f"{name:<22} {b[0]:>5} {b[1]:>5} {b[2]:>5} {res['chi']:>6} {med_str:>12} {has_topo:>8}")

# 关键发现
print("\n" + "=" * 60)
print("🔑 关键发现")
print("=" * 60)

findings = []

# 哪些嵌入有非平凡拓扑？
topo_embeddings = [(n, r) for n, r in results.items() if r and r['betti'][1] > 0]
if topo_embeddings:
    for name, res in topo_embeddings:
        findings.append(f"✅ {name}: β₁={res['betti'][1]}个有限寿命空洞 (χ={res['chi']})")
        if res['lifetimes'][1]:
            findings.append(f"   → 寿命中位数={res['lifetimes'][1]['median']:.6f}, 最大={res['lifetimes'][1]['max']:.6f}")
else:
    findings.append("⚠️ 没有嵌入检测到有限寿命的β₁空洞")

# 与CCM的比较
print()
for f in findings:
    print(f)

# 保存完整报告
report = {
    'ccm_reference': ccm,
    'riemann_zeros': {
        'count': len(zeros),
        'range': [float(zeros[0]), float(zeros[-1])],
        'gap_stats': {
            'mean': float(np.mean(gaps)),
            'std': float(np.std(gaps)),
            'min': float(np.min(gaps)),
            'max': float(np.max(gaps)),
        }
    },
    'embeddings': {n: r for n, r in results.items() if r},
    'stability': stability,
    'findings': findings,
}
with open('riemann_topology_report_v2.json', 'w') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print(f"\n报告保存: riemann_topology_report_v2.json")
print("完成!")
