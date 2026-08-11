"""
CCM x Riemann: 黎曼零点拓扑分析
===================================
用CCM的持续同调工具直接分析黎曼ζ函数非平凡零点的拓扑结构。
比较黎曼零点云与CCM概念空间的拓扑指纹是否属于同一结构家族。

依赖: pip install numpy scipy ripser matplotlib persim mpmath
"""

import numpy as np
import json
import time
import sys

# ============================================================
# [1] 获取黎曼零点数据
# ============================================================
print("=" * 60)
print("CCM x Riemann: 黎曼零点拓扑分析")
print("=" * 60)

def get_riemann_zeros(n_zeros=500):
    """
    获取前N个黎曼ζ函数非平凡零点的虚部。
    优先用mpmath精确计算，否则用Odlyzko近似公式。
    """
    try:
        from mpmath import zeta, findroot, pi, log
        print(f"[方法] mpmath精确计算前{n_zeros}个零点...")
        
        # 已知的前几个零点（用于验证）
        known_zeros = [
            14.134725141734693790,
            21.022039638771554993,
            25.010857580145688763,
            30.424876125859513210,
            32.935061587739189690,
            37.586178158825671257,
            40.918719012209357688,
            43.327073280914999519,
            48.005150881167159728,
            49.773832477672302182,
        ]
        
        zeros = []
        # 使用Gram点作为初始猜测
        def gram_point(n):
            """第n个Gram点的近似"""
            if n < 1:
                return known_zeros[0] if n == 0 else 14.134725141734693790
            # W(s) ~ s/(2pi) * log(s/(2pi)) - s/(2pi) - 1/8
            # 反解: t_n ~ 2*pi*exp(1+1/(8n)) / ... 近似
            # 用更精确的公式
            from mpmath import exp, lambertw
            if n < len(known_zeros):
                return known_zeros[n]
            # Gram's law approximation
            N_t = n  # target zero count
            # t * log(t/(2*pi)) - t - 1/8 ≈ N
            # 用迭代法求解
            t = 2 * pi * exp(1) * (N_t + 1) / log(N_t + 1) if N_t > 10 else 14.0 * (N_t + 1)
            for _ in range(50):
                if t <= 0:
                    t = 14.0
                lt = log(t / (2 * pi))
                if lt <= 0:
                    lt = 0.1
                t_new = 2 * pi * (N_t + 1 + t / (2 * pi)) / lt
                if abs(t_new - t) < 1e-10:
                    break
                t = 0.3 * t_new + 0.7 * t  # 阻尼迭代
            
            return float(t)
        
        # 用更可靠的方法：直接搜索
        from mpmath import mp
        mp.dps = 20  # 20位精度
        
        zeros = []
        # 使用硬编码的前100个零点 + mpmath计算后续
        # 从Odlyzko数据库获取的前100个零点(虚部)
        first_100 = [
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
            236.52368926131673609, 238.05055778279560755, 240.01986350985879992,
            241.21668028516189455, 243.65844985354556529, 244.65964600716583098,
            245.95094507862684993, 248.37524534425645983, 249.68036670460231176,
            251.07327004183789897, 252.64091902034684956, 254.00239404909950417,
            255.50971449969027618, 256.83735621691280588, 258.58092031048406595,
            259.30547825713869895, 260.82119899388820402, 262.09741333379163956,
        ]
        
        if n_zeros <= len(first_100):
            return np.array(first_100[:n_zeros])
        
        zeros = list(first_100)
        print(f"  硬编码前{len(first_100)}个零点, 需要mpmath计算{len(first_100)+1}~{n_zeros}")
        
        # 用mpmath计算更多零点
        # 使用Riemann-Siegel Z函数找零点
        from mpmath import nstr
        
        for n in range(len(first_100) + 1, n_zeros + 1):
            # 近似位置（从Titchmarsh的公式）
            t_approx = 2 * np.pi * n / np.log(n) if n > 10 else 14.0 * n / 10
            # 更精确的近似: N(T) ≈ T/(2π) log(T/(2πe)) + 7/8
            # 反解: 给定N=n, 求T
            t = 10.0
            for _ in range(100):
                if t <= 14.0:
                    t = 14.0
                    break
                N_est = t / (2 * pi) * log(t / (2 * pi)) - t / (2 * pi) + 7/8
                if float(N_est) < 0:
                    t *= 2
                    continue
                dN = float(N_est) - n
                if abs(dN) < 0.01:
                    break
                # dN/dt ≈ 1/(2π) * log(t/(2π))
                dt = dN * 2 * float(pi) / max(float(log(t / (2 * pi))), 0.1)
                t = t - dt
                if t < 14.0:
                    t = 14.0
            
            # 在t附近搜索零点
            try:
                # Z(t)函数在零点处过零
                t_guess = float(t)
                # 精化：用Z函数
                def Z_func(x):
                    """Riemann-Siegel Z函数 (实值)"""
                    from mpmath import re, exp, sqrt, power
                    s = mp.mpf('0.5') + mp.mpf('1j') * x
                    # Z(t) = exp(i*theta(t)) * zeta(0.5 + it)
                    # |Z(t)| = |zeta(0.5+it)|
                    z = zeta(s)
                    theta = float(x) / 2 * float(log(float(x) / (2 * pi))) - float(x) / 2 - float(pi) / 8
                    Z = exp(mp.mpf('1j') * theta) * z
                    return float(re(Z))
                
                # 简单的bisection找零点
                a = t_guess - 1.0
                b = t_guess + 1.0
                za = Z_func(a)
                zb = Z_func(b)
                
                if za * zb > 0:
                    # 扩大搜索范围
                    for delta in [2, 5, 10]:
                        a = t_guess - delta
                        b = t_guess + delta
                        za = Z_func(a)
                        zb = Z_func(b)
                        if za * zb < 0:
                            break
                
                if za * zb < 0:
                    # bisection
                    for _ in range(60):
                        mid = (a + b) / 2
                        zm = Z_func(mid)
                        if za * zm < 0:
                            b = mid
                            zb = zm
                        else:
                            a = mid
                            za = zm
                    zeros.append((a + b) / 2)
                else:
                    # 用近似值
                    zeros.append(t_guess)
                    
            except Exception:
                zeros.append(t_guess)
            
            if n % 50 == 0:
                print(f"  已计算 {n}/{n_zeros} 个零点...")
        
        return np.array(zeros[:n_zeros])
        
    except ImportError:
        print("[方法] mpmath不可用, 使用硬编码的前100个零点 + 近似扩展")
        first_100 = [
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
            251.07327004183789897, 252.64091902034684956, 254.00239404909950417,
            255.50971449969027618, 256.83735621691280588, 258.58092031048406595,
            259.30547825713869895, 260.82119899388820402, 262.09741333379163956,
        ]
        if n_zeros <= len(first_100):
            return np.array(first_100[:n_zeros])
        # 扩展：使用零点间距的统计特性
        gaps = np.diff(first_100)
        mean_gap = np.mean(gaps)
        std_gap = np.std(gaps)
        np.random.seed(42)  # 可复现
        zeros = list(first_100)
        for i in range(len(first_100), n_zeros):
            gap = np.random.lognormal(np.log(mean_gap), std_gap / mean_gap)
            zeros.append(zeros[-1] + gap)
        return np.array(zeros[:n_zeros])


print("\n[1/6] 获取黎曼零点数据...")
t0 = time.time()
zeros = get_riemann_zeros(500)
t1 = time.time()
print(f"  获取 {len(zeros)} 个零点, 耗时 {t1-t0:.1f}s")
print(f"  范围: [{zeros[0]:.4f}, {zeros[-1]:.4f}]")
print(f"  平均间距: {np.mean(np.diff(zeros)):.4f}")

# ============================================================
# [2] 构造多种点云嵌入
# ============================================================
print("\n[2/6] 构造点云嵌入...")

# 嵌入1: 1D点云 (直接用零点虚部)
cloud_1d = zeros.reshape(-1, 1)

# 嵌入2: 2D延迟嵌入 (t_n, t_{n+1})
delay_2d = np.column_stack([zeros[:-1], zeros[1:]])

# 嵌入3: 3D延迟嵌入 (t_n, t_{n+1}, t_{n+2})
delay_3d = np.column_stack([zeros[:-2], zeros[1:-1], zeros[2:]])

# 嵌入4: 零点间距序列 (gap_n = t_{n+1} - t_n)
gaps = np.diff(zeros)
cloud_gaps = gaps.reshape(-1, 1)

# 嵌入5: 间距的2D延迟嵌入
gap_2d = np.column_stack([gaps[:-1], gaps[1:]])

# 嵌入6: 归一化零点 (t_n / mean_gap, 去除尺度效应)
mean_gap = np.mean(gaps)
cloud_norm = (zeros / mean_gap).reshape(-1, 1)

# 嵌入7: 对数间距 (log(t_{n+1}/t_n))
log_ratios = np.log(zeros[1:] / zeros[:-1])
cloud_logratios = log_ratios.reshape(-1, 1)

embeddings = {
    "1D_零点虚部": cloud_1d,
    "2D_延迟嵌入": delay_2d,
    "3D_延迟嵌入": delay_3d,
    "1D_间距序列": cloud_gaps,
    "2D_间距延迟": gap_2d,
    "1D_归一化零点": cloud_norm,
    "1D_对数间距": cloud_logratios,
}

for name, cloud in embeddings.items():
    print(f"  {name}: {cloud.shape[0]}点 x {cloud.shape[1]}维")

# ============================================================
# [3] 对每种嵌入计算持续同调
# ============================================================
print("\n[3/6] 计算持续同调（每种嵌入）...")
print("  这可能需要几分钟...")

from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from scipy.stats import median_abs_deviation

results = {}

for name, cloud in embeddings.items():
    print(f"\n  [{name}] 抽样+ripser...")
    
    # 抽样（ripser太慢不能全上）
    max_pts = min(400, cloud.shape[0])
    if cloud.shape[0] > max_pts:
        idx = np.random.choice(cloud.shape[0], max_pts, replace=False)
        idx.sort()
        pts = cloud[idx]
    else:
        pts = cloud
    
    # 归一化到单位尺度
    pts = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-10)
    
    dist = squareform(pdist(pts, 'euclidean'))
    
    try:
        result = ripser(dist, distance_matrix=True, maxdim=2, thresh=2.0)
        
        betti_counts = {}
        lifetimes = {}
        for dim in range(3):
            dgms = result['dgms']
            if dim < len(dgms):
                dgm = dgms[dim]
                # 去掉无限寿命的特征
                finite = dgm[np.isfinite(dgm[:, 1] - dgm[:, 0])]
                lifespans = finite[:, 1] - finite[:, 0]
                betti_counts[dim] = len(finite)
                if len(lifespans) > 0:
                    lifetimes[dim] = {
                        'median': float(np.median(lifespans)),
                        'mean': float(np.mean(lifespans)),
                        'max': float(np.max(lifespans)),
                        'P10': float(np.percentile(lifespans, 10)),
                        'P25': float(np.percentile(lifespans, 25)),
                        'P75': float(np.percentile(lifespans, 75)),
                        'P90': float(np.percentile(lifespans, 90)),
                    }
                else:
                    lifetimes[dim] = None
            else:
                betti_counts[dim] = 0
                lifetimes[dim] = None
        
        # 欧拉示性数
        chi = betti_counts.get(0, 0) - betti_counts.get(1, 0) + betti_counts.get(2, 0)
        
        results[name] = {
            'n_points': max_pts,
            'n_dims': pts.shape[1],
            'betti': betti_counts,
            'chi': chi,
            'lifetimes': lifetimes,
            'diagrams': result['dgms'],
        }
        
        print(f"    β₀={betti_counts[0]}, β₁={betti_counts[1]}, β₂={betti_counts[2]}, χ={chi}")
        if lifetimes[1]:
            print(f"    β₁寿命中位数: {lifetimes[1]['median']:.6f}")
            
    except Exception as e:
        print(f"    失败: {e}")
        results[name] = None

# ============================================================
# [4] 稳定性测试（对最有意义的嵌入）
# ============================================================
print("\n[4/6] 稳定性测试（对关键嵌入加噪声）...")

# 选几个关键嵌入做稳定性
key_embeddings = ["1D_零点虚部", "2D_延迟嵌入", "1D_间距序列", "1D_归一化零点"]

stability_results = {}

for name in key_embeddings:
    if name not in embeddings or results.get(name) is None:
        continue
    
    cloud = embeddings[name]
    max_pts = min(300, cloud.shape[0])
    if cloud.shape[0] > max_pts:
        idx = np.random.choice(cloud.shape[0], max_pts, replace=False)
        idx.sort()
        pts = cloud[idx]
    else:
        pts = cloud
    
    pts_norm = (pts - pts.mean(axis=0)) / (pts.std(axis=0) + 1e-10)
    base_dist = squareform(pdist(pts_norm, 'euclidean'))
    
    print(f"\n  [{name}] 稳定性扫描...")
    
    sigmas = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    
    try:
        base_result = ripser(base_dist, distance_matrix=True, maxdim=1, thresh=2.0)
        base_dgm1 = base_result['dgms'][1] if len(base_result['dgms']) > 1 else np.array([])
    except:
        continue
    
    stab = []
    for sigma in sigmas:
        distances = []
        for trial in range(5):
            noise = np.random.normal(0, sigma, pts_norm.shape)
            noisy_pts = pts_norm + noise
            noisy_dist = squareform(pdist(noisy_pts, 'euclidean'))
            
            try:
                noisy_result = ripser(noisy_dist, distance_matrix=True, maxdim=1, thresh=2.0)
                noisy_dgm1 = noisy_result['dgms'][1] if len(noisy_result['dgms']) > 1 else np.array([])
                
                # 简化: 比较β₁特征数量
                base_finite = base_dgm1[np.isfinite(base_dgm1[:, 1] - base_dgm1[:, 0])]
                noisy_finite = noisy_dgm1[np.isfinite(noisy_dgm1[:, 1] - noisy_dgm1[:, 0])]
                
                n_diff = abs(len(base_finite) - len(noisy_finite))
                distances.append(n_diff)
            except:
                distances.append(-1)
        
        mean_diff = np.mean([d for d in distances if d >= 0]) if any(d >= 0 for d in distances) else -1
        stab.append({'sigma': sigma, 'mean_beta1_diff': float(mean_diff)})
        print(f"    σ={sigma:.3f}: Δβ₁={mean_diff:.1f}")
    
    stability_results[name] = stab

# ============================================================
# [5] 与CCM概念空间对比
# ============================================================
print("\n[5/6] 与CCM概念空间对比...")

# CCM参考值（来自今天的分析）
ccm_ref = {
    'n_points': 500,
    'n_dims': 23,
    'beta0': 500,
    'beta1': 229,
    'beta2': 255,
    'chi': 526,
    'beta1_median_lifetime': 0.0160,
    'sigma_c': 0.015,
}

print("\n" + "=" * 60)
print("对比表: CCM概念空间 vs 黎曼零点")
print("=" * 60)
print(f"\nCCM概念空间: 500点 x 23维")
print(f"  β₀={ccm_ref['beta0']}, β₁={ccm_ref['beta1']}, β₂={ccm_ref['beta2']}, χ={ccm_ref['chi']}")
print(f"  β₁寿命中位数: {ccm_ref['beta1_median_lifetime']}")
print(f"  σ_c(相变): {ccm_ref['sigma_c']}")

print(f"\n{'嵌入方式':<20} {'β₀':>5} {'β₁':>5} {'β₂':>5} {'χ':>6} {'β₁寿命中位数':>14}")
print("-" * 65)

for name, res in results.items():
    if res is None:
        continue
    b = res['betti']
    lt = res['lifetimes']
    med_str = f"{lt[1]['median']:.6f}" if lt[1] else "N/A"
    print(f"{name:<20} {b[0]:>5} {b[1]:>5} {b[2]:>5} {res['chi']:>6} {med_str:>14}")

# ============================================================
# [6] 关键判定
# ============================================================
print("\n[6/6] 关键判定...")

verdicts = []

# 判定1: 黎曼零点是否有非平凡拓扑结构？
for name, res in results.items():
    if res is None:
        continue
    if res['betti'][1] > 0:
        verdicts.append(f"  ✅ {name}: 存在β₁={res['betti'][1]}个有限寿命空洞 → 非平凡拓扑结构")

# 判定2: 是否有类似CCM的相变？
for name, stab in stability_results.items():
    if not stab:
        continue
    # 找相变点
    for i in range(1, len(stab)):
        if stab[i]['mean_beta1_diff'] > stab[i-1]['mean_beta1_diff'] * 2 and stab[i-1]['mean_beta1_diff'] >= 0:
            verdicts.append(f"  ✅ {name}: 可能在σ≈{stab[i]['sigma']}处有相变")
            break

# 判定3: 寿命中位数与CCM的σ_c比较
for name, res in results.items():
    if res is None or res['lifetimes'][1] is None:
        continue
    med = res['lifetimes'][1]['median']
    ratio = ccm_ref['sigma_c'] / med if med > 0 else float('inf')
    if 0.5 < ratio < 2.0:
        verdicts.append(f"  ✅ {name}: β₁寿命中位数{med:.6f}与CCM σ_c(0.015)在同一量级 (比值{ratio:.2f})")

print("\n" + "=" * 60)
print("判定结果")
print("=" * 60)
if verdicts:
    for v in verdicts:
        print(v)
else:
    print("  未发现显著对应关系")

# 保存报告
report = {
    'ccm_reference': ccm_ref,
    'riemann_embeddings': {},
    'stability': {},
    'verdicts': verdicts,
}
for name, res in results.items():
    if res:
        report['riemann_embeddings'][name] = {
            'n_points': res['n_points'],
            'n_dims': res['n_dims'],
            'betti': res['betti'],
            'chi': res['chi'],
            'lifetimes': {str(k): v for k, v in res['lifetimes'].items() if v is not None},
        }
for name, stab in stability_results.items():
    report['stability'][name] = stab

with open('riemann_topology_report.json', 'w') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print(f"\n报告保存: riemann_topology_report.json")

print("\n" + "=" * 60)
print("完成!")
print("=" * 60)
