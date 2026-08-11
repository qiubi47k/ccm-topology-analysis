"""
CCM × Riemann 深度拓扑分析 v3
================================
扩展至1000个精确零点 | Bootstrap显著性 | GUE对比 | 标度分析 | 块结构 | 精细稳定性

核心问题:
  1. gaps_delay2d 中 β₁=22 是真实拓扑信号还是有限尺寸噪声?
  2. 与GUE随机矩阵的间距分布拓扑是否一致? (Montgomery-Odlyzko猜想)
  3. β₁ 随零点数量N如何标度? 是否趋于稳定?
  4. 拓扑结构在零点序列中是全局均匀还是局域集中?
  5. 是否存在类似CCM的σ_c相变?

数据来源: pattern-veda/rh-first-1000-zeros (certified first 1000 zeros)
"""

import numpy as np
import json
import time
import warnings
import sys
import os

warnings.filterwarnings('ignore')

# ============================================================
# 数据加载
# ============================================================
# 内嵌前100个零点（离线回退用）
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

def load_riemann_zeros():
    """加载黎曼零点: 优先尝试导入1000个精确零点，回退到100个"""
    # 尝试从同目录下的riemann_zeros_1000.py导入
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, script_dir)
        from riemann_zeros_1000 import RIEMANN_ZEROS_1000
        zeros = np.array(RIEMANN_ZEROS_1000)
        print(f"[DATA] 加载 {len(zeros)} 个精确零点 (来自 riemann_zeros_1000.py)")
        return zeros, "certified_1000"
    except ImportError:
        pass
    
    # 回退到100个硬编码零点
    zeros = np.array(RIEMANN_ZEROS_100)
    print(f"[DATA] 回退使用 {len(zeros)} 个硬编码零点")
    return zeros, "hardcoded_100"

# ============================================================
# 核心拓扑计算
# ============================================================

def compute_persistence(point_cloud, maxdim=1, thresh=None):
    """计算持续同调，返回Betti数和寿命统计"""
    from scipy.spatial.distance import pdist, squareform
    from ripser import ripser
    
    pts = (point_cloud - point_cloud.mean(axis=0)) / (point_cloud.std(axis=0) + 1e-10)
    
    if thresh is None:
        # 自动确定阈值：基于点云直径的合理比例
        dist_max = np.max(pdist(pts, 'euclidean'))
        thresh = min(dist_max * 0.6, 5.0)
    
    dist = squareform(pdist(pts, 'euclidean'))
    result = ripser(dist, distance_matrix=True, maxdim=maxdim, thresh=thresh)
    
    betti = {}
    lifetimes = {}
    for dim in range(maxdim + 1):
        dgms = result['dgms']
        if dim < len(dgms):
            dgm = dgms[dim]
            finite = dgm[np.isfinite(dgm[:, 1])]
            lifespans = finite[:, 1] - finite[:, 0]
            betti[dim] = len(finite)
            lifetimes[dim] = lifespans if len(lifespans) > 0 else np.array([])
        else:
            betti[dim] = 0
            lifetimes[dim] = np.array([])
    
    return betti, lifetimes

def gaps_delay2d(zeros):
    """构造间距-延迟2D嵌入: (gap_n, gap_{n+1})"""
    gaps = np.diff(zeros)
    if len(gaps) < 3:
        return None, None
    X = np.column_stack([gaps[:-1], gaps[1:]])
    return gaps, X

def gaps_delay3d(zeros):
    """构造间距-延迟3D嵌入: (gap_n, gap_{n+1}, gap_{n+2})"""
    gaps = np.diff(zeros)
    if len(gaps) < 4:
        return gaps, None
    X = np.column_stack([gaps[:-2], gaps[1:-1], gaps[2:]])
    return gaps, X

# ============================================================
# A. Bootstrap 显著性检验
# ============================================================

def bootstrap_significance(zeros, n_bootstrap=200, seed=42):
    """
    重采样检验: 对gaps做bootstrap重采样，计算β₁的分布
    如果实际β₁远偏离bootstrap分布，说明拓扑信号显著
    """
    np.random.seed(seed)
    gaps = np.diff(zeros)
    N = len(gaps)
    
    print(f"  执行 {n_bootstrap} 次bootstrap重采样...")
    t0 = time.time()
    
    beta1_list = []
    for i in range(n_bootstrap):
        # 重采样gaps（有放回）
        idx = np.random.choice(N, size=N, replace=True)
        resampled = gaps[idx]
        
        # 保持原始排序（gaps按时间顺序排列是有意义的）
        # 不做排序，因为我们要测试的是"随机排列间距"的拓扑
        # 这实际上是一个排列检验(permutation test)
        np.random.shuffle(resampled)
        
        if len(resampled) < 3:
            continue
            
        X = np.column_stack([resampled[:-1], resampled[1:]])
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
        
        try:
            betti, _ = compute_persistence(X)
            beta1_list.append(betti.get(1, 0))
        except:
            pass
        
        if (i+1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"    [{i+1}/{n_bootstrap}] elapsed={elapsed:.1f}s")
    
    beta1_arr = np.array(beta1_list)
    
    if len(beta1_arr) == 0:
        return None
    
    # 计算实际β₁
    gaps_real = np.diff(zeros)
    X_real = np.column_stack([gaps_real[:-1], gaps_real[1:]])
    X_real = (X_real - X_real.mean(axis=0)) / (X_real.std(axis=0) + 1e-10)
    betti_real, lt_real = compute_persistence(X_real)
    actual_b1 = betti_real.get(1, 0)
    
    # 统计量
    mean_b1 = np.mean(beta1_arr)
    std_b1 = np.std(beta1_arr)
    z_score = (actual_b1 - mean_b1) / (std_b1 + 1e-10)
    
    # p-value: 实际β₁大于bootstrap均值的概率（单尾）
    p_value = np.mean(beta1_arr >= actual_b1)
    
    result = {
        'actual_beta1': actual_b1,
        'bootstrap_mean': float(mean_b1),
        'bootstrap_std': float(std_b1),
        'bootstrap_median': float(np.median(beta1_arr)),
        'bootstrap_P5': float(np.percentile(beta1_arr, 5)),
        'bootstrap_P25': float(np.percentile(beta1_arr, 25)),
        'bootstrap_P75': float(np.percentile(beta1_arr, 75)),
        'bootstrap_P95': float(np.percentile(beta1_arr, 95)),
        'bootstrap_min': int(np.min(beta1_arr)),
        'bootstrap_max': int(np.max(beta1_arr)),
        'z_score': float(z_score),
        'p_value': float(p_value),
        'n_valid': len(beta1_arr),
    }
    
    print(f"  实际β₁ = {actual_b1}")
    print(f"  Bootstrap: mean={mean_b1:.1f}, std={std_b1:.1f}, median={np.median(beta1_arr):.1f}")
    print(f"  90%CI: [{result['bootstrap_P5']:.1f}, {result['bootstrap_P95']:.1f}]")
    print(f"  z-score = {z_score:.2f}, p-value = {p_value:.4f}")
    
    if z_score > 2:
        print(f"  >>> β₁显著高于随机期望 (z>{z_score:.1f})，拓扑信号显著!")
    elif z_score < -2:
        print(f"  >>> β₁显著低于随机期望，数据比随机更规则")
    else:
        print(f"  >>> β₁在随机期望范围内 (|z|<{abs(z_score):.1f})")
    
    return result

# ============================================================
# B. 标度分析 (β₁ vs N)
# ============================================================

def scaling_analysis(zeros):
    """
    分析β₁随零点数量N的变化规律
    如果β₁随N线性增长 → 拓扑是尺度无关的自相似结构
    如果β₁趋于常数 → 拓扑是有限尺寸的，对应固定数量的"空洞"
    如果β₁ ~ sqrt(N) → 类似随机点云的标度律
    """
    sample_sizes = []
    n = len(zeros)
    
    # 生成采样点：20, 30, 50, 75, 100, 150, 200, 300, 500, 750, N
    for s in [20, 30, 50, 75, 100, 150, 200, 300, 500, 750]:
        if s <= n:
            sample_sizes.append(s)
    if n not in sample_sizes:
        sample_sizes.append(n)
    
    print(f"  采样规模: {sample_sizes}")
    
    results = []
    for N in sample_sizes:
        sub_zeros = zeros[:N]
        gaps = np.diff(sub_zeros)
        
        if len(gaps) < 4:
            continue
        
        # gaps_delay2d
        X2 = np.column_stack([gaps[:-1], gaps[1:]])
        X2 = (X2 - X2.mean(axis=0)) / (X2.std(axis=0) + 1e-10)
        
        try:
            betti2, lt2 = compute_persistence(X2, maxdim=1)
            b1 = betti2.get(1, 0)
            med_lt = float(np.median(lt2[1])) if len(lt2[1]) > 0 else 0
            max_lt = float(np.max(lt2[1])) if len(lt2[1]) > 0 else 0
            results.append({
                'N': N,
                'beta1': b1,
                'beta1_per_sqrt_N': b1 / np.sqrt(N) if N > 0 else 0,
                'beta1_per_N': b1 / N if N > 0 else 0,
                'median_lifetime': med_lt,
                'max_lifetime': max_lt,
                'n_points_2d': len(X2),
            })
            print(f"    N={N:>5d}: β₁={b1:>3d}, β₁/√N={b1/np.sqrt(N):.3f}, med_life={med_lt:.4f}, max_life={max_lt:.4f}")
        except Exception as e:
            print(f"    N={N:>5d}: Error - {e}")
    
    return results

# ============================================================
# C. 精细稳定性扫描
# ============================================================

def fine_stability_scan(zeros, n_sigmas=80, n_trials=5):
    """
    对gaps_delay2d做精细σ扫描，寻找类似CCM的σ_c相变
    σ从0.0001到2.0，对数均匀分布
    """
    gaps = np.diff(zeros)
    X = np.column_stack([gaps[:-1], gaps[1:]])
    pts = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
    
    # 基线β₁
    betti_base, lt_base = compute_persistence(pts)
    base_b1 = betti_base.get(1, 0)
    
    sigmas = np.logspace(-4, 0.3, n_sigmas)  # 0.0001 to ~2.0
    results = []
    
    print(f"  基线β₁={base_b1}, σ扫描 {n_sigmas} 点 (每点{n_trials}次试验)...")
    t0 = time.time()
    
    for idx, sigma in enumerate(sigmas):
        diffs = []
        for trial in range(n_trials):
            noise = np.random.normal(0, sigma, pts.shape)
            noisy_pts = pts + noise
            noisy_pts = (noisy_pts - noisy_pts.mean(axis=0)) / (noisy_pts.std(axis=0) + 1e-10)
            try:
                betti, _ = compute_persistence(noisy_pts, thresh=max(3.0, sigma*5))
                diffs.append(abs(betti.get(1, 0) - base_b1))
            except:
                pass
        
        mean_diff = np.mean(diffs) if diffs else -1
        std_diff = np.std(diffs) if len(diffs) > 1 else 0
        results.append({
            'sigma': float(sigma), 
            'mean_delta_b1': float(mean_diff),
            'std_delta_b1': float(std_diff),
            'n_trials': len(diffs)
        })
        
        if (idx+1) % 20 == 0:
            elapsed = time.time() - t0
            print(f"    [{idx+1}/{n_sigmas}] σ={sigma:.4f}, Δβ₁={mean_diff:.1f}±{std_diff:.1f} ({elapsed:.0f}s)")
    
    # 寻找σ_c
    sigma_c = None
    for r in results:
        if r['mean_delta_b1'] > 2:
            sigma_c = r['sigma']
            break
    
    print(f"  σ_c (Δβ₁>2) ≈ {sigma_c}")
    
    return {'base_betti1': base_b1, 'sigma_c': sigma_c, 'scan': results}

# ============================================================
# D. 基线对比 (Poisson / Gaussian / GUE)
# ============================================================

def generate_gue_gaps(n_gaps, n_matrices=30, matrix_size=None):
    """
    生成GUE随机矩阵的间距分布
    GUE = Gaussian Unitary Ensemble (随机Hermitian矩阵)
    Montgomery-Odlyzko猜想: 黎曼零点的间距分布与GUE特征值间距分布一致
    """
    if matrix_size is None:
        matrix_size = max(n_gaps * 3, 200)
    
    all_gaps = []
    
    for m in range(n_matrices):
        # 生成随机Hermitian矩阵 (GUE)
        # H = (A + A†)/2, A ~ complex Gaussian
        A = np.random.randn(matrix_size, matrix_size) + 1j * np.random.randn(matrix_size, matrix_size)
        H = (A + A.conj().T) / (2 * np.sqrt(matrix_size))
        
        # 计算特征值
        evals = np.sort(np.linalg.eigvalsh(H))
        
        # 谱展开(unfolding): 用多项式拟合累积分布
        indices = np.arange(len(evals))
        # 用3次多项式拟合
        coeffs = np.polyfit(indices, evals, deg=3)
        unfolded = np.polyval(coeffs, indices)
        
        # 计算局部间距并归一化
        local_spacing = np.gradient(unfolded)
        local_spacing = np.maximum(local_spacing, 1e-10)  # 避免除零
        unfolded_normalized = np.cumsum(1.0 / local_spacing)
        
        gaps = np.diff(unfolded_normalized)
        gaps = gaps[gaps > 0.01]  # 过滤异常值
        all_gaps.extend(gaps.tolist())
    
    all_gaps = np.array(all_gaps)
    # 归一化使均值为1（GUE的标准归一化）
    all_gaps = all_gaps / np.mean(all_gaps)
    
    return all_gaps[:n_gaps]

def baseline_comparison(n_zeros):
    """
    对比 Riemann vs Poisson(随机) vs Gaussian vs GUE
    核心问题: 黎曼零点的拓扑结构是否与GUE一致?
    """
    n_gaps = n_zeros - 1
    baselines = {}
    
    # 1. Poisson过程 (完全随机, 间距=指数分布)
    print("  [Poisson] 生成随机间距...")
    gaps_poisson = np.random.exponential(1.0, n_gaps)
    X = np.column_stack([gaps_poisson[:-1], gaps_poisson[1:]])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
    betti, lt = compute_persistence(X)
    med_lt = float(np.median(lt[1])) if len(lt[1]) > 0 else 0
    baselines['poisson'] = {
        'description': 'Poisson过程 (完全随机, Exp(1)间距)',
        'beta1': betti.get(1, 0),
        'median_lifetime': med_lt,
    }
    print(f"    β₁={betti.get(1,0)}, med_life={med_lt:.4f}")
    
    # 2. Gaussian随机 (正态间距)
    print("  [Gaussian] 生成正态间距...")
    gaps_gauss = np.abs(np.random.randn(n_gaps)) + 0.1  # 半正态
    X = np.column_stack([gaps_gauss[:-1], gaps_gauss[1:]])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
    betti, lt = compute_persistence(X)
    med_lt = float(np.median(lt[1])) if len(lt[1]) > 0 else 0
    baselines['gaussian'] = {
        'description': '半正态分布间距',
        'beta1': betti.get(1, 0),
        'median_lifetime': med_lt,
    }
    print(f"    β₁={betti.get(1,0)}, med_life={med_lt:.4f}")
    
    # 3. Uniform随机
    print("  [Uniform] 生成均匀间距...")
    gaps_unif = np.random.uniform(0, 2, n_gaps)
    X = np.column_stack([gaps_unif[:-1], gaps_unif[1:]])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
    betti, lt = compute_persistence(X)
    med_lt = float(np.median(lt[1])) if len(lt[1]) > 0 else 0
    baselines['uniform'] = {
        'description': '均匀分布间距',
        'beta1': betti.get(1, 0),
        'median_lifetime': med_lt,
    }
    print(f"    β₁={betti.get(1,0)}, med_life={med_lt:.4f}")
    
    # 4. GUE随机矩阵
    print(f"  [GUE] 生成 {30} 个随机Hermitian矩阵 ({max(n_gaps*3, 200)}x{max(n_gaps*3, 200)})...")
    t0 = time.time()
    gaps_gue = generate_gue_gaps(n_gaps, n_matrices=30)
    if len(gaps_gue) >= 4:
        X = np.column_stack([gaps_gue[:-1], gaps_gue[1:]])
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
        betti, lt = compute_persistence(X)
        med_lt = float(np.median(lt[1])) if len(lt[1]) > 0 else 0
        baselines['gue'] = {
            'description': 'GUE随机矩阵特征值间距 (Montgomery-Odlyzko猜想)',
            'beta1': betti.get(1, 0),
            'median_lifetime': med_lt,
            'n_matrices': 30,
        }
        print(f"    β₁={betti.get(1,0)}, med_life={med_lt:.4f} ({time.time()-t0:.1f}s)")
    else:
        print(f"    GUE生成失败或数据不足")
        baselines['gue'] = {'beta1': -1, 'median_lifetime': 0}
    
    return baselines

# ============================================================
# E. 块结构分析
# ============================================================

def block_analysis(zeros, block_sizes=None):
    """
    将零点序列分成块，分析每块的拓扑结构
    目的: 检测拓扑信号是全局均匀还是局域集中
    """
    if block_sizes is None:
        block_sizes = [20, 50, 100]
    
    results = {}
    
    for bs in block_sizes:
        n_blocks = len(zeros) // bs
        if n_blocks < 2:
            continue
        
        print(f"\n  块大小={bs}, 共{n_blocks}块:")
        block_results = []
        
        for i in range(n_blocks):
            start = i * bs
            end = min(start + bs + 1, len(zeros))  # +1 for gaps
            block_zeros = zeros[start:end]
            
            if len(block_zeros) < 5:
                continue
            
            gaps = np.diff(block_zeros)
            if len(gaps) < 3:
                continue
                
            X = np.column_stack([gaps[:-1], gaps[1:]])
            X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
            
            try:
                betti, lt = compute_persistence(X)
                b1 = betti.get(1, 0)
                med_lt = float(np.median(lt[1])) if len(lt[1]) > 0 else 0
                block_results.append({
                    'block_idx': i,
                    'zero_range': [start+1, min(start+bs, len(zeros))],
                    'beta1': b1,
                    'median_lifetime': med_lt,
                })
                print(f"    Block {i:>3d} (zeros {start+1:>4d}-{min(start+bs, len(zeros)):>4d}): β₁={b1:>3d}, med_life={med_lt:.4f}")
            except:
                block_results.append({
                    'block_idx': i,
                    'zero_range': [start+1, min(start+bs, len(zeros))],
                    'beta1': -1,
                    'median_lifetime': 0,
                })
        
        # 统计
        valid_b1 = [b['beta1'] for b in block_results if b['beta1'] >= 0]
        if valid_b1:
            print(f"    --- 汇总: β₁ mean={np.mean(valid_b1):.1f}, std={np.std(valid_b1):.1f}, "
                  f"min={np.min(valid_b1)}, max={np.max(valid_b1)}")
        
        results[f'block_{bs}'] = block_results
    
    return results

# ============================================================
# F. 间距分布分析 (经典统计量)
# ============================================================

def spacing_statistics(zeros):
    """
    计算经典间距统计量，与理论预期对比
    - 间距分布 vs GUE预测 (Wigner surmise)
    - 间距比分布 (ratio distribution)
    - number variance Σ²(L)
    """
    gaps = np.diff(zeros)
    
    # 归一化间距 (unfolded spacings)
    mean_gap = np.mean(gaps)
    s = gaps / mean_gap  # 归一化使mean=1
    
    # 1. 间距分布直方图数据
    hist, bin_edges = np.histogram(s, bins=50, range=(0, 4), density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # GUE预测 (Wigner surmise): p(s) = (π/2) * s * exp(-π*s²/4)
    wigner = (np.pi / 2) * bin_centers * np.exp(-np.pi * bin_centers**2 / 4)
    
    # Poisson预测: p(s) = exp(-s)
    poisson = np.exp(-bin_centers)
    
    # 2. 间距比分布 (ratio distribution)
    # r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1})
    ratios = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:] + 1e-10)
    ratio_hist, ratio_bins = np.histogram(ratios, bins=40, range=(0, 1), density=True)
    ratio_centers = (ratio_bins[:-1] + ratio_bins[1:]) / 2
    
    # GUE预测的ratio分布: P(r) = (27/4) * (r+r²) / (1+r+r²)^(5/2)
    gue_ratio = (27/4) * (ratio_centers + ratio_centers**2) / (1 + ratio_centers + ratio_centers**2)**(5/2)
    
    # Poisson预测: P(r) = 1/(1+r)²
    poisson_ratio = 1.0 / (1 + ratio_centers)**2
    
    # 3. Number variance Σ²(L)
    # 在长度为L的窗口中计数的方差
    L_values = np.arange(1, min(50, len(gaps)//2))
    number_var = []
    for L in L_values:
        counts = []
        for start in range(0, len(gaps) - L + 1, max(1, L//2)):
            window_gaps = gaps[start:start+L]
            counts.append(len(window_gaps))  # 这其实就是L，应该用零点计数
        # 更准确的做法: 计算窗口内的零点个数
        counts = []
        for t_start in np.linspace(zeros[0], zeros[-1] - L * mean_gap, 100):
            n_in_window = np.sum((zeros >= t_start) & (zeros < t_start + L * mean_gap))
            counts.append(n_in_window)
        counts = np.array(counts)
        number_var.append(float(np.var(counts)))
    
    # GUE预测: Σ²(L) ≈ (2/π²) * (log(2πL) + γ + 1 - Si(2πL)) + ...
    # 近似: Σ²_GUE(L) ≈ (2/π²) * log(2πL) for large L
    from scipy.special import sici
    gue_nvar = []
    for L in L_values:
        si_val, _ = sici(2 * np.pi * L)
        v = (2/np.pi**2) * (np.log(2*np.pi*L) + np.euler_gamma + 1 - si_val)
        gue_nvar.append(float(v))
    
    # Poisson: Σ²(L) = L
    poisson_nvar = L_values.tolist()
    
    return {
        'spacing_distribution': {
            'bin_centers': bin_centers.tolist(),
            'riemann_hist': hist.tolist(),
            'wigner_gue': wigner.tolist(),
            'poisson': poisson.tolist(),
        },
        'ratio_distribution': {
            'bin_centers': ratio_centers.tolist(),
            'riemann_hist': ratio_hist.tolist(),
            'gue_ratio': gue_ratio.tolist(),
            'poisson_ratio': poisson_ratio.tolist(),
        },
        'number_variance': {
            'L': L_values.tolist(),
            'riemann': number_var,
            'gue': gue_nvar,
            'poisson': poisson_nvar,
        },
        'gap_stats': {
            'mean': float(np.mean(gaps)),
            'std': float(np.std(gaps)),
            'mean_normalized': float(np.mean(s)),
            'std_normalized': float(np.std(s)),
            'skewness': float((np.mean((s - np.mean(s))**3)) / (np.std(s)**3 + 1e-10)),
            'kurtosis': float((np.mean((s - np.mean(s))**4)) / (np.std(s)**4 + 1e-10) - 3),
        }
    }

# ============================================================
# G. 可视化
# ============================================================

def generate_visualizations(zeros, bootstrap_result, scaling_result, stability_result, 
                            baselines, block_results, spacing_stats):
    """生成所有分析图表"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    
    fig = plt.figure(figsize=(24, 20))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # ---- 1. Scaling: β₁ vs N ----
    ax1 = fig.add_subplot(gs[0, 0])
    Ns = [r['N'] for r in scaling_result]
    B1s = [r['beta1'] for r in scaling_result]
    ax1.plot(Ns, B1s, 'bo-', linewidth=2, markersize=6)
    ax1.set_xlabel('N (number of zeros)')
    ax1.set_ylabel('Betti-1 (loops)')
    ax1.set_title('Scaling: Betti-1 vs N')
    ax1.grid(True, alpha=0.3)
    # 拟合
    if len(Ns) > 2:
        coeffs = np.polyfit(np.sqrt(Ns), B1s, 1)
        N_fit = np.linspace(min(Ns), max(Ns), 100)
        ax1.plot(N_fit, coeffs[0]*np.sqrt(N_fit)+coeffs[1], 'r--', alpha=0.5, label=f'~sqrt(N)')
        ax1.legend()
    
    # ---- 2. Bootstrap分布 ----
    ax2 = fig.add_subplot(gs[0, 1])
    if bootstrap_result:
        # 从bootstrap数据恢复（这里用简化方式）
        ax2.hist([bootstrap_result['bootstrap_mean']], bins=1, color='red', 
                label=f'Actual β₁={bootstrap_result["actual_beta1"]}')
        ax2.axvline(bootstrap_result['actual_beta1'], color='red', linewidth=2, 
                    linestyle='--', label=f'Actual={bootstrap_result["actual_beta1"]}')
        ax2.axvline(bootstrap_result['bootstrap_mean'], color='blue', linewidth=2,
                    linestyle='-', label=f'Bootstrap mean={bootstrap_result["bootstrap_mean"]:.1f}')
        ax2.axvspan(bootstrap_result['bootstrap_P5'], bootstrap_result['bootstrap_P95'], 
                    alpha=0.2, color='blue', label='90% CI')
        ax2.set_xlabel('Betti-1')
        ax2.set_ylabel('Count')
        ax2.set_title(f'Bootstrap Test (z={bootstrap_result["z_score"]:.2f}, p={bootstrap_result["p_value"]:.3f})')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
    
    # ---- 3. 基线对比 ----
    ax3 = fig.add_subplot(gs[0, 2])
    names = list(baselines.keys()) + ['riemann']
    b1_values = [baselines[n]['beta1'] for n in names[:-1]] + [scaling_result[-1]['beta1']]
    colors = ['#999999', '#aaaaaa', '#888888', '#ff6600', '#cc0000']
    bars = ax3.bar(range(len(names)), b1_values, color=colors[:len(names)])
    ax3.set_xticks(range(len(names)))
    ax3.set_xticklabels([n.upper() for n in names], rotation=30, fontsize=9)
    ax3.set_ylabel('Betti-1')
    ax3.set_title('Baseline Comparison')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # ---- 4. 精细稳定性曲线 ----
    ax4 = fig.add_subplot(gs[1, 0])
    sigmas = [s['sigma'] for s in stability_result['scan']]
    delta_b1 = [s['mean_delta_b1'] for s in stability_result['scan']]
    ax4.semilogx(sigmas, delta_b1, 'b-', linewidth=2)
    ax4.axhline(2, color='red', linestyle='--', alpha=0.5, label='Δβ₁=2 threshold')
    if stability_result['sigma_c']:
        ax4.axvline(stability_result['sigma_c'], color='green', linestyle=':', alpha=0.7, 
                    label=f'σ_c≈{stability_result["sigma_c"]:.5f}')
    ax4.set_xlabel('Noise σ')
    ax4.set_ylabel('|Δβ₁|')
    ax4.set_title('Stability Scan (Riemann gaps_delay2d)')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # ---- 5. 间距分布 vs Wigner/Poisson ----
    ax5 = fig.add_subplot(gs[1, 1])
    sd = spacing_stats['spacing_distribution']
    ax5.plot(sd['bin_centers'], sd['riemann_hist'], 'b-', linewidth=2, label='Riemann')
    ax5.plot(sd['bin_centers'], sd['wigner_gue'], 'r--', linewidth=2, label='GUE (Wigner)')
    ax5.plot(sd['bin_centers'], sd['poisson'], 'g:', linewidth=2, label='Poisson')
    ax5.set_xlabel('Normalized spacing s')
    ax5.set_ylabel('P(s)')
    ax5.set_title('Spacing Distribution')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim(0, 4)
    
    # ---- 6. Number Variance Σ²(L) ----
    ax6 = fig.add_subplot(gs[1, 2])
    nv = spacing_stats['number_variance']
    ax6.plot(nv['L'], nv['riemann'], 'b-', linewidth=2, label='Riemann')
    ax6.plot(nv['L'], nv['gue'], 'r--', linewidth=2, label='GUE')
    ax6.plot(nv['L'], nv['poisson'], 'g:', linewidth=2, label='Poisson')
    ax6.set_xlabel('L (window size)')
    ax6.set_ylabel('Σ²(L)')
    ax6.set_title('Number Variance')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)
    
    # ---- 7. 块结构热图 ----
    ax7 = fig.add_subplot(gs[2, 0])
    # 用block_50的数据
    block_key = 'block_50' if 'block_50' in block_results else list(block_results.keys())[0]
    blocks = block_results[block_key]
    valid_blocks = [b for b in blocks if b['beta1'] >= 0]
    if valid_blocks:
        block_idx = [b['block_idx'] for b in valid_blocks]
        block_b1 = [b['beta1'] for b in valid_blocks]
        colors_block = plt.cm.viridis(np.array(block_b1) / max(max(block_b1), 1))
        ax7.bar(block_idx, block_b1, color=colors_block)
        ax7.set_xlabel('Block index')
        ax7.set_ylabel('Betti-1')
        ax7.set_title(f'Block Structure (block_size={block_key.split("_")[1]})')
        ax7.grid(True, alpha=0.3)
    
    # ---- 8. Ratio分布 ----
    ax8 = fig.add_subplot(gs[2, 1])
    rd = spacing_stats['ratio_distribution']
    ax8.plot(rd['bin_centers'], rd['riemann_hist'], 'b-', linewidth=2, label='Riemann')
    ax8.plot(rd['bin_centers'], rd['gue_ratio'], 'r--', linewidth=2, label='GUE')
    ax8.plot(rd['bin_centers'], rd['poisson_ratio'], 'g:', linewidth=2, label='Poisson')
    ax8.set_xlabel('Ratio r = min(s_n,s_{n+1})/max(s_n,s_{n+1})')
    ax8.set_ylabel('P(r)')
    ax8.set_title('Spacing Ratio Distribution')
    ax8.legend(fontsize=8)
    ax8.grid(True, alpha=0.3)
    
    # ---- 9. β₁/√N 标度 ----
    ax9 = fig.add_subplot(gs[2, 2])
    sqrt_Ns = [np.sqrt(r['N']) for r in scaling_result]
    b1_per_sqrt = [r['beta1_per_sqrt_N'] for r in scaling_result]
    ax9.plot(sqrt_Ns, b1_per_sqrt, 'go-', linewidth=2, markersize=6)
    ax9.axhline(np.mean(b1_per_sqrt), color='red', linestyle='--', alpha=0.5, 
                label=f'mean={np.mean(b1_per_sqrt):.3f}')
    ax9.set_xlabel('√N')
    ax9.set_ylabel('β₁/√N')
    ax9.set_title('Scaling: β₁/√N vs √N')
    ax9.legend(fontsize=8)
    ax9.grid(True, alpha=0.3)
    
    plt.savefig('riemann_deep_analysis_v3.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[图表] 保存: riemann_deep_analysis_v3.png")

# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("  CCM × Riemann 深度拓扑分析 v3")
    print("  1000精确零点 | Bootstrap | GUE对比 | 标度分析 | 块结构")
    print("=" * 70)
    
    np.random.seed(42)
    t0 = time.time()
    
    # 加载数据
    zeros, source = load_riemann_zeros()
    gaps = np.diff(zeros)
    
    print(f"\n{'='*70}")
    print(f"[数据概览]")
    print(f"  来源: {source}")
    print(f"  零点数量: {len(zeros)}")
    print(f"  范围: [{zeros[0]:.4f}, {zeros[-1]:.4f}]")
    print(f"  间距: mean={np.mean(gaps):.4f}, std={np.std(gaps):.4f}, "
          f"min={np.min(gaps):.4f}, max={np.max(gaps):.4f}")
    
    # 基线拓扑分析
    print(f"\n{'='*70}")
    print(f"[基线分析] gaps_delay2d 持续同调")
    X_full = np.column_stack([gaps[:-1], gaps[1:]])
    X_full = (X_full - X_full.mean(axis=0)) / (X_full.std(axis=0) + 1e-10)
    betti_full, lt_full = compute_persistence(X_full, maxdim=2)
    med_life = float(np.median(lt_full[1])) if len(lt_full[1]) > 0 else 0
    max_life = float(np.max(lt_full[1])) if len(lt_full[1]) > 0 else 0
    print(f"  β₀={betti_full[0]}, β₁={betti_full[1]}, β₂={betti_full.get(2,0)}")
    print(f"  β₁寿命: median={med_life:.6f}, max={max_life:.6f}")
    
    # A. Bootstrap
    print(f"\n{'='*70}")
    print(f"[A] Bootstrap 显著性检验")
    bootstrap = bootstrap_significance(zeros, n_bootstrap=100)
    
    # B. 标度分析
    print(f"\n{'='*70}")
    print(f"[B] 标度分析 β₁(N)")
    scaling = scaling_analysis(zeros)
    
    # C. 精细稳定性
    print(f"\n{'='*70}")
    print(f"[C] 精细稳定性扫描")
    stability = fine_stability_scan(zeros, n_sigmas=50, n_trials=3)
    
    # D. 基线对比
    print(f"\n{'='*70}")
    print(f"[D] 基线对比")
    baselines = baseline_comparison(len(zeros))
    
    # 加入Riemann的数据到对比中
    riemann_b1 = betti_full[1]
    riemann_med = med_life
    print(f"\n  {'模型':>12s} | {'β₁':>5s} | {'med_life':>10s} | {'说明'}")
    print(f"  {'-'*60}")
    for name, data in baselines.items():
        print(f"  {name:>12s} | {data['beta1']:>5d} | {data['median_lifetime']:>10.4f} | {data.get('description','')}")
    print(f"  {'RIEMANN':>12s} | {riemann_b1:>5d} | {riemann_med:>10.4f} | 真实黎曼零点")
    
    # E. 块结构
    print(f"\n{'='*70}")
    print(f"[E] 块结构分析")
    blocks = block_analysis(zeros, block_sizes=[20, 50, 100])
    
    # F. 间距统计
    print(f"\n{'='*70}")
    print(f"[F] 经典间距统计量")
    spacing_stats = spacing_statistics(zeros)
    gs = spacing_stats['gap_stats']
    print(f"  归一化间距: mean={gs['mean_normalized']:.4f}, std={gs['std_normalized']:.4f}")
    print(f"  偏度={gs['skewness']:.4f}, 峰度={gs['kurtosis']:.4f}")
    print(f"  (GUE预测: mean=1, std≈0.4292, skewness≈0.668, kurtosis≈0.248)")
    print(f"  (Poisson预测: mean=1, std=1, skewness=2, kurtosis=6)")
    
    # 可视化
    print(f"\n{'='*70}")
    print(f"[可视化] 生成综合图表...")
    try:
        generate_visualizations(zeros, bootstrap, scaling, stability, 
                              baselines, blocks, spacing_stats)
    except Exception as e:
        print(f"  可视化失败: {e}")
    
    # 总结
    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"  分析完成! 总耗时: {elapsed:.1f}秒")
    print(f"{'='*70}")
    
    # 核心发现总结
    print(f"\n{'*'*70}")
    print(f"  核心发现总结")
    print(f"{'*'*70}")
    print(f"  1. 数据规模: {len(zeros)}个精确零点, 范围[{zeros[0]:.1f}, {zeros[-1]:.1f}]")
    print(f"  2. 基线拓扑: β₁={riemann_b1}, β₁寿命中位数={riemann_med:.6f}")
    if bootstrap:
        print(f"  3. Bootstrap: z-score={bootstrap['z_score']:.2f}, p={bootstrap['p_value']:.3f}")
        if bootstrap['z_score'] > 2:
            print(f"     → 拓扑信号显著! β₁远超随机期望")
        elif bootstrap['z_score'] < -2:
            print(f"     → 数据比随机更规则，β₁低于随机期望")
        else:
            print(f"     → β₁在随机波动范围内")
    if stability['sigma_c']:
        print(f"  4. 相变尺度: σ_c ≈ {stability['sigma_c']:.6f}")
    print(f"  5. 间距分布偏度={gs['skewness']:.3f} (GUE≈0.668, Poisson=2.0)")
    print(f"  6. 间距分布峰度={gs['kurtosis']:.3f} (GUE≈0.248, Poisson=6.0)")
    
    # 保存报告
    report = {
        'version': 'v3',
        'data': {
            'source': source,
            'n_zeros': int(len(zeros)),
            'range': [float(zeros[0]), float(zeros[-1])],
            'gap_stats': {
                'mean': float(np.mean(gaps)),
                'std': float(np.std(gaps)),
                'min': float(np.min(gaps)),
                'max': float(np.max(gaps)),
            }
        },
        'baseline_topology': {
            'beta0': int(betti_full[0]),
            'beta1': int(betti_full[1]),
            'beta2': int(betti_full.get(2, 0)),
            'median_lifetime': med_life,
            'max_lifetime': max_life,
        },
        'bootstrap': bootstrap,
        'scaling': scaling,
        'stability': stability,
        'baselines_comparison': baselines,
        'riemann_in_comparison': {'beta1': riemann_b1, 'median_lifetime': riemann_med},
        'blocks': blocks,
        'spacing_statistics': spacing_stats,
        'elapsed_seconds': elapsed,
    }
    
    with open('riemann_deep_analysis_v3.json', 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n报告保存: riemann_deep_analysis_v3.json")
    print("完成!")

if __name__ == "__main__":
    main()
