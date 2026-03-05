import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma, comb

# 整数分割とその情報
partitions = [
    {"name": "5", "parts": [5], "s": {5: 1}},
    {"name": "4+1", "parts": [4, 1], "s": {4: 1, 1: 1}},
    {"name": "3+2", "parts": [3, 2], "s": {3: 1, 2: 1}},
    {"name": "3+1+1", "parts": [3, 1, 1], "s": {3: 1, 1: 2}},
    {"name": "2+2+1", "parts": [2, 2, 1], "s": {2: 2, 1: 1}},
    {"name": "2+1+1+1", "parts": [2, 1, 1, 1], "s": {2: 1, 1: 3}},
    {"name": "1+1+1+1+1", "parts": [1, 1, 1, 1, 1], "s": {1: 5}},
]

# Pochhammer記号 (rising factorial)
def pochhammer(a, n):
    """計算 (a)_n = a(a+1)...(a+n-1)"""
    if n == 0:
        return 1.0
    result = 1.0
    for i in range(n):
        result *= (a + i)
    return result

def compute_probability(alpha, partition):
    """
    EPPF (Exchangeable Partition Probability Function)の確率を計算
    n=5, θ=-5α の場合
    """
    n = 5
    theta = -5 * alpha
    
    # k: 分割の長さ (クラスター数)
    k = len(partition["parts"])
    s = partition["s"];
    
    # 分子: θ(θ+α)...(θ+(k-1)α)
    numerator = pochhammer(theta, k) * (alpha ** (k - 1)) if k > 1 else pochhammer(theta, 1)
    
    # 分母: (θ)_n
    denominator = pochhammer(theta, n)
    
    # 積の部分: Π{(1-α)_{i-1}}^{s_i}
    product = 1.0
    for i in range(1, 6):
        if i in s:
            si = s[i]
            term = pochhammer(1 - alpha, i - 1) ** si
            product *= term
    
    if denominator == 0 or np.isinf(denominator) or np.isnan(denominator):
        return np.nan
    
    prob = (numerator / denominator) * product
    
    # 確率が負またはNaNの場合は0
    if prob < 0 or np.isnan(prob) or np.isinf(prob):
        return 0.0
    
    return prob

def compute_entropy(alpha):
    """与えられたαに対してシャノンエントロピーを計算"""
    probabilities = []
    for partition in partitions:
        prob = compute_probability(alpha, partition)
        if prob > 0:
            probabilities.append(prob)
        else:
            probabilities.append(1e-10)  # 数値的安定性のため
    
    # 確率の正規化
    prob_sum = sum(probabilities)
    if prob_sum <= 0:
        return np.nan
    
    probabilities = [p / prob_sum for p in probabilities]
    
    # シャノンエントロピー: -Σ p_i log(p_i)
    entropy = 0.0
    for p in probabilities:
        if p > 0:
            entropy -= p * np.log(p)
    
    return entropy

# αの範囲を設定
alpha_values = []
entropy_values = []

# α < 1 の制約があるため、-0.99から0.99まで、そして5, 10, 50, 100での値も計算
test_alphas = (list(np.linspace(-0.95, 0.95, 100)) + 
               [1, 2, 3, 5, 10, 20, 50, 100, 1000])

for alpha in test_alphas:
    if alpha < 1:  # α < 1 の制約
        entropy = compute_entropy(alpha)
        if not np.isnan(entropy) and entropy >= 0:
            alpha_values.append(alpha)
            entropy_values.append(entropy)

# グラフの作成
plt.figure(figsize=(12, 7))
plt.plot(alpha_values, entropy_values, 'b-', linewidth=2, label='Shannon Entropy')
plt.axvline(x=5, color='red', linestyle='--', alpha=0.5, label='α=5 (original)')
plt.axvline(x=-1, color='green', linestyle='--', alpha=0.5, label='α=-1')

plt.xlabel('α (alpha)', fontsize=12)
plt.ylabel('Shannon Entropy', fontsize=12)
plt.title('Shannon Entropy of Genji-koh Partition Distribution\nvs. Parameter α', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)

# 特定の点でのエントロピー値を表示
special_alphas = [-0.95, -1, 0, 5]
for alpha in special_alphas:
    ent = compute_entropy(alpha)
    if not np.isnan(ent):
        plt.plot(alpha, ent, 'ro', markersize=8)
        plt.annotate(f'α={alpha}\nH≈{ent:.3f}', 
                    xy=(alpha, ent), 
                    xytext=(10, 10), 
                    textcoords='offset points',
                    fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))

plt.tight_layout()
plt.savefig('shannon_entropy_alpha.png', dpi=300)
print("グラフを shannon_entropy_alpha.png に保存しました")
plt.show()

# テーブルの表示
print("\n各αでのシャノンエントロピー:")
print("-" * 50)
for alpha in [-0.95, -0.5, -1, 0, 1, 2, 5, 10, 100]:
    if alpha < 1:
        ent = compute_entropy(alpha)
        if not np.isnan(ent):
            print(f"α = {alpha:7.2f}  →  H = {ent:.6f}")