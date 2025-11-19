"""
核心算法：复杂网络社区检测
用途：基于kNN图和Leiden算法识别患者亚群
"""

import numpy as np
import pandas as pd
import igraph as ig
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import normalize, MinMaxScaler
from scipy.stats import chi2_contingency, kruskal, entropy


# ========== 1. 计算余弦相似度矩阵 ==========
def compute_cosine_similarity(data, block_size=1000):
    """
    计算余弦相似度矩阵
    Args:
        data: [n_samples, n_features] 已L2归一化的数据
        block_size: 分块大小
    Returns:
        similarity_matrix: [n_samples, n_samples] 相似度矩阵
    """
    n_samples = data.shape[0]
    similarity_matrix = np.zeros((n_samples, n_samples), dtype=np.float32)

    for start in range(0, n_samples, block_size):
        end = min(start + block_size, n_samples)
        block_data = data[start:end]
        block_distances = pairwise_distances(block_data, data, metric='cosine')
        block_sim = 1 - block_distances  # 余弦相似度 = 1 - 余弦距离
        similarity_matrix[start:end] = block_sim

    return similarity_matrix


# ========== 2. 构建kNN图 ==========
def build_knn_graph(similarity_matrix, k, patient_ids=None):
    """
    构建k近邻图
    Args:
        similarity_matrix: 相似度矩阵
        k: 近邻数量
        patient_ids: 患者ID列表
    Returns:
        G: igraph图对象
    """
    n = similarity_matrix.shape[0]
    edges = set()
    weights = {}

    # 为每个节点找k个最相似的邻居
    for i in range(n):
        row = similarity_matrix[i]
        row_copy = row.copy()
        row_copy[i] = -1.0  # 排除自己
        idx_topk = np.argsort(row_copy)[-k:]  # 选相似度最高的k个

        for j in idx_topk:
            e = (min(i, j), max(i, j))
            if e not in edges:
                edges.add(e)
                weights[e] = row[j]

    # 创建图
    G = ig.Graph(n, directed=False)
    if patient_ids is not None:
        G.vs["patient_id"] = patient_ids

    edge_list = list(edges)
    G.add_edges(edge_list)
    G.es["weight"] = [weights[e] for e in edge_list]

    return G


# ========== 3. 自动搜索最优k值 ==========
def safe_silhouette_score(similarity_matrix, labels):
    """安全计算轮廓系数"""
    dist_matrix = 1.0 - similarity_matrix.copy()
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix[dist_matrix < 0] = 0.0

    try:
        return silhouette_score(dist_matrix, labels, metric='precomputed')
    except:
        return 0.0


def find_best_k(similarity_matrix, k_candidates, patient_ids=None):
    """
    通过综合评分找最优k
    Args:
        similarity_matrix: 相似度矩阵
        k_candidates: 候选k值列表
        patient_ids: 患者ID
    Returns:
        best_k: 最优k值
        best_graph: 最优图
    """
    best_k = None
    best_score = -float('inf')
    best_graph = None

    metrics = {'k': [], 'modularity': [], 'silhouette': [],
               'avg_clustering': [], 'score': []}

    metric_values = {m: [] for m in metrics if m not in ['k', 'score']}
    scaler = MinMaxScaler()

    # 评估每个k值
    for k in k_candidates:
        print(f"评估 k={k}...")
        G_k = build_knn_graph(similarity_matrix, k, patient_ids)

        # Leiden社区检测
        clusters = G_k.community_leiden(objective_function="modularity",
                                       weights="weight")
        cluster_labels = clusters.membership

        # 计算指标
        metric_values['modularity'].append(clusters.modularity)
        metric_values['avg_clustering'].append(
            G_k.transitivity_avglocal_undirected()
        )
        sil_val = safe_silhouette_score(similarity_matrix, cluster_labels)
        metric_values['silhouette'].append(sil_val)

    # 归一化指标
    for m in metric_values.keys():
        vals = np.array(metric_values[m]).reshape(-1, 1)
        metric_values[m] = scaler.fit_transform(vals).flatten()

    # 计算综合得分
    weights = {'modularity': 0.4, 'avg_clustering': 0.3, 'silhouette': 0.3}

    for i, k in enumerate(k_candidates):
        score = (weights['modularity'] * metric_values['modularity'][i] +
                weights['avg_clustering'] * metric_values['avg_clustering'][i] +
                weights['silhouette'] * metric_values['silhouette'][i])

        metrics['k'].append(k)
        for m in metric_values.keys():
            metrics[m].append(metric_values[m][i])
        metrics['score'].append(score)

        print(f"k={k}, 综合得分={score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k
            best_graph = build_knn_graph(similarity_matrix, k, patient_ids)

    print(f"\n最优 k={best_k}, 得分={best_score:.4f}")
    return best_k, best_graph, pd.DataFrame(metrics)


def two_phase_k_search(similarity_matrix, patient_ids=None,
                      initial_step=5):
    """
    两阶段k值搜索
    Args:
        similarity_matrix: 相似度矩阵
        patient_ids: 患者ID
        initial_step: 第一阶段步长
    """
    n_samples = similarity_matrix.shape[0]
    k_min = max(8, int(np.log(n_samples)))
    k_max = int(np.sqrt(n_samples))

    # 第一阶段：粗粒度搜索
    k_candidates_phase1 = list(range(k_min, k_max + 1, initial_step))
    if k_max not in k_candidates_phase1:
        k_candidates_phase1.append(k_max)

    print("=== 第一阶段搜索 ===")
    best_k_phase1, _, _ = find_best_k(similarity_matrix, k_candidates_phase1,
                                      patient_ids)

    # 第二阶段：精细搜索
    k_start = max(k_min, best_k_phase1 - initial_step)
    k_end = min(k_max, best_k_phase1 + initial_step)
    k_candidates_phase2 = list(range(k_start, k_end + 1))

    print("\n=== 第二阶段搜索 ===")
    best_k_final, best_graph, metrics_df = find_best_k(
        similarity_matrix, k_candidates_phase2, patient_ids
    )

    return best_k_final, best_graph, metrics_df


# ========== 4. 社区检测与质量分析 ==========
def detect_communities(G, resolution=0.5, n_iterations=20):
    """
    Leiden社区检测
    Args:
        G: igraph图
        resolution: 分辨率参数
        n_iterations: 迭代次数
    Returns:
        cluster_labels: 社区标签
    """
    clusters = G.community_leiden(
        objective_function='modularity',
        weights='weight',
        resolution=resolution,
        n_iterations=n_iterations,
        beta=0.01
    )

    cluster_labels = clusters.membership
    G.vs['cluster_label'] = cluster_labels

    print(f"识别到 {len(set(cluster_labels))} 个社区")
    print(f"模块度: {clusters.modularity:.4f}")

    return cluster_labels


def analyze_community_quality(G, similarity_matrix):
    """
    分析社区质量
    Args:
        G: 图对象（包含cluster_label）
        similarity_matrix: 相似度矩阵
    Returns:
        stats: 统计指标字典
    """
    cluster_labels = G.vs['cluster_label']
    cluster_sizes = np.bincount(cluster_labels)
    n_clusters = len(np.unique(cluster_labels))

    # 基本统计
    stats = {
        "社区数量": n_clusters,
        "最大社区大小": cluster_sizes.max(),
        "最小社区大小": cluster_sizes.min(),
        "平均社区大小": cluster_sizes.mean(),
        "社区大小标准差": cluster_sizes.std(),
    }

    # 网络拓扑
    stats.update({
        "平均度": np.mean(G.degree()),
        "平均聚类系数": G.transitivity_avglocal_undirected(mode="zero"),
        "平均路径长度": G.average_path_length(),
        "网络直径": G.diameter(),
        "网络密度": G.density(),
    })

    # 社区质量
    modularity = G.modularity(cluster_labels, weights="weight")
    sil_score = safe_silhouette_score(similarity_matrix, cluster_labels)

    stats.update({
        "模块度": modularity,
        "轮廓系数": sil_score,
    })

    print("\n=== 社区质量分析 ===")
    for k, v in stats.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

    return stats


# ========== 5. 临床结局分析 ==========
def analyze_clinical_outcomes(df, cluster_col='cluster_label',
                              outcome_vars=None):
    """
    分析不同亚群的临床结局差异
    Args:
        df: 包含cluster_label和临床变量的DataFrame
        cluster_col: 亚群标签列名
        outcome_vars: 要分析的结局变量列表
    Returns:
        results_df: 统计检验结果
    """
    if outcome_vars is None:
        outcome_vars = ['hosp_day', 'is_hosp_dead']

    results_list = []

    for var in outcome_vars:
        if var not in df.columns:
            continue

        unique_vals = df[var].dropna().unique()

        # 二分类变量：卡方检验
        if len(unique_vals) == 2:
            contingency = pd.crosstab(df[cluster_col], df[var])
            chi2, p, dof, _ = chi2_contingency(contingency)
            results_list.append({
                "变量": var,
                "类型": "二分类",
                "检验": "卡方检验",
                "统计量": chi2,
                "p值": p
            })

        # 连续变量：Kruskal-Wallis检验
        else:
            groups = []
            for cid in df[cluster_col].unique():
                arr = df.loc[df[cluster_col] == cid, var].dropna()
                if len(arr) > 0:
                    groups.append(arr)

            if len(groups) >= 2:
                stat, p = kruskal(*groups)
                results_list.append({
                    "变量": var,
                    "类型": "连续",
                    "检验": "Kruskal-Wallis",
                    "统计量": stat,
                    "p值": p
                })

    results_df = pd.DataFrame(results_list)
    print("\n=== 临床结局分析 ===")
    print(results_df)

    return results_df


# ========== 6. 主函数 ==========
def main(data_path, output_dir='output'):
    """
    完整的复杂网络分析流程
    Args:
        data_path: 数据文件路径
        output_dir: 输出目录
    """
    # 1. 读取数据
    df = pd.read_csv(data_path)
    patient_ids = df['hadm_id'].values.tolist()

    # 移除ID列和临床变量
    feature_cols = [col for col in df.columns
                   if col not in ['hadm_id', 'hosp_day', 'is_hosp_dead']]
    data = df[feature_cols].values

    # 2. L2归一化
    data = normalize(data, norm='l2')

    # 3. 计算相似度矩阵
    print("计算相似度矩阵...")
    sim_mat = compute_cosine_similarity(data)

    # 4. 自动搜索最优k
    print("\n开始搜索最优k...")
    best_k, best_G, metrics_df = two_phase_k_search(sim_mat, patient_ids)

    # 5. 社区检测
    print("\n开始社区检测...")
    cluster_labels = detect_communities(best_G)

    # 6. 质量分析
    stats = analyze_community_quality(best_G, sim_mat)

    # 7. 保存结果
    best_G.write_gml(f'{output_dir}/network_k{best_k}.gml')

    df['cluster_label'] = df['hadm_id'].map(
        dict(zip(patient_ids, cluster_labels))
    )
    df.to_csv(f'{output_dir}/data_with_clusters.csv', index=False)

    # 8. 临床结局分析
    clinical_results = analyze_clinical_outcomes(df)
    clinical_results.to_csv(f'{output_dir}/clinical_outcomes.csv',
                           index=False)

    print(f"\n分析完成！结果已保存至 {output_dir}")

    return best_G, df, stats


if __name__ == "__main__":
    # 示例用法
    G, df, stats = main(
        data_path='data/lab_difference_network.csv',
        output_dir='output/complex_network'
    )
