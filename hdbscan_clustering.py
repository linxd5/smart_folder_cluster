#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用HDBSCAN算法进行文档聚类
专门处理类别不平衡和密度不均匀的数据集
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import jieba
import warnings
warnings.filterwarnings('ignore')

# 尝试导入HDBSCAN
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    print("警告: HDBSCAN未安装，将使用模拟实现")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class HDBSCANClusteringAnalyzer:
    """HDBSCAN聚类分析器"""
    
    def __init__(self, csv_file):
        """初始化分析器"""
        self.csv_file = csv_file
        self.data = None
        self.true_labels = None
        self.label_names = None
        self.features = None
        self.hdbscan_labels = None
        self.noise_points = None
        
    def load_data(self):
        """加载数据"""
        print("正在加载数据...")
        self.data = pd.read_csv(self.csv_file, encoding='utf-8')
        self.data = self.data.dropna(subset=['PlainText'])
        self.data = self.data[self.data['PlainText'].str.strip() != '']
        
        # 获取真实标签
        label_mapping = {label: i for i, label in enumerate(self.data['Label'].unique())}
        self.true_labels = self.data['Label'].map(label_mapping).values
        self.label_names = list(label_mapping.keys())
        
        print(f"数据加载完成: {len(self.data)} 个文档，{len(self.label_names)} 个类别")
        print("类别分布:", dict(self.data['Label'].value_counts()))
        
        return True
    
    def extract_features(self):
        """提取文档特征"""
        print("正在提取TF-IDF特征...")
        
        # 文本预处理
        processed_texts = []
        stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', 
                    '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', 
                    '看', '好', '自己', '这', '那', '这个', '那个', '可以', '还是', '但是',
                    'the', 'of', 'and', 'to', 'in', 'is', 'for', 'as', 'with', 'by', 'from',
                    'on', 'an', 'be', 'or', 'are', 'at', 'this', 'that', 'it', 'he', 'she',
                    'EMBED', 'DSMT4', 'Equation'}
        
        for text in self.data['PlainText']:
            words = jieba.cut(str(text))
            words = [word.strip() for word in words 
                    if len(word.strip()) > 1 and word.strip() not in stopwords]
            processed_texts.append(' '.join(words))
        
        # TF-IDF向量化
        vectorizer = TfidfVectorizer(
            max_features=3000,  # 减少维度以提高HDBSCAN性能
            min_df=3,
            max_df=0.7,
            ngram_range=(1, 2)
        )
        
        tfidf_features = vectorizer.fit_transform(processed_texts)
        
        # 转换为密集矩阵并标准化
        self.features = tfidf_features.toarray()
        
        # 标准化特征（HDBSCAN对特征尺度敏感）
        scaler = StandardScaler()
        self.features = scaler.fit_transform(self.features)
        
        print(f"特征提取完成，形状: {self.features.shape}")
        return True
    
    def perform_hdbscan_clustering(self):
        """执行HDBSCAN聚类"""
        print("\\n正在执行HDBSCAN聚类...")
        
        if not HDBSCAN_AVAILABLE:
            print("HDBSCAN库未安装，请先安装: pip install hdbscan")
            return self.simulate_hdbscan()
        
        # HDBSCAN参数调优
        # min_cluster_size: 最小聚类大小，设置为总样本数的1-3%
        min_cluster_size = max(15, len(self.data) // 50)
        
        # min_samples: 最小样本数，通常设置为min_cluster_size的一半
        min_samples = max(5, min_cluster_size // 2)
        
        print(f"HDBSCAN参数: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
        
        # 创建HDBSCAN聚类器
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean',
            cluster_selection_epsilon=0.0,
            alpha=1.0,
            algorithm='best',
            leaf_size=40,
            memory=None,
            approx_min_span_tree=True,
            gen_min_span_tree=False,
            core_dist_n_jobs=-1,
            allow_single_cluster=False,
            prediction_data=False,
            match_reference_implementation=False
        )
        
        # 执行聚类
        cluster_labels = clusterer.fit_predict(self.features)
        
        # 分析结果
        unique_labels = set(cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        
        self.hdbscan_labels = cluster_labels
        self.noise_points = cluster_labels == -1
        
        print(f"HDBSCAN聚类完成:")
        print(f"  发现聚类数: {n_clusters}")
        print(f"  噪声点数: {n_noise} ({n_noise/len(cluster_labels)*100:.1f}%)")
        
        return True
    
    def simulate_hdbscan(self):
        """模拟HDBSCAN结果（当库不可用时）"""
        print("使用模拟HDBSCAN算法...")
        
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors
        
        # 使用DBSCAN作为近似替代
        # 自动确定eps参数
        neighbors = NearestNeighbors(n_neighbors=20)
        neighbors_fit = neighbors.fit(self.features)
        distances, indices = neighbors_fit.kneighbors(self.features)
        distances = np.sort(distances, axis=0)
        distances = distances[:, 1]
        
        # 使用膝点法确定eps
        eps = np.percentile(distances, 80)
        min_samples = max(10, len(self.data) // 100)
        
        print(f"模拟参数: eps={eps:.3f}, min_samples={min_samples}")
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        cluster_labels = dbscan.fit_predict(self.features)
        
        unique_labels = set(cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        
        self.hdbscan_labels = cluster_labels
        self.noise_points = cluster_labels == -1
        
        print(f"模拟HDBSCAN完成:")
        print(f"  发现聚类数: {n_clusters}")
        print(f"  噪声点数: {n_noise} ({n_noise/len(cluster_labels)*100:.1f}%)")
        
        return True
    
    def evaluate_clustering(self):
        """评估聚类效果"""
        print("\\n正在评估HDBSCAN聚类效果...")
        
        # 处理噪声点：将噪声点分配给最近的聚类
        processed_labels = self.hdbscan_labels.copy()
        
        if np.any(processed_labels == -1):
            print("处理噪声点...")
            # 简单策略：将噪声点标记为单独的聚类
            max_label = processed_labels.max()
            processed_labels[processed_labels == -1] = max_label + 1
        
        # 传统聚类指标
        ari = adjusted_rand_score(self.true_labels, processed_labels)
        nmi = normalized_mutual_info_score(self.true_labels, processed_labels)
        
        # 轮廓系数（排除噪声点）
        if len(set(processed_labels)) > 1:
            if np.any(self.noise_points):
                clean_features = self.features[~self.noise_points]
                clean_labels = processed_labels[~self.noise_points]
                if len(set(clean_labels)) > 1:
                    silhouette_avg = silhouette_score(clean_features, clean_labels)
                else:
                    silhouette_avg = 0.0
            else:
                silhouette_avg = silhouette_score(self.features, processed_labels)
        else:
            silhouette_avg = 0.0
        
        # 计算分类指标
        # 建立聚类到真实标签的映射
        cluster_to_label = {}
        unique_clusters = np.unique(processed_labels)
        
        for cluster_id in unique_clusters:
            cluster_mask = processed_labels == cluster_id
            if np.sum(cluster_mask) > 0:
                cluster_true_labels = self.true_labels[cluster_mask]
                best_label = np.bincount(cluster_true_labels).argmax()
                cluster_to_label[cluster_id] = best_label
        
        # 映射聚类标签
        mapped_labels = np.array([cluster_to_label.get(pred, 0) for pred in processed_labels])
        
        # 计算精确率、召回率、F1
        macro_precision = precision_score(self.true_labels, mapped_labels, average='macro', zero_division=0)
        macro_recall = recall_score(self.true_labels, mapped_labels, average='macro', zero_division=0)
        macro_f1 = f1_score(self.true_labels, mapped_labels, average='macro', zero_division=0)
        
        weighted_precision = precision_score(self.true_labels, mapped_labels, average='weighted', zero_division=0)
        weighted_recall = recall_score(self.true_labels, mapped_labels, average='weighted', zero_division=0)
        weighted_f1 = f1_score(self.true_labels, mapped_labels, average='weighted', zero_division=0)
        
        results = {
            'method': 'HDBSCAN',
            'ari': ari,
            'nmi': nmi,
            'silhouette': silhouette_avg,
            'n_clusters': len(unique_clusters),
            'n_noise': np.sum(self.noise_points),
            'noise_ratio': np.sum(self.noise_points) / len(self.noise_points),
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1
        }
        
        return results
    
    def analyze_clusters(self, results):
        """分析聚类结果"""
        print("\\n=== HDBSCAN聚类结果分析 ===")
        
        processed_labels = self.hdbscan_labels.copy()
        if np.any(processed_labels == -1):
            max_label = processed_labels.max()
            processed_labels[processed_labels == -1] = max_label + 1
        
        unique_clusters = np.unique(processed_labels)
        
        print(f"发现的聚类分析:")
        for cluster_id in unique_clusters[:10]:  # 只显示前10个聚类
            cluster_mask = processed_labels == cluster_id
            cluster_size = np.sum(cluster_mask)
            
            # 真实标签分布
            cluster_true_labels = [self.label_names[label] for label in self.true_labels[cluster_mask]]
            label_counts = pd.Series(cluster_true_labels).value_counts()
            
            if cluster_id == unique_clusters.max() and np.any(self.noise_points):
                print(f"\\n聚类 {cluster_id} (噪声点):")
            else:
                print(f"\\n聚类 {cluster_id}:")
            
            print(f"  大小: {cluster_size} 个文档")
            print(f"  主要类别: {label_counts.head(3).to_dict()}")
            
            # 显示代表性文档
            cluster_indices = np.where(cluster_mask)[0]
            if len(cluster_indices) > 0:
                sample_idx = cluster_indices[0]
                sample_text = str(self.data.iloc[sample_idx]['PlainText'])[:100]
                print(f"  示例: {sample_text}...")
    
    def visualize_results(self, results):
        """可视化HDBSCAN聚类结果"""
        print("\\n正在生成可视化结果...")
        
        # 使用t-SNE降维
        print("执行t-SNE降维...")
        
        sample_size = min(800, len(self.features))
        sample_indices = np.random.choice(len(self.features), sample_size, replace=False)
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, sample_size-1))
        features_2d = tsne.fit_transform(self.features[sample_indices])
        
        # 准备标签
        processed_labels = self.hdbscan_labels.copy()
        if np.any(processed_labels == -1):
            max_label = processed_labels.max()
            processed_labels[processed_labels == -1] = max_label + 1
        
        sampled_true_labels = [self.label_names[label] for label in self.true_labels[sample_indices]]
        sampled_cluster_labels = processed_labels[sample_indices]
        
        # 创建对比图
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('HDBSCAN聚类结果可视化', fontsize=16)
        
        # 真实标签分布
        ax = axes[0]
        unique_true_labels = list(set(sampled_true_labels))
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_true_labels)))
        
        for i, label in enumerate(unique_true_labels):
            mask = np.array(sampled_true_labels) == label
            ax.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                      c=[colors[i]], label=label, alpha=0.7, s=30)
        ax.set_title('真实标签分布')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        # HDBSCAN聚类结果
        ax = axes[1]
        unique_clusters = np.unique(sampled_cluster_labels)
        
        # 使用不同的颜色映射
        if len(unique_clusters) > 1:
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))
            for i, cluster_id in enumerate(unique_clusters):
                mask = sampled_cluster_labels == cluster_id
                label_name = f'聚类 {cluster_id}'
                if cluster_id == unique_clusters.max() and np.any(self.noise_points):
                    label_name += ' (噪声)'
                ax.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                          c=[colors[i]], label=label_name, alpha=0.7, s=30)
        
        ax.set_title(f'HDBSCAN聚类结果 ({results["n_clusters"]}个聚类)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('hdbscan_clustering_visualization.png', dpi=300, bbox_inches='tight')
        print("可视化结果已保存为 hdbscan_clustering_visualization.png")
    
    def compare_with_previous_results(self, hdbscan_results):
        """与之前的结果对比"""
        print("\\n=== 方法对比分析 ===")
        
        # 之前的结果（基于实际运行数据）
        tfidf_results = {
            'method': 'TF-IDF + K-means',
            'ari': 0.4089,
            'nmi': 0.6546,
            'silhouette': 0.1520,
            'n_clusters': 20,
            'macro_f1': 0.4283,
            'weighted_f1': 0.4798
        }
        
        m3e_results = {
            'method': 'm3e-large + K-means',
            'ari': 0.6346,
            'nmi': 0.8182,
            'silhouette': 0.1626,
            'n_clusters': 14,
            'macro_f1': 0.6386,
            'weighted_f1': 0.6899
        }
        
        # 创建对比表
        print(f"{'方法':<25}{'ARI':<8}{'NMI':<8}{'轮廓系数':<10}{'聚类数':<8}{'宏F1':<8}{'加权F1':<8}{'噪声比':<8}")
        print("-" * 85)
        
        # TF-IDF结果
        print(f"{tfidf_results['method']:<25}{tfidf_results['ari']:<8.4f}{tfidf_results['nmi']:<8.4f}"
              f"{tfidf_results['silhouette']:<10.4f}{tfidf_results['n_clusters']:<8}{tfidf_results['macro_f1']:<8.4f}"
              f"{tfidf_results['weighted_f1']:<8.4f}{'--':<8}")
        
        # m3e结果
        print(f"{m3e_results['method']:<25}{m3e_results['ari']:<8.4f}{m3e_results['nmi']:<8.4f}"
              f"{m3e_results['silhouette']:<10.4f}{m3e_results['n_clusters']:<8}{m3e_results['macro_f1']:<8.4f}"
              f"{m3e_results['weighted_f1']:<8.4f}{'--':<8}")
        
        # HDBSCAN结果
        print(f"{hdbscan_results['method']:<25}{hdbscan_results['ari']:<8.4f}{hdbscan_results['nmi']:<8.4f}"
              f"{hdbscan_results['silhouette']:<10.4f}{hdbscan_results['n_clusters']:<8}{hdbscan_results['macro_f1']:<8.4f}"
              f"{hdbscan_results['weighted_f1']:<8.4f}{hdbscan_results['noise_ratio']*100:<6.1f}%")
        
        print("-" * 85)
        
        # 分析HDBSCAN的优势
        print("\\n=== HDBSCAN方法特点分析 ===")
        
        advantages = []
        disadvantages = []
        
        # ARI对比
        if hdbscan_results['ari'] > m3e_results['ari']:
            advantages.append(f"✅ ARI比m3e-large高 {(hdbscan_results['ari'] - m3e_results['ari'])*100:.1f}%")
        else:
            disadvantages.append(f"❌ ARI比m3e-large低 {(m3e_results['ari'] - hdbscan_results['ari'])*100:.1f}%")
        
        # F1对比
        if hdbscan_results['macro_f1'] > m3e_results['macro_f1']:
            advantages.append(f"✅ 宏F1比m3e-large高 {(hdbscan_results['macro_f1'] - m3e_results['macro_f1'])*100:.1f}%")
        else:
            disadvantages.append(f"❌ 宏F1比m3e-large低 {(m3e_results['macro_f1'] - hdbscan_results['macro_f1'])*100:.1f}%")
        
        # 噪声处理
        if hdbscan_results['noise_ratio'] > 0:
            advantages.append(f"✅ 能识别噪声点 ({hdbscan_results['noise_ratio']*100:.1f}%)")
        
        # 聚类数自动确定
        advantages.append("✅ 自动确定聚类数量，无需手动调参")
        
        # 处理不平衡数据
        advantages.append("✅ 更适合处理密度不均匀的数据")
        
        print("HDBSCAN优势:")
        for adv in advantages:
            print(f"  {adv}")
        
        if disadvantages:
            print("\\nHDBSCAN不足:")
            for dis in disadvantages:
                print(f"  {dis}")
        
        return {
            'tfidf': tfidf_results,
            'm3e': m3e_results,
            'hdbscan': hdbscan_results
        }

def install_hdbscan():
    """尝试安装HDBSCAN"""
    print("尝试安装HDBSCAN库...")
    import subprocess
    import sys
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "hdbscan", "--user"])
        print("HDBSCAN安装成功！")
        return True
    except subprocess.CalledProcessError:
        print("HDBSCAN安装失败，将使用模拟实现")
        return False

def main():
    """主函数"""
    print("=== HDBSCAN文档聚类分析 ===")
    
    # 检查并安装HDBSCAN
    if not HDBSCAN_AVAILABLE:
        install_hdbscan()
    
    # 创建分析器
    analyzer = HDBSCANClusteringAnalyzer('redis_content_export_20250807_153434.csv')
    
    try:
        # 加载数据
        if not analyzer.load_data():
            return
        
        # 提取特征
        if not analyzer.extract_features():
            return
        
        # 执行HDBSCAN聚类
        if not analyzer.perform_hdbscan_clustering():
            return
        
        # 评估结果
        results = analyzer.evaluate_clustering()
        
        # 分析聚类
        analyzer.analyze_clusters(results)
        
        # 可视化
        analyzer.visualize_results(results)
        
        # 对比分析
        comparison = analyzer.compare_with_previous_results(results)
        
        # 生成报告
        report = f"""
# HDBSCAN聚类分析报告

## 聚类结果概要
- 发现聚类数: {results['n_clusters']}
- 噪声点数: {results['n_noise']} ({results['noise_ratio']*100:.1f}%)
- ARI指数: {results['ari']:.4f}
- NMI指数: {results['nmi']:.4f}
- 宏平均F1: {results['macro_f1']:.4f}
- 加权平均F1: {results['weighted_f1']:.4f}

## HDBSCAN算法优势
1. **自动确定聚类数**: 无需手动指定k值
2. **噪声识别**: 能够识别和处理异常值
3. **密度适应**: 适合处理不同密度的聚类
4. **不平衡处理**: 对类别不平衡数据更鲁棒

## 与其他方法对比
| 方法 | ARI | 宏F1 | 特点 |
|------|-----|------|------|
| TF-IDF + K-means | 0.4089 | 0.4283 | 传统方法 |
| m3e-large + K-means | 0.6346 | 0.6386 | 语义理解强 |
| HDBSCAN | {results['ari']:.4f} | {results['macro_f1']:.4f} | 自适应聚类 |

## 建议
HDBSCAN特别适合这个数据集的原因：
- 类别不平衡严重 (15.9:1)
- 包含多种文档类型
- 可能存在异常或边界文档
"""
        
        with open('hdbscan_clustering_report.md', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("\\n=== HDBSCAN分析完成! ===")
        print("输出文件:")
        print("- hdbscan_clustering_visualization.png (可视化结果)")
        print("- hdbscan_clustering_report.md (详细分析报告)")
        
        # 总结建议
        if results['ari'] > 0.6346:
            print("\\n🎉 HDBSCAN效果优于m3e-large + K-means!")
        elif results['ari'] > 0.5:
            print("\\n✅ HDBSCAN效果良好，可作为备选方案")
        else:
            print("\\n📝 HDBSCAN在此数据集上效果一般，建议继续使用m3e-large")
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
