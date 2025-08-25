#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版文档聚类分析
适用于较低版本的Python环境，使用TF-IDF特征进行聚类和主题建模
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA, LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.manifold import TSNE
import jieba
import jieba.analyse
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class SimplifiedDocumentAnalyzer:
    """简化版文档聚类分析器"""
    
    def __init__(self, csv_file):
        """
        初始化分析器
        
        Args:
            csv_file: CSV数据文件路径
        """
        self.csv_file = csv_file
        self.data = None
        self.features = None
        self.processed_texts = None
        self.cluster_labels = {}
        self.vectorizer = None
        
    def load_and_preprocess_data(self):
        """加载和预处理数据"""
        print("正在加载数据...")
        self.data = pd.read_csv(self.csv_file, encoding='utf-8')
        
        # 数据清洗
        self.data = self.data.dropna(subset=['PlainText'])
        self.data = self.data[self.data['PlainText'].str.strip() != '']
        
        print(f"数据形状: {self.data.shape}")
        print(f"类别分布:")
        print(self.data['Label'].value_counts())
        
        # 文本预处理
        print("正在进行文本预处理...")
        self.processed_texts = []
        
        # 停用词列表
        stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', 
                    '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', 
                    '看', '好', '自己', '这', '那', '这个', '那个', '可以', '还是', '但是',
                    'the', 'of', 'and', 'to', 'in', 'is', 'for', 'as', 'with', 'by', 'from',
                    'on', 'an', 'be', 'or', 'are', 'at', 'this', 'that', 'it', 'he', 'she',
                    'EMBED', 'DSMT4', 'Equation'}
        
        for text in self.data['PlainText']:
            # 使用jieba进行中文分词
            words = jieba.cut(str(text))
            # 过滤停用词和短词
            words = [word.strip() for word in words 
                    if len(word.strip()) > 1 and word.strip() not in stopwords]
            self.processed_texts.append(' '.join(words))
        
        print("文本预处理完成！")
        return self.data
    
    def extract_features(self, max_features=5000):
        """使用TF-IDF提取特征"""
        print("正在提取TF-IDF特征...")
        
        # TF-IDF特征提取
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2)
        )
        
        self.features = self.vectorizer.fit_transform(self.processed_texts)
        print(f"特征矩阵形状: {self.features.shape}")
        
        return self.features
    
    def perform_clustering(self):
        """执行聚类分析"""
        print("正在执行聚类分析...")
        
        # 转换稀疏矩阵为密集矩阵(用于小数据集)
        dense_features = self.features.toarray() if self.features.shape[0] < 2000 else self.features
        
        # 确定最优聚类数
        print("正在确定最优聚类数...")
        inertias = []
        silhouette_scores = []
        K_range = range(2, min(21, len(self.data)//10))
        
        for k in K_range:
            if isinstance(dense_features, np.ndarray):
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans_labels = kmeans.fit_predict(dense_features)
            else:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans_labels = kmeans.fit_predict(dense_features)
            
            inertias.append(kmeans.inertia_)
            if isinstance(dense_features, np.ndarray):
                silhouette_scores.append(silhouette_score(dense_features, kmeans_labels))
            else:
                # 对于稀疏矩阵，用小样本计算轮廓系数
                sample_size = min(1000, len(kmeans_labels))
                indices = np.random.choice(len(kmeans_labels), sample_size, replace=False)
                silhouette_scores.append(silhouette_score(
                    dense_features[indices] if isinstance(dense_features, np.ndarray) else dense_features[indices].toarray(),
                    kmeans_labels[indices]
                ))
        
        # 选择最优k值
        optimal_k = K_range[np.argmax(silhouette_scores)]
        print(f"最优聚类数: {optimal_k}")
        
        # KMeans聚类
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        if isinstance(dense_features, np.ndarray):
            self.cluster_labels['kmeans'] = kmeans.fit_predict(dense_features)
        else:
            self.cluster_labels['kmeans'] = kmeans.fit_predict(dense_features)
        
        # 层次聚类
        if isinstance(dense_features, np.ndarray) and len(self.data) < 1000:
            print("执行层次聚类...")
            hierarchical = AgglomerativeClustering(n_clusters=optimal_k)
            self.cluster_labels['hierarchical'] = hierarchical.fit_predict(dense_features)
        
        print(f"聚类分析完成！")
        return self.cluster_labels
    
    def perform_topic_modeling(self, n_topics=8):
        """执行LDA主题建模"""
        print("正在执行LDA主题建模...")
        
        # 使用CountVectorizer为LDA准备数据
        count_vectorizer = CountVectorizer(
            max_features=1000,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 1)
        )
        
        doc_term_matrix = count_vectorizer.fit_transform(self.processed_texts)
        
        # LDA模型
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=10,
            learning_method='online'
        )
        
        lda_topics = lda.fit_transform(doc_term_matrix)
        
        # 提取主题词
        feature_names = count_vectorizer.get_feature_names()
        topics = []
        for topic_idx, topic in enumerate(lda.components_):
            top_words = [feature_names[i] for i in topic.argsort()[-10:]]
            topics.append(top_words)
        
        # 打印主题
        print("\\n发现的主题:")
        for i, topic_words in enumerate(topics):
            print(f"主题 {i+1}: {', '.join(topic_words[-5:])}")
        
        # 分配主要主题
        main_topics = np.argmax(lda_topics, axis=1)
        self.cluster_labels['lda_topics'] = main_topics
        
        self.topic_model_results = {
            'lda': lda,
            'topics': topics,
            'doc_topics': lda_topics,
            'vectorizer': count_vectorizer
        }
        
        return topics
    
    def evaluate_clustering(self):
        """评估聚类效果"""
        print("\\n正在评估聚类效果...")
        
        # 真实标签
        true_labels = pd.Categorical(self.data['Label']).codes
        
        evaluation_results = {}
        
        for method, pred_labels in self.cluster_labels.items():
            if method == 'lda_topics':
                # 对于主题模型，我们单独评估
                continue
                
            # 计算评估指标
            ari = adjusted_rand_score(true_labels, pred_labels)
            nmi = normalized_mutual_info_score(true_labels, pred_labels)
            
            # 轮廓系数
            if isinstance(self.features.toarray() if hasattr(self.features, 'toarray') else self.features, np.ndarray):
                features_for_silhouette = self.features.toarray() if hasattr(self.features, 'toarray') else self.features
                if len(features_for_silhouette) > 1000:
                    # 采样计算轮廓系数
                    sample_indices = np.random.choice(len(features_for_silhouette), 1000, replace=False)
                    silhouette_avg = silhouette_score(features_for_silhouette[sample_indices], pred_labels[sample_indices])
                else:
                    silhouette_avg = silhouette_score(features_for_silhouette, pred_labels)
            else:
                silhouette_avg = 0.0  # 无法计算稀疏矩阵的轮廓系数
            
            evaluation_results[method] = {
                'ARI': ari,
                'NMI': nmi,
                'Silhouette': silhouette_avg,
                'n_clusters': len(set(pred_labels))
            }
            
            print(f"\\n{method}聚类结果:")
            print(f"  调整兰德指数 (ARI): {ari:.4f}")
            print(f"  标准化互信息 (NMI): {nmi:.4f}")
            print(f"  轮廓系数: {silhouette_avg:.4f}")
            print(f"  发现的聚类数: {len(set(pred_labels))}")
        
        return evaluation_results
    
    def analyze_clusters(self):
        """分析聚类结果"""
        print("\\n=== 聚类结果分析 ===")
        
        if 'kmeans' in self.cluster_labels:
            pred_labels = self.cluster_labels['kmeans']
            
            # 为每个簇找到最具代表性的词
            feature_names = self.vectorizer.get_feature_names()
            
            print("各聚类的特征词:")
            for i in range(len(set(pred_labels))):
                print(f"\\n聚类 {i}:")
                cluster_indices = np.where(pred_labels == i)[0]
                
                # 真实标签分布
                cluster_true_labels = [self.data.iloc[idx]['Label'] for idx in cluster_indices]
                label_counter = Counter(cluster_true_labels)
                print(f"  包含文档数: {len(cluster_indices)}")
                print(f"  主要真实标签: {label_counter.most_common(3)}")
                
                # 计算TF-IDF中心
                if len(cluster_indices) > 0:
                    cluster_center = np.mean(self.features[cluster_indices], axis=0)
                    if hasattr(cluster_center, 'A1'):
                        cluster_center = cluster_center.A1
                    top_indices = cluster_center.argsort()[-10:][::-1]
                    top_words = [feature_names[idx] for idx in top_indices]
                    print(f"  特征词: {', '.join(top_words)}")
    
    def visualize_results(self):
        """可视化聚类结果"""
        print("\\n正在生成可视化结果...")
        
        # 使用PCA降维到2D
        print("执行PCA降维...")
        pca = PCA(n_components=2, random_state=42)
        
        # 如果特征矩阵太大，先选择前1000个样本
        if self.features.shape[0] > 1000:
            sample_indices = np.random.choice(self.features.shape[0], 1000, replace=False)
            features_sample = self.features[sample_indices]
            sample_data = self.data.iloc[sample_indices]
        else:
            features_sample = self.features
            sample_data = self.data
            sample_indices = range(len(self.data))
        
        # 转换为密集矩阵进行PCA
        if hasattr(features_sample, 'toarray'):
            features_dense = features_sample.toarray()
        else:
            features_dense = features_sample
        
        features_2d = pca.fit_transform(features_dense)
        
        # 创建可视化
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('文档聚类结果可视化 (基于TF-IDF特征)', fontsize=16)
        
        # 真实标签分布
        ax = axes[0]
        true_labels = sample_data['Label']
        unique_labels = true_labels.unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = true_labels == label
            ax.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                      c=[colors[i]], label=label, alpha=0.6, s=30)
        ax.set_title('真实标签分布')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # KMeans聚类结果
        if 'kmeans' in self.cluster_labels:
            ax = axes[1]
            kmeans_labels = [self.cluster_labels['kmeans'][i] for i in sample_indices]
            scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1], 
                               c=kmeans_labels, cmap='viridis', alpha=0.6, s=30)
            ax.set_title('KMeans聚类结果')
            plt.colorbar(scatter, ax=ax)
        
        plt.tight_layout()
        plt.savefig('clustering_visualization_tfidf.png', dpi=300, bbox_inches='tight')
        print("可视化结果已保存为 clustering_visualization_tfidf.png")
    
    def generate_report(self):
        """生成分析报告"""
        print("\\n正在生成分析报告...")
        
        # 评估结果
        eval_results = self.evaluate_clustering()
        
        report = f"""
# 文档聚类分析报告 (基于TF-IDF特征)

## 数据概览
- 总文档数: {len(self.data)}
- 文档类别数: {len(self.data['Label'].unique())}
- 特征维度: {self.features.shape[1]}

### 文档类别分布:
{self.data['Label'].value_counts().to_string()}

## 聚类结果评估
"""
        
        # 添加聚类评估结果
        for method, metrics in eval_results.items():
            report += f"""
### {method.upper()}聚类评估
- 调整兰德指数 (ARI): {metrics['ARI']:.4f}
- 标准化互信息 (NMI): {metrics['NMI']:.4f}
- 轮廓系数: {metrics['Silhouette']:.4f}
- 发现聚类数: {metrics['n_clusters']}
"""
        
        # 添加主题模型结果
        if hasattr(self, 'topic_model_results'):
            report += "\\n## LDA主题分析结果\\n"
            for i, topic_words in enumerate(self.topic_model_results['topics']):
                report += f"主题{i+1}: {', '.join(topic_words[-5:])}\\n"
        
        report += """
## 分析结论

### 聚类效果评估
1. **ARI (调整兰德指数)**: 衡量聚类结果与真实标签的一致性，取值范围[-1,1]，越接近1越好
2. **NMI (标准化互信息)**: 衡量聚类结果的信息量，取值范围[0,1]，越接近1越好  
3. **轮廓系数**: 衡量簇内紧密度和簇间分离度，取值范围[-1,1]，越接近1越好

### 方法说明
- 使用TF-IDF特征提取替代深度学习嵌入
- 结合K-means聚类和LDA主题建模
- 适用于中文文档的预处理和分析

### 建议
1. 如需更好效果，建议使用深度学习嵌入模型(如m3e-large)
2. 可考虑增加特征工程，如n-gram特征、词性标注等
3. 对于不同类型文档可采用不同的预处理策略
"""
        
        # 保存报告
        with open('clustering_report_tfidf.md', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("分析报告已保存为 clustering_report_tfidf.md")
        return report

def main():
    """主函数"""
    print("=== 简化版文档聚类分析系统 ===")
    
    # 初始化分析器
    analyzer = SimplifiedDocumentAnalyzer('redis_content_export_20250807_153434.csv')
    
    try:
        # 1. 加载和预处理数据
        analyzer.load_and_preprocess_data()
        
        # 2. 特征提取
        analyzer.extract_features()
        
        # 3. 聚类分析
        analyzer.perform_clustering()
        
        # 4. 主题建模
        analyzer.perform_topic_modeling()
        
        # 5. 分析聚类结果
        analyzer.analyze_clusters()
        
        # 6. 可视化
        analyzer.visualize_results()
        
        # 7. 生成报告
        analyzer.generate_report()
        
        print("\\n=== 分析完成! ===")
        print("请查看以下输出文件:")
        print("- clustering_visualization_tfidf.png (可视化结果)")
        print("- clustering_report_tfidf.md (详细分析报告)")
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
