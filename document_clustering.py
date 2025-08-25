#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文档聚类和主题生成系统
基于m3e-large预训练模型进行文档嵌入，使用聚类和主题生成算法进行文档分类
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA, LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.manifold import TSNE
import jieba
import jieba.analyse
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DocumentClusteringAnalyzer:
    """文档聚类和主题分析器"""
    
    def __init__(self, csv_file, model_path):
        """
        初始化分析器
        
        Args:
            csv_file: CSV数据文件路径
            model_path: m3e-large模型路径
        """
        self.csv_file = csv_file
        self.model_path = model_path
        self.data = None
        self.embeddings = None
        self.model = None
        self.cluster_labels = {}
        self.topic_models = {}
        
    def load_data(self):
        """加载和预处理数据"""
        print("正在加载数据...")
        self.data = pd.read_csv(self.csv_file, encoding='utf-8')
        
        # 基本数据信息
        print(f"数据形状: {self.data.shape}")
        print(f"列名: {self.data.columns.tolist()}")
        print(f"标签分布:")
        print(self.data['Label'].value_counts())
        
        # 数据清洗
        self.data = self.data.dropna(subset=['PlainText'])
        self.data = self.data[self.data['PlainText'].str.strip() != '']
        
        print(f"清洗后数据形状: {self.data.shape}")
        return self.data
    
    def load_embedding_model(self):
        """加载m3e-large嵌入模型"""
        print("正在加载m3e-large模型...")
        try:
            self.model = SentenceTransformer(self.model_path)
            print("模型加载成功！")
        except Exception as e:
            print(f"模型加载失败: {e}")
            print("尝试下载模型...")
            self.model = SentenceTransformer('moka-ai/m3e-large')
        return self.model
    
    def generate_embeddings(self, batch_size=32):
        """生成文档嵌入向量"""
        print("正在生成文档嵌入向量...")
        texts = self.data['PlainText'].tolist()
        
        # 分批处理以避免内存问题
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_embeddings = self.model.encode(batch_texts, show_progress_bar=True)
            embeddings.extend(batch_embeddings)
            print(f"已处理 {min(i+batch_size, len(texts))}/{len(texts)} 个文档")
        
        self.embeddings = np.array(embeddings)
        print(f"嵌入向量形状: {self.embeddings.shape}")
        return self.embeddings
    
    def perform_clustering(self, methods=['kmeans', 'hierarchical', 'dbscan']):
        """执行多种聚类算法"""
        print("正在执行聚类分析...")
        
        # 确定最优聚类数（针对KMeans）
        if 'kmeans' in methods:
            print("正在确定最优聚类数...")
            inertias = []
            silhouette_scores = []
            K_range = range(2, min(21, len(self.data)//10))
            
            for k in K_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans_labels = kmeans.fit_predict(self.embeddings)
                inertias.append(kmeans.inertia_)
                silhouette_scores.append(silhouette_score(self.embeddings, kmeans_labels))
            
            # 选择最优k值（轮廓系数最高）
            optimal_k = K_range[np.argmax(silhouette_scores)]
            print(f"最优聚类数: {optimal_k}")
            
            # KMeans聚类
            kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
            self.cluster_labels['kmeans'] = kmeans.fit_predict(self.embeddings)
            print(f"KMeans聚类完成，聚类数: {optimal_k}")
        
        # 层次聚类
        if 'hierarchical' in methods:
            n_clusters = optimal_k if 'kmeans' in methods else 8
            hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
            self.cluster_labels['hierarchical'] = hierarchical.fit_predict(self.embeddings)
            print(f"层次聚类完成，聚类数: {n_clusters}")
        
        # DBSCAN聚类
        if 'dbscan' in methods:
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            self.cluster_labels['dbscan'] = dbscan.fit_predict(self.embeddings)
            n_clusters = len(set(self.cluster_labels['dbscan'])) - (1 if -1 in self.cluster_labels['dbscan'] else 0)
            print(f"DBSCAN聚类完成，聚类数: {n_clusters}")
        
        return self.cluster_labels
    
    def perform_topic_modeling(self, n_topics=8):
        """执行主题生成分析"""
        print("正在执行主题生成分析...")
        
        # 文本预处理
        processed_texts = []
        for text in self.data['PlainText']:
            # 使用jieba进行中文分词
            words = jieba.cut(text)
            # 过滤停用词和短词
            words = [word for word in words if len(word.strip()) > 1 and word.strip() not in {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}]
            processed_texts.append(' '.join(words))
        
        # LDA主题模型
        print("训练LDA主题模型...")
        vectorizer = CountVectorizer(max_features=1000, min_df=2, max_df=0.8)
        doc_term_matrix = vectorizer.fit_transform(processed_texts)
        
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
        lda_topics = lda.fit_transform(doc_term_matrix)
        
        # 获取主题词
        feature_names = vectorizer.get_feature_names_out()
        topics = []
        for topic_idx, topic in enumerate(lda.components_):
            top_words = [feature_names[i] for i in topic.argsort()[-10:]]
            topics.append(top_words)
        
        self.topic_models['lda'] = {
            'model': lda,
            'topics': topics,
            'doc_topics': lda_topics,
            'vectorizer': vectorizer
        }
        
        print(f"LDA主题模型训练完成，主题数: {n_topics}")
        
        # 为每个文档分配主要主题
        main_topics = np.argmax(lda_topics, axis=1)
        self.cluster_labels['lda_topics'] = main_topics
        
        return self.topic_models
    
    def evaluate_clustering(self):
        """评估聚类效果"""
        print("正在评估聚类效果...")
        
        # 获取真实标签
        true_labels = pd.Categorical(self.data['Label']).codes
        
        evaluation_results = {}
        
        for method, pred_labels in self.cluster_labels.items():
            if method == 'lda_topics':
                continue
                
            # 计算评估指标
            ari = adjusted_rand_score(true_labels, pred_labels)
            nmi = normalized_mutual_info_score(true_labels, pred_labels)
            silhouette_avg = silhouette_score(self.embeddings, pred_labels)
            
            evaluation_results[method] = {
                'ARI': ari,
                'NMI': nmi,
                'Silhouette': silhouette_avg,
                'n_clusters': len(set(pred_labels)) - (1 if -1 in pred_labels else 0)
            }
            
            print(f"{method}:")
            print(f"  调整兰德指数 (ARI): {ari:.4f}")
            print(f"  标准化互信息 (NMI): {nmi:.4f}")
            print(f"  轮廓系数: {silhouette_avg:.4f}")
            print(f"  聚类数: {evaluation_results[method]['n_clusters']}")
            print()
        
        return evaluation_results
    
    def visualize_results(self):
        """可视化结果"""
        print("正在生成可视化结果...")
        
        # 使用t-SNE降维可视化
        print("执行t-SNE降维...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d = tsne.fit_transform(self.embeddings[:1000])  # 为了速度，只使用前1000个样本
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('文档聚类和主题生成结果可视化', fontsize=16)
        
        # 真实标签分布
        ax = axes[0, 0]
        true_labels = self.data['Label'][:1000]
        unique_labels = true_labels.unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = true_labels == label
            ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                      c=[colors[i]], label=label, alpha=0.6)
        ax.set_title('真实标签分布')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # KMeans聚类结果
        if 'kmeans' in self.cluster_labels:
            ax = axes[0, 1]
            kmeans_labels = self.cluster_labels['kmeans'][:1000]
            scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                               c=kmeans_labels, cmap='viridis', alpha=0.6)
            ax.set_title('KMeans聚类结果')
            plt.colorbar(scatter, ax=ax)
        
        # 层次聚类结果
        if 'hierarchical' in self.cluster_labels:
            ax = axes[1, 0]
            hier_labels = self.cluster_labels['hierarchical'][:1000]
            scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                               c=hier_labels, cmap='plasma', alpha=0.6)
            ax.set_title('层次聚类结果')
            plt.colorbar(scatter, ax=ax)
        
        # LDA主题分布
        if 'lda_topics' in self.cluster_labels:
            ax = axes[1, 1]
            lda_labels = self.cluster_labels['lda_topics'][:1000]
            scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                               c=lda_labels, cmap='tab10', alpha=0.6)
            ax.set_title('LDA主题分布')
            plt.colorbar(scatter, ax=ax)
        
        plt.tight_layout()
        plt.savefig('clustering_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 主题词云
        if 'lda' in self.topic_models:
            self._plot_topic_words()
    
    def _plot_topic_words(self):
        """绘制主题词分布"""
        topics = self.topic_models['lda']['topics']
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('LDA主题词分布', fontsize=16)
        
        for i, (ax, topic_words) in enumerate(zip(axes.flat, topics)):
            ax.barh(range(len(topic_words)), [1]*len(topic_words))
            ax.set_yticks(range(len(topic_words)))
            ax.set_yticklabels(topic_words)
            ax.set_title(f'主题 {i+1}')
            ax.set_xlabel('相对重要性')
        
        plt.tight_layout()
        plt.savefig('topic_words.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self):
        """生成分析报告"""
        print("正在生成分析报告...")
        
        report = f"""
# 文档聚类和主题生成分析报告

## 数据概览
- 总文档数: {len(self.data)}
- 文档类别数: {len(self.data['Label'].unique())}
- 文档类别分布:
{self.data['Label'].value_counts().to_string()}

## 聚类结果评估
"""
        
        # 添加聚类评估结果
        eval_results = self.evaluate_clustering()
        for method, metrics in eval_results.items():
            report += f"""
### {method.upper()}聚类
- 调整兰德指数 (ARI): {metrics['ARI']:.4f}
- 标准化互信息 (NMI): {metrics['NMI']:.4f}
- 轮廓系数: {metrics['Silhouette']:.4f}
- 发现聚类数: {metrics['n_clusters']}
"""
        
        # 添加主题模型结果
        if 'lda' in self.topic_models:
            report += """
## LDA主题分析结果
发现的主题及关键词:
"""
            for i, topic_words in enumerate(self.topic_models['lda']['topics']):
                report += f"主题{i+1}: {', '.join(topic_words[:5])}\n"
        
        report += """
## 结论和建议
1. 聚类算法比较：根据评估指标选择最佳聚类方法
2. 主题发现：LDA模型识别出的文档主题
3. 应用建议：基于聚类和主题结果的文档分类建议
"""
        
        # 保存报告
        with open('clustering_report.md', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("分析报告已保存为 clustering_report.md")
        return report

def main():
    """主函数"""
    # 初始化分析器
    analyzer = DocumentClusteringAnalyzer(
        csv_file='redis_content_export_20250807_153434.csv',
        model_path='models/moka-ai/m3e-large'
    )
    
    # 执行完整的分析流程
    try:
        # 1. 加载数据
        analyzer.load_data()
        
        # 2. 加载模型
        analyzer.load_embedding_model()
        
        # 3. 生成嵌入向量
        analyzer.generate_embeddings()
        
        # 4. 执行聚类
        analyzer.perform_clustering()
        
        # 5. 主题生成
        analyzer.perform_topic_modeling()
        
        # 6. 评估效果
        analyzer.evaluate_clustering()
        
        # 7. 可视化结果
        analyzer.visualize_results()
        
        # 8. 生成报告
        analyzer.generate_report()
        
        print("分析完成！请查看生成的图片和报告文件。")
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
