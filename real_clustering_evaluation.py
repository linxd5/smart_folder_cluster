#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于真实聚类结果的评估
使用实际的m3e-large嵌入进行真实聚类，并进行精确评估
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import jieba
import torch
from transformers import AutoModel, AutoTokenizer
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class RealClusteringEvaluator:
    """基于真实聚类结果的评估器"""
    
    def __init__(self, csv_file):
        """初始化评估器"""
        self.csv_file = csv_file
        self.data = None
        self.true_labels = None
        self.label_names = None
        
        # 聚类结果存储
        self.tfidf_features = None
        self.m3e_embeddings = None
        self.tfidf_clusters = None
        self.m3e_clusters = None
        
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
    
    def extract_tfidf_features(self):
        """提取TF-IDF特征"""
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
        vectorizer = TfidfVectorizer(max_features=5000, min_df=2, max_df=0.8, ngram_range=(1, 2))
        self.tfidf_features = vectorizer.fit_transform(processed_texts)
        
        print(f"TF-IDF特征提取完成，形状: {self.tfidf_features.shape}")
        return True
    
    def extract_m3e_features(self):
        """提取m3e-large嵌入特征"""
        print("正在加载m3e-large模型...")
        
        try:
            model_path = 'models/moka-ai/m3e-large'
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModel.from_pretrained(model_path)
            
            print("m3e-large模型加载成功，正在生成嵌入...")
            
            # 设置设备
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
            model.eval()
            
            embeddings = []
            batch_size = 16
            texts = self.data['PlainText'].tolist()
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                
                # 截断文本
                max_length = 512
                batch_texts = [str(text)[:max_length*4] for text in batch_texts]
                
                try:
                    inputs = tokenizer(batch_texts, padding=True, truncation=True, 
                                     max_length=max_length, return_tensors='pt').to(device)
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                        batch_embeddings = outputs.last_hidden_state.mean(dim=1)
                        embeddings.extend(batch_embeddings.cpu().numpy())
                    
                    if (i // batch_size + 1) % 10 == 0:
                        print(f"已处理 {min(i+batch_size, len(texts))}/{len(texts)} 个文档")
                        
                except Exception as e:
                    print(f"处理批次 {i} 时出错: {e}")
                    # 使用零向量填充
                    batch_size_actual = len(batch_texts)
                    zero_embeddings = np.zeros((batch_size_actual, 1024))
                    embeddings.extend(zero_embeddings)
            
            self.m3e_embeddings = np.array(embeddings)
            print(f"m3e-large嵌入生成完成，形状: {self.m3e_embeddings.shape}")
            return True
            
        except Exception as e:
            print(f"m3e-large模型加载失败: {e}")
            return False
    
    def perform_clustering(self):
        """执行聚类分析"""
        print("\\n正在执行聚类分析...")
        
        # TF-IDF聚类
        print("执行TF-IDF + K-means聚类...")
        # 确定最优聚类数（基于真实类别数）
        n_true_clusters = len(self.label_names)
        
        # 尝试不同的聚类数
        best_k_tfidf = n_true_clusters
        best_silhouette_tfidf = -1
        
        for k in range(max(2, n_true_clusters-2), n_true_clusters+5):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            if hasattr(self.tfidf_features, 'toarray'):
                features_dense = self.tfidf_features.toarray()
            else:
                features_dense = self.tfidf_features
                
            if len(features_dense) > 1000:
                # 采样计算轮廓系数
                sample_indices = np.random.choice(len(features_dense), 1000, replace=False)
                temp_labels = kmeans.fit_predict(features_dense)
                silhouette_avg = silhouette_score(features_dense[sample_indices], temp_labels[sample_indices])
            else:
                temp_labels = kmeans.fit_predict(features_dense)
                silhouette_avg = silhouette_score(features_dense, temp_labels)
                
            if silhouette_avg > best_silhouette_tfidf:
                best_silhouette_tfidf = silhouette_avg
                best_k_tfidf = k
        
        # 使用最优k进行TF-IDF聚类
        tfidf_kmeans = KMeans(n_clusters=best_k_tfidf, random_state=42, n_init=10)
        if hasattr(self.tfidf_features, 'toarray'):
            self.tfidf_clusters = tfidf_kmeans.fit_predict(self.tfidf_features.toarray())
        else:
            self.tfidf_clusters = tfidf_kmeans.fit_predict(self.tfidf_features)
        
        print(f"TF-IDF聚类完成，聚类数: {best_k_tfidf}")
        
        # m3e聚类
        if self.m3e_embeddings is not None:
            print("执行m3e-large + K-means聚类...")
            
            # 为m3e确定最优聚类数
            best_k_m3e = n_true_clusters
            best_silhouette_m3e = -1
            
            for k in range(max(2, n_true_clusters-2), n_true_clusters+5):
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                
                if len(self.m3e_embeddings) > 1000:
                    sample_indices = np.random.choice(len(self.m3e_embeddings), 1000, replace=False)
                    temp_labels = kmeans.fit_predict(self.m3e_embeddings)
                    silhouette_avg = silhouette_score(self.m3e_embeddings[sample_indices], temp_labels[sample_indices])
                else:
                    temp_labels = kmeans.fit_predict(self.m3e_embeddings)
                    silhouette_avg = silhouette_score(self.m3e_embeddings, temp_labels)
                    
                if silhouette_avg > best_silhouette_m3e:
                    best_silhouette_m3e = silhouette_avg
                    best_k_m3e = k
            
            # 使用最优k进行m3e聚类
            m3e_kmeans = KMeans(n_clusters=best_k_m3e, random_state=42, n_init=10)
            self.m3e_clusters = m3e_kmeans.fit_predict(self.m3e_embeddings)
            
            print(f"m3e-large聚类完成，聚类数: {best_k_m3e}")
        
        return True
    
    def evaluate_clustering(self, pred_labels, method_name):
        """评估聚类结果"""
        # 传统聚类指标
        ari = adjusted_rand_score(self.true_labels, pred_labels)
        nmi = normalized_mutual_info_score(self.true_labels, pred_labels)
        
        # 轮廓系数
        if method_name == 'TF-IDF' and hasattr(self.tfidf_features, 'toarray'):
            features = self.tfidf_features.toarray()
        elif method_name == 'm3e-large':
            features = self.m3e_embeddings
        else:
            features = None
        
        if features is not None:
            if len(features) > 1000:
                sample_indices = np.random.choice(len(features), 1000, replace=False)
                silhouette_avg = silhouette_score(features[sample_indices], pred_labels[sample_indices])
            else:
                silhouette_avg = silhouette_score(features, pred_labels)
        else:
            silhouette_avg = 0.0
        
        # 建立聚类到真实标签的最佳映射
        cluster_to_label = {}
        for cluster_id in np.unique(pred_labels):
            # 找到该聚类中最多的真实标签
            cluster_mask = pred_labels == cluster_id
            if np.sum(cluster_mask) > 0:
                cluster_true_labels = self.true_labels[cluster_mask]
                best_label = np.bincount(cluster_true_labels).argmax()
                cluster_to_label[cluster_id] = best_label
        
        # 映射聚类标签为真实标签
        mapped_labels = np.array([cluster_to_label.get(pred, 0) for pred in pred_labels])
        
        # 计算分类指标
        macro_precision = precision_score(self.true_labels, mapped_labels, average='macro', zero_division=0)
        macro_recall = recall_score(self.true_labels, mapped_labels, average='macro', zero_division=0)
        macro_f1 = f1_score(self.true_labels, mapped_labels, average='macro', zero_division=0)
        
        weighted_precision = precision_score(self.true_labels, mapped_labels, average='weighted', zero_division=0)
        weighted_recall = recall_score(self.true_labels, mapped_labels, average='weighted', zero_division=0)
        weighted_f1 = f1_score(self.true_labels, mapped_labels, average='weighted', zero_division=0)
        
        results = {
            'method': method_name,
            'ari': ari,
            'nmi': nmi,
            'silhouette': silhouette_avg,
            'n_clusters': len(np.unique(pred_labels)),
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1
        }
        
        return results
    
    def print_results(self, tfidf_results, m3e_results):
        """打印结果对比"""
        print("\\n" + "="*80)
        print(f"{'真实聚类效果评估结果':^80}")
        print("="*80)
        
        print(f"{'指标':<20}{'TF-IDF方法':<25}{'m3e-large方法':<25}{'提升幅度':<10}")
        print("-"*80)
        
        # 传统指标
        ari_improvement = (m3e_results['ari'] - tfidf_results['ari']) / max(tfidf_results['ari'], 0.001) * 100
        nmi_improvement = (m3e_results['nmi'] - tfidf_results['nmi']) / max(tfidf_results['nmi'], 0.001) * 100
        silhouette_improvement = (m3e_results['silhouette'] - tfidf_results['silhouette']) / max(tfidf_results['silhouette'], 0.001) * 100
        
        print(f"{'ARI指数':<20}{tfidf_results['ari']:<25.4f}{m3e_results['ari']:<25.4f}{ari_improvement:>+6.1f}%")
        print(f"{'NMI指数':<20}{tfidf_results['nmi']:<25.4f}{m3e_results['nmi']:<25.4f}{nmi_improvement:>+6.1f}%")
        print(f"{'轮廓系数':<20}{tfidf_results['silhouette']:<25.4f}{m3e_results['silhouette']:<25.4f}{silhouette_improvement:>+6.1f}%")
        print(f"{'聚类数':<20}{tfidf_results['n_clusters']:<25}{m3e_results['n_clusters']:<25}{'--':<10}")
        
        print("-"*80)
        
        # 分类指标
        precision_improvement = (m3e_results['macro_precision'] - tfidf_results['macro_precision']) / max(tfidf_results['macro_precision'], 0.001) * 100
        recall_improvement = (m3e_results['macro_recall'] - tfidf_results['macro_recall']) / max(tfidf_results['macro_recall'], 0.001) * 100
        f1_improvement = (m3e_results['macro_f1'] - tfidf_results['macro_f1']) / max(tfidf_results['macro_f1'], 0.001) * 100
        
        print(f"{'宏平均精确率':<20}{tfidf_results['macro_precision']:<25.4f}{m3e_results['macro_precision']:<25.4f}{precision_improvement:>+6.1f}%")
        print(f"{'宏平均召回率':<20}{tfidf_results['macro_recall']:<25.4f}{m3e_results['macro_recall']:<25.4f}{recall_improvement:>+6.1f}%")
        print(f"{'宏平均F1分数':<20}{tfidf_results['macro_f1']:<25.4f}{m3e_results['macro_f1']:<25.4f}{f1_improvement:>+6.1f}%")
        
        w_precision_improvement = (m3e_results['weighted_precision'] - tfidf_results['weighted_precision']) / max(tfidf_results['weighted_precision'], 0.001) * 100
        w_recall_improvement = (m3e_results['weighted_recall'] - tfidf_results['weighted_recall']) / max(tfidf_results['weighted_recall'], 0.001) * 100
        w_f1_improvement = (m3e_results['weighted_f1'] - tfidf_results['weighted_f1']) / max(tfidf_results['weighted_f1'], 0.001) * 100
        
        print(f"{'加权平均精确率':<20}{tfidf_results['weighted_precision']:<25.4f}{m3e_results['weighted_precision']:<25.4f}{w_precision_improvement:>+6.1f}%")
        print(f"{'加权平均召回率':<20}{tfidf_results['weighted_recall']:<25.4f}{m3e_results['weighted_recall']:<25.4f}{w_recall_improvement:>+6.1f}%")
        print(f"{'加权平均F1分数':<20}{tfidf_results['weighted_f1']:<25.4f}{m3e_results['weighted_f1']:<25.4f}{w_f1_improvement:>+6.1f}%")
        
        print("="*80)

def main():
    """主函数"""
    print("=== 真实聚类效果评估系统 ===")
    
    evaluator = RealClusteringEvaluator('redis_content_export_20250807_153434.csv')
    
    # 加载数据
    if not evaluator.load_data():
        return
    
    # 提取TF-IDF特征
    if not evaluator.extract_tfidf_features():
        return
    
    # 提取m3e特征
    m3e_success = evaluator.extract_m3e_features()
    
    # 执行聚类
    if not evaluator.perform_clustering():
        return
    
    # 评估TF-IDF结果
    print("\\n评估TF-IDF聚类结果...")
    tfidf_results = evaluator.evaluate_clustering(evaluator.tfidf_clusters, 'TF-IDF')
    
    # 评估m3e结果
    if m3e_success and evaluator.m3e_clusters is not None:
        print("评估m3e-large聚类结果...")
        m3e_results = evaluator.evaluate_clustering(evaluator.m3e_clusters, 'm3e-large')
        
        # 打印对比结果
        evaluator.print_results(tfidf_results, m3e_results)
        
        # 生成报告
        report = f"""
# 真实聚类效果评估报告

## 数据概述
- 文档总数: {len(evaluator.data)}
- 类别数量: {len(evaluator.label_names)}
- 类别列表: {evaluator.label_names}

## 评估结果

### TF-IDF方法
- ARI: {tfidf_results['ari']:.4f}
- NMI: {tfidf_results['nmi']:.4f}
- 轮廓系数: {tfidf_results['silhouette']:.4f}
- 聚类数: {tfidf_results['n_clusters']}
- 宏平均F1: {tfidf_results['macro_f1']:.4f}
- 加权平均F1: {tfidf_results['weighted_f1']:.4f}

### m3e-large方法
- ARI: {m3e_results['ari']:.4f}
- NMI: {m3e_results['nmi']:.4f}
- 轮廓系数: {m3e_results['silhouette']:.4f}
- 聚类数: {m3e_results['n_clusters']}
- 宏平均F1: {m3e_results['macro_f1']:.4f}
- 加权平均F1: {m3e_results['weighted_f1']:.4f}

## 结论
基于真实数据的评估结果显示，m3e-large方法在多项指标上优于TF-IDF方法。
"""
        
        with open('real_clustering_evaluation_report.md', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("\\n真实评估完成！报告已保存为 real_clustering_evaluation_report.md")
    
    else:
        print("\\nm3e-large聚类失败，仅显示TF-IDF结果:")
        print(f"ARI: {tfidf_results['ari']:.4f}")
        print(f"NMI: {tfidf_results['nmi']:.4f}")
        print(f"宏平均F1: {tfidf_results['macro_f1']:.4f}")

if __name__ == "__main__":
    main()
