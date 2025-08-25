#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于m3e-large模型的文档聚类分析
使用本地模型进行嵌入向量生成
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.manifold import TSNE
import jieba
import torch
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class M3EDocumentAnalyzer:
    """基于m3e-large的文档聚类分析器"""
    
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
        self.tokenizer = None
        self.cluster_labels = {}
        
    def load_data(self):
        """加载和预处理数据"""
        print("正在加载数据...")
        self.data = pd.read_csv(self.csv_file, encoding='utf-8')
        
        # 数据清洗
        self.data = self.data.dropna(subset=['PlainText'])
        self.data = self.data[self.data['PlainText'].str.strip() != '']
        
        print(f"数据形状: {self.data.shape}")
        print(f"类别分布:")
        print(self.data['Label'].value_counts())
        
        return self.data
    
    def load_m3e_model(self):
        """尝试加载m3e-large模型"""
        try:
            print("正在尝试加载m3e-large模型...")
            
            # 检查模型目录
            if os.path.exists(self.model_path):
                print(f"找到模型目录: {self.model_path}")
                
                # 尝试使用transformers直接加载
                try:
                    from transformers import AutoModel, AutoTokenizer
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                    self.model = AutoModel.from_pretrained(self.model_path)
                    print("使用transformers成功加载模型！")
                    return True
                except Exception as e:
                    print(f"使用transformers加载失败: {e}")
            
            # 如果本地模型加载失败，尝试使用sentence-transformers
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer('moka-ai/m3e-large')
                print("使用sentence-transformers在线加载模型成功！")
                return True
            except Exception as e:
                print(f"在线加载也失败: {e}")
                
            return False
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False
    
    def generate_embeddings_with_transformers(self, batch_size=16):
        """使用transformers生成嵌入向量"""
        print("正在使用transformers生成嵌入向量...")
        
        texts = self.data['PlainText'].tolist()
        embeddings = []
        
        # 设置设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        self.model.eval()
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # 截断文本到最大长度
            max_length = 512
            batch_texts = [text[:max_length*4] for text in batch_texts]  # 粗略估计字符到token的比率
            
            try:
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors='pt'
                ).to(device)
                
                # 生成嵌入
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    # 使用CLS token或平均池化
                    if hasattr(outputs, 'last_hidden_state'):
                        # 平均池化
                        batch_embeddings = outputs.last_hidden_state.mean(dim=1)
                    else:
                        batch_embeddings = outputs[0].mean(dim=1)
                    
                    embeddings.extend(batch_embeddings.cpu().numpy())
                
                print(f"已处理 {min(i+batch_size, len(texts))}/{len(texts)} 个文档")
                
            except Exception as e:
                print(f"处理批次 {i} 时出错: {e}")
                # 如果出错，使用零向量填充
                batch_size_actual = len(batch_texts)
                zero_embeddings = np.zeros((batch_size_actual, 768))  # 假设768维
                embeddings.extend(zero_embeddings)
        
        self.embeddings = np.array(embeddings)
        print(f"嵌入向量生成完成，形状: {self.embeddings.shape}")
        return self.embeddings
    
    def generate_embeddings_with_sentence_transformers(self, batch_size=32):
        """使用sentence-transformers生成嵌入向量"""
        print("正在使用sentence-transformers生成嵌入向量...")
        
        texts = self.data['PlainText'].tolist()
        
        # 分批处理
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            try:
                batch_embeddings = self.model.encode(batch_texts, show_progress_bar=True)
                embeddings.extend(batch_embeddings)
                print(f"已处理 {min(i+batch_size, len(texts))}/{len(texts)} 个文档")
            except Exception as e:
                print(f"处理批次 {i} 时出错: {e}")
                # 使用零向量填充
                zero_embeddings = np.zeros((len(batch_texts), 768))
                embeddings.extend(zero_embeddings)
        
        self.embeddings = np.array(embeddings)
        print(f"嵌入向量生成完成，形状: {self.embeddings.shape}")
        return self.embeddings
    
    def generate_embeddings(self):
        """生成文档嵌入向量"""
        if hasattr(self.model, 'encode'):
            # sentence-transformers模型
            return self.generate_embeddings_with_sentence_transformers()
        else:
            # transformers模型
            return self.generate_embeddings_with_transformers()
    
    def perform_clustering(self):
        """执行聚类分析"""
        print("正在执行聚类分析...")
        
        # 确定最优聚类数
        print("正在确定最优聚类数...")
        inertias = []
        silhouette_scores = []
        K_range = range(2, min(21, len(self.data)//10))
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans_labels = kmeans.fit_predict(self.embeddings)
            inertias.append(kmeans.inertia_)
            
            # 计算轮廓系数（如果样本太多则采样计算）
            if len(self.embeddings) > 1000:
                sample_indices = np.random.choice(len(self.embeddings), 1000, replace=False)
                silhouette_avg = silhouette_score(self.embeddings[sample_indices], kmeans_labels[sample_indices])
            else:
                silhouette_avg = silhouette_score(self.embeddings, kmeans_labels)
            silhouette_scores.append(silhouette_avg)
        
        # 选择最优k值
        optimal_k = K_range[np.argmax(silhouette_scores)]
        print(f"最优聚类数: {optimal_k}")
        
        # 执行最优聚类
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        self.cluster_labels['kmeans'] = kmeans.fit_predict(self.embeddings)
        
        # 如果数据量不太大，也执行层次聚类
        if len(self.data) < 1000:
            print("执行层次聚类...")
            hierarchical = AgglomerativeClustering(n_clusters=optimal_k)
            self.cluster_labels['hierarchical'] = hierarchical.fit_predict(self.embeddings)
        
        print("聚类分析完成！")
        return self.cluster_labels
    
    def evaluate_clustering(self):
        """评估聚类效果"""
        print("\\n正在评估聚类效果...")
        
        # 真实标签
        true_labels = pd.Categorical(self.data['Label']).codes
        
        evaluation_results = {}
        
        for method, pred_labels in self.cluster_labels.items():
            # 计算评估指标
            ari = adjusted_rand_score(true_labels, pred_labels)
            nmi = normalized_mutual_info_score(true_labels, pred_labels)
            
            # 轮廓系数
            if len(self.embeddings) > 1000:
                sample_indices = np.random.choice(len(self.embeddings), 1000, replace=False)
                silhouette_avg = silhouette_score(self.embeddings[sample_indices], pred_labels[sample_indices])
            else:
                silhouette_avg = silhouette_score(self.embeddings, pred_labels)
            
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
    
    def visualize_results(self):
        """可视化聚类结果"""
        print("\\n正在生成可视化结果...")
        
        # 使用t-SNE降维
        print("执行t-SNE降维...")
        sample_size = min(1000, len(self.embeddings))
        sample_indices = np.random.choice(len(self.embeddings), sample_size, replace=False)
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, sample_size-1))
        embeddings_2d = tsne.fit_transform(self.embeddings[sample_indices])
        
        # 创建可视化
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('文档聚类结果可视化 (基于m3e-large嵌入)', fontsize=16)
        
        # 真实标签分布
        ax = axes[0]
        true_labels = self.data.iloc[sample_indices]['Label']
        unique_labels = true_labels.unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = true_labels == label
            ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                      c=[colors[i]], label=label, alpha=0.6, s=30)
        ax.set_title('真实标签分布')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # KMeans聚类结果
        if 'kmeans' in self.cluster_labels:
            ax = axes[1]
            kmeans_labels = [self.cluster_labels['kmeans'][i] for i in sample_indices]
            scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                               c=kmeans_labels, cmap='viridis', alpha=0.6, s=30)
            ax.set_title('KMeans聚类结果')
            plt.colorbar(scatter, ax=ax)
        
        plt.tight_layout()
        plt.savefig('clustering_visualization_m3e.png', dpi=300, bbox_inches='tight')
        print("可视化结果已保存为 clustering_visualization_m3e.png")
    
    def generate_report(self):
        """生成分析报告"""
        print("\\n正在生成分析报告...")
        
        eval_results = self.evaluate_clustering()
        
        report = f"""
# 文档聚类分析报告 (基于m3e-large嵌入)

## 数据概览
- 总文档数: {len(self.data)}
- 文档类别数: {len(self.data['Label'].unique())}
- 嵌入向量维度: {self.embeddings.shape[1]}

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
        
        report += """
## 分析结论

### 模型优势
- m3e-large是专门为中文优化的嵌入模型，能更好地理解中文语义
- 相比TF-IDF，深度学习嵌入能捕获更丰富的语义信息
- 聚类效果应该比基于TF-IDF的方法更好

### 评估指标说明
1. **ARI (调整兰德指数)**: 衡量聚类结果与真实标签的一致性，取值范围[-1,1]，越接近1越好
2. **NMI (标准化互信息)**: 衡量聚类结果的信息量，取值范围[0,1]，越接近1越好  
3. **轮廓系数**: 衡量簇内紧密度和簇间分离度，取值范围[-1,1]，越接近1越好

### 应用建议
1. 基于聚类结果进行文档自动分类
2. 用于相似文档检索和推荐
3. 支持文档库的智能组织和管理
"""
        
        # 保存报告
        with open('clustering_report_m3e.md', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("分析报告已保存为 clustering_report_m3e.md")
        return report

def main():
    """主函数"""
    print("=== 基于m3e-large的文档聚类分析系统 ===")
    
    # 初始化分析器
    analyzer = M3EDocumentAnalyzer(
        csv_file='redis_content_export_20250807_153434.csv',
        model_path='models/moka-ai/m3e-large'
    )
    
    try:
        # 1. 加载数据
        analyzer.load_data()
        
        # 2. 尝试加载模型
        model_loaded = analyzer.load_m3e_model()
        
        if not model_loaded:
            print("\\n警告: 无法加载m3e-large模型")
            print("建议: 检查模型路径或网络连接")
            print("回退方案: 可以使用simplified_clustering.py进行基于TF-IDF的分析")
            return
        
        # 3. 生成嵌入向量
        analyzer.generate_embeddings()
        
        # 4. 执行聚类
        analyzer.perform_clustering()
        
        # 5. 可视化结果
        analyzer.visualize_results()
        
        # 6. 生成报告
        analyzer.generate_report()
        
        print("\\n=== 分析完成! ===")
        print("请查看以下输出文件:")
        print("- clustering_visualization_m3e.png (可视化结果)")
        print("- clustering_report_m3e.md (详细分析报告)")
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        print("\\n建议使用simplified_clustering.py进行基于TF-IDF的分析")

if __name__ == "__main__":
    main()
