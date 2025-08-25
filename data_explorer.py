#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据探索和基础分析脚本
快速了解数据分布和特征
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 设置后端为不需要显示的模式
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import jieba

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def explore_data(csv_file):
    """探索数据基本信息"""
    print("=== 数据探索分析 ===")
    
    # 加载数据
    df = pd.read_csv(csv_file, encoding='utf-8')
    print(f"数据形状: {df.shape}")
    print(f"列名: {df.columns.tolist()}")
    
    # 基本统计信息
    print("\n=== 基本统计信息 ===")
    print(df.info())
    
    # 标签分布
    print("\n=== 文档类别分布 ===")
    label_counts = df['Label'].value_counts()
    print(label_counts)
    
    # 文档长度统计
    df['text_length'] = df['PlainText'].astype(str).str.len()
    print("\n=== 文档长度统计 ===")
    print(df['text_length'].describe())
    
    # 可视化分析
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('数据探索分析结果', fontsize=16)
    
    # 1. 标签分布饼图
    ax1 = axes[0, 0]
    label_counts.plot(kind='pie', ax=ax1, autopct='%1.1f%%')
    ax1.set_title('文档类别分布')
    ax1.set_ylabel('')
    
    # 2. 标签分布柱状图
    ax2 = axes[0, 1]
    label_counts.plot(kind='bar', ax=ax2, rot=45)
    ax2.set_title('文档类别数量')
    ax2.set_xlabel('文档类别')
    ax2.set_ylabel('数量')
    
    # 3. 文档长度分布
    ax3 = axes[1, 0]
    ax3.hist(df['text_length'], bins=50, edgecolor='black', alpha=0.7)
    ax3.set_title('文档长度分布')
    ax3.set_xlabel('文档长度（字符数）')
    ax3.set_ylabel('频次')
    
    # 4. 不同类别的文档长度箱线图
    ax4 = axes[1, 1]
    df.boxplot(column='text_length', by='Label', ax=ax4, rot=45)
    ax4.set_title('各类别文档长度分布')
    ax4.set_xlabel('文档类别')
    ax4.set_ylabel('文档长度')
    
    plt.tight_layout()
    plt.savefig('data_exploration.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 词频分析（简单版本）
    print("\n=== 进行简单词频分析 ===")
    all_text = ' '.join(df['PlainText'].astype(str))
    
    # 中文分词
    words = jieba.lcut(all_text)
    # 过滤短词和常见停用词
    words = [word for word in words if len(word.strip()) > 1 and 
             word.strip() not in {'的', '了', '在', '是', '我', '有', '和', '就', '不', 
                                 '人', '都', '一', '一个', '上', '也', '很', '到', '说', 
                                 '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}]
    
    # 统计词频
    word_freq = Counter(words)
    top_words = word_freq.most_common(20)
    
    print("前20个高频词:")
    for word, freq in top_words:
        print(f"{word}: {freq}")
    
    # 高频词可视化
    plt.figure(figsize=(12, 6))
    words_list, freqs_list = zip(*top_words)
    plt.bar(range(len(words_list)), freqs_list)
    plt.xticks(range(len(words_list)), words_list, rotation=45)
    plt.title('高频词分布')
    plt.xlabel('词汇')
    plt.ylabel('频次')
    plt.tight_layout()
    plt.savefig('word_frequency.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 按类别分析
    print("\n=== 各类别样本展示 ===")
    for label in df['Label'].unique()[:5]:  # 只展示前5个类别
        print(f"\n--- {label} ---")
        samples = df[df['Label'] == label]['PlainText'].head(2)
        for i, sample in enumerate(samples):
            print(f"样本{i+1}: {str(sample)[:200]}...")
    
    return df

if __name__ == "__main__":
    df = explore_data('redis_content_export_20250807_153434.csv')
    print("\n数据探索完成！请查看生成的图表文件。")
