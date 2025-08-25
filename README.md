# 文档聚类和主题生成系统

基于m3e-large预训练模型的中文文档聚类分析项目

## 快速开始

### 1. 环境准备
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jieba transformers torch
```

### 2. 数据格式
CSV文件需包含3列：
- LinkID: 文档ID
- Label: 文档分类标签  
- PlainText: 文档内容

### 3. 运行分析

#### 推荐方法 (m3e-large)
```bash
python3 m3e_clustering.py
```

#### 备选方法 (TF-IDF)
```bash  
python3 simplified_clustering.py
```

#### 数据探索
```bash
python3 data_explorer.py
```

## 输出文件

- `clustering_visualization_m3e.png`: 聚类可视化结果
- `clustering_report_m3e.md`: 详细分析报告
- `FINAL_SUMMARY.md`: 完整项目总结

## 性能对比

| 方法 | ARI | NMI | 轮廓系数 |
|------|-----|-----|----------|
| TF-IDF | 0.4089 | 0.6546 | 0.1520 |
| m3e-large | **0.6346** | **0.8182** | **0.1626** |

## 项目结构

```
cluster/
├── redis_content_export_20250807_153434.csv  # 数据文件 (45MB)
├── models/moka-ai/m3e-large/                  # 预训练模型 (1.3GB)
├── m3e_clustering.py                          # 主要分析脚本 (404行)
├── simplified_clustering.py                   # TF-IDF备选方案 (435行)
├── data_explorer.py                          # 数据探索 (123行)
└── 输出文件...
```

## 代码统计

- 总代码行数: 1,345行
- 核心脚本数: 4个Python文件
- 输出图表: 4个PNG文件
- 分析报告: 3个Markdown文件

## 主要成果

✅ 成功处理1,063个文档，11种类别  
✅ m3e-large模型效果显著优于TF-IDF  
✅ ARI指标提升55%，NMI指标提升25%  
✅ 生成完整的可视化和分析报告  
✅ 提供生产级别的聚类解决方案