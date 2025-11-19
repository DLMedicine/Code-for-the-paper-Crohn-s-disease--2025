"""
核心算法：BERT文本特征提取
用途：从病历文本中提取语义特征用于患者表征
"""

import pandas as pd
import torch
from transformers import BertModel, BertTokenizer
from sklearn.decomposition import PCA
from tqdm import tqdm


# ========== 1. BERT特征提取 ==========
class BERTFeatureExtractor:
    """BERT文本特征提取器"""

    def __init__(self, model_path, device='cuda'):
        """
        初始化BERT模型
        Args:
            model_path: BERT模型路径
            device: 计算设备 ('cuda' or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        # 加载模型和分词器
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model = BertModel.from_pretrained(model_path).to(self.device)
        self.model.eval()

    def extract_features(self, texts, max_length=512, batch_size=16):
        """
        批量提取文本特征
        Args:
            texts: 文本列表
            max_length: 最大序列长度
            batch_size: 批处理大小
        Returns:
            features: [n_texts, hidden_size] 特征矩阵
        """
        features = []

        # 批处理
        for i in tqdm(range(0, len(texts), batch_size), desc="提取BERT特征"):
            batch_texts = texts[i:i + batch_size]

            # 分词和编码
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=max_length
            ).to(self.device)

            # 前向传播
            with torch.no_grad():
                outputs = self.model(**inputs)
                # 使用[CLS] token的输出作为句子表征
                cls_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                features.extend(cls_features)

        return features


# ========== 2. PCA降维 ==========
def reduce_dimensions(features, n_components=50):
    """
    使用PCA降维
    Args:
        features: [n_samples, n_features] 原始特征
        n_components: 保留的主成分数量
    Returns:
        reduced_features: [n_samples, n_components] 降维后特征
        pca: PCA对象
    """
    print(f"使用PCA降维至 {n_components} 维...")
    pca = PCA(n_components=n_components)
    reduced_features = pca.fit_transform(features)

    # 打印解释方差比
    explained_var = sum(pca.explained_variance_ratio_)
    print(f"前{n_components}个主成分解释了 {explained_var:.2%} 的方差")

    return reduced_features, pca


# ========== 3. 主函数 ==========
def extract_clinical_text_features(text_file, model_path,
                                   output_dir='output',
                                   max_length=512,
                                   n_components=50):
    """
    从临床文本中提取BERT特征
    Args:
        text_file: 包含text列的CSV文件
        model_path: BERT模型路径
        output_dir: 输出目录
        max_length: BERT最大序列长度
        n_components: PCA降维维度
    Returns:
        df_features: 包含特征的DataFrame
    """
    # 1. 读取数据
    print(f"读取文本数据: {text_file}")
    df = pd.read_csv(text_file)

    if 'text' not in df.columns:
        raise ValueError("数据中必须包含'text'列")

    texts = df['text'].tolist()
    patient_ids = df['hadm_id'].tolist() if 'hadm_id' in df.columns else None

    # 2. BERT特征提取
    extractor = BERTFeatureExtractor(model_path)
    features = extractor.extract_features(texts, max_length=max_length)

    # 3. 保存完整特征
    df_full = pd.DataFrame(
        features,
        columns=[f'feature_{i+1}' for i in range(len(features[0]))]
    )
    if patient_ids:
        df_full['hadm_id'] = patient_ids

    df_full.to_csv(f'{output_dir}/text_features_full.csv', index=False)
    print(f"完整特征已保存: {output_dir}/text_features_full.csv")

    # 4. PCA降维
    reduced_features, pca = reduce_dimensions(features, n_components)

    # 5. 保存降维特征
    df_reduced = pd.DataFrame(
        reduced_features,
        columns=[f'PC{i+1}' for i in range(n_components)]
    )
    if patient_ids:
        df_reduced['hadm_id'] = patient_ids

    df_reduced.to_csv(f'{output_dir}/text_features_pca.csv', index=False)
    print(f"降维特征已保存: {output_dir}/text_features_pca.csv")

    return df_full, df_reduced, pca


# ========== 4. 示例用法 ==========
if __name__ == "__main__":
    # 配置参数
    text_file = 'data/clinical_notes.csv'  # 包含text和hadm_id列
    model_path = 'models/bert-base-clinical'  # BERT模型路径
    output_dir = 'output/text_features'

    # 提取特征
    df_full, df_reduced, pca = extract_clinical_text_features(
        text_file=text_file,
        model_path=model_path,
        output_dir=output_dir,
        max_length=512,  # BERT最大长度
        n_components=50  # PCA保留50维
    )

    print("\n特征提取完成！")
    print(f"完整特征维度: {df_full.shape}")
    print(f"降维后维度: {df_reduced.shape}")
