import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC


def load_and_prepare_data(train_filepath, test_filepath):
    """
    加载、清洗并准备训练集和测试集数据。

    Args:
        train_filepath (str): 训练集 CSV 文件的路径。
        test_filepath (str): 测试集 CSV 文件的路径。

    Returns:
        tuple: 包含四个列表 (train_texts, train_labels, test_texts, test_labels)
               如果文件未找到，则返回 (None, None, None, None)。
    """
    try:
        train_df = pd.read_csv(train_filepath)
        test_df = pd.read_csv(test_filepath)
        print("训练集和测试集文件加载成功！")
        print(f"原始训练集数量: {len(train_df)} 条")
        print(f"原始测试集数量: {len(test_df)} 条")
        print("-" * 30)
    except FileNotFoundError as e:
        print(f"错误：文件未找到。请确保文件路径正确。")
        print(e)
        return None, None, None, None

    def _clean_and_extract(df):
        """内部辅助函数，用于清洗单个DataFrame"""
        # 丢弃 'is_fraud' 列中没有标签的行
        df.dropna(subset=['is_fraud'], inplace=True)
        # 将 is_fraud 列转换为整数 (True -> 1, False -> 0)
        df['is_fraud'] = df['is_fraud'].astype(int)
        # 提取需要的列
        texts = df['specific_dialogue_content'].tolist()
        labels = df['is_fraud'].tolist()
        return texts, labels

    train_texts, train_labels = _clean_and_extract(train_df)
    test_texts, test_labels = _clean_and_extract(test_df)

    print(f"处理后的训练集数量: {len(train_texts)} 条")
    print(f"处理后的测试集数量: {len(test_texts)} 条")

    return train_texts, train_labels, test_texts, test_labels


def train_and_predict_svm(train_texts, train_labels, test_texts):
    """
    使用SVM模型进行训练和预测。

    Args:
        train_texts (list): 训练集的对话文本。
        train_labels (list): 训练集的标签。
        test_texts (list): 测试集的对话文本。

    Returns:
        np.array: 模型对测试集的预测结果。
    """
    # 1. 创建并训练 TF-IDF 向量化器
    vectorizer = TfidfVectorizer(max_features=5000)
    train_vectors = vectorizer.fit_transform(train_texts)

    # 2. 训练 SVM 模型
    print("[SVM] 正在训练 SVM 分类器...")

    svm_model = SVC(kernel='linear')
    svm_model.fit(train_vectors, train_labels)

    print("[SVM] 模型训练完成！")

    # 3. 在测试集上进行预测
    print("[SVM] 正在对测试集进行预测...")

    test_vectors = vectorizer.transform(test_texts)
    predictions = svm_model.predict(test_vectors)

    print(f"[SVM] 预测出 {len(predictions)} 条结果。")
    return predictions


def evaluate_performance(predictions, true_labels, model_name=""):
    """
    计算并打印分类模型的性能指标。

    Args:
        predictions (np.array or list): 模型的预测结果。
        true_labels (np.array or list): 真实的标签。
        model_name (str): 模型的名称，用于打印标题。
    """
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)

    print("\n" + "=" * 10 + f" {model_name} 模型性能评估 " + "=" * 10)

    # --- 总体准确率 (accuracy) ---
    accuracy = np.mean(predictions == true_labels)
    print(f"预测正确的总数量: {np.sum(predictions == true_labels)}")
    print(f"总样本数量: {len(true_labels)}")
    print(f"总体准确率 (accuracy): {accuracy:.4f}")
    print("-" * 30)

    # --- 诈骗类准确率 (accuracy_fraud) ---
    fraud_indices = np.where(true_labels == 1)[0]
    total_fraud_samples = len(fraud_indices)
    if total_fraud_samples > 0:
        correct_fraud_predictions = np.sum(predictions[fraud_indices] == true_labels[fraud_indices])
        accuracy_fraud = correct_fraud_predictions / total_fraud_samples
        print(f"诈骗样本中预测正确的数量: {correct_fraud_predictions}")
        print(f"总诈骗样本数量: {total_fraud_samples}")
        print(f"诈骗类准确率 (accuracy_fraud): {accuracy_fraud:.4f}")
    else:
        print("测试集中没有诈骗样本。")
    print("-" * 30)

    # --- 非诈骗类准确率 (accuracy_nonfraud) ---
    nonfraud_indices = np.where(true_labels == 0)[0]
    total_nonfraud_samples = len(nonfraud_indices)
    if total_nonfraud_samples > 0:
        correct_nonfraud_predictions = np.sum(predictions[nonfraud_indices] == true_labels[nonfraud_indices])
        accuracy_nonfraud = correct_nonfraud_predictions / total_nonfraud_samples
        print(f"非诈骗样本中预测正确的数量: {correct_nonfraud_predictions}")
        print(f"总非诈骗样本数量: {total_nonfraud_samples}")
        print(f"非诈骗类准确率 (accuracy_nonfraud): {accuracy_nonfraud:.4f}")
    else:
        print("测试集中没有非诈骗样本。")


# ===================================================================
#                       主程序执行部分
# ===================================================================
if __name__ == "__main__":

    # 1. 定义文件路径
    train_csv_path = '训练集结果.csv'
    test_csv_path = '测试集结果.csv'

    # 2. 加载并准备数据
    data = load_and_prepare_data(train_csv_path, test_csv_path)

    # 检查数据是否加载成功
    if data[0] is not None:
        train_texts, train_labels, test_texts, test_labels = data

        # 3. 使用 SVM 模型进行训练和预测
        svm_predictions = train_and_predict_svm(train_texts, train_labels, test_texts)

        # 4. 评估模型性能
        evaluate_performance(svm_predictions, test_labels, model_name="SVM")