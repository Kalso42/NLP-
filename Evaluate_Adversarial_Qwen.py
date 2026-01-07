import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import TensorDataset, DataLoader, SequentialSampler
from tqdm import tqdm


# ===================================================================
# 1. 性能评估函数 (保持与实验一一致)
# ===================================================================
def evaluate_performance(predictions, true_labels, model_name=""):
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)

    print("\n" + "=" * 10 + f" {model_name} 对抗评估报告 " + "=" * 10)
    accuracy = np.mean(predictions == true_labels)
    print(f"总体准确率 (Accuracy): {accuracy:.4f}")

    fraud_indices = np.where(true_labels == 1)[0]
    if len(fraud_indices) > 0:
        acc_fraud = np.mean(predictions[fraud_indices] == true_labels[fraud_indices])
        print(f"诈骗类准确率 (Fraud Accuracy): {acc_fraud:.4f} (识别成功的改写样本数)")

    nonfraud_indices = np.where(true_labels == 0)[0]
    if len(nonfraud_indices) > 0:
        acc_nonfraud = np.mean(predictions[nonfraud_indices] == true_labels[nonfraud_indices])
        print(f"非诈骗类准确率 (Non-Fraud Accuracy): {acc_nonfraud:.4f}")
    print("=" * 40)


# ===================================================================
# 2. 数据加载函数 (处理对抗测试集)
# ===================================================================
def load_test_data(filepath):
    df = pd.read_csv(filepath)
    df = df.dropna(subset=['is_fraud']).copy()
    # 统一转换标签格式 (支持 True/False 字符串)
    df['is_fraud'] = df['is_fraud'].apply(lambda x: 1 if str(x).lower() == 'true' or str(x) == '1' else 0)
    texts = df['specific_dialogue_content'].astype(str).tolist()
    labels = df['is_fraud'].tolist()
    return texts, labels


# ===================================================================
# 3. 主测试程序
# ===================================================================
if __name__ == "__main__":
    # 路径配置
    MODEL_PATH = './qwen_fraud_finetuned'  # 加载你微调好的模型
    ADVERSARIAL_CSV = '对抗测试集_BERT_Attack.csv'  # 你改写后的数据集

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # --- 1. 加载模型和分词器 ---
    print(f"正在加载微调后的模型: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)
    model.to(device)
    model.eval()

    # --- 2. 加载对抗数据 ---
    print(f"正在加载对抗数据集: {ADVERSARIAL_CSV}")
    test_texts, test_labels = load_test_data(ADVERSARIAL_CSV)

    # --- 3. 编码转换 ---
    encoded_test = tokenizer.batch_encode_plus(
        test_texts,
        add_special_tokens=True,
        max_length=256,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    batch_size = 16
    dataset = TensorDataset(encoded_test['input_ids'], encoded_test['attention_mask'])
    dataloader = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=batch_size)

    # --- 4. 执行预测 ---
    predictions = []
    print("开始在对抗数据集上进行测试...")
    for batch in tqdm(dataloader, desc="正在预测"):
        batch = tuple(t.to(device) for t in batch)
        b_input_ids, b_input_mask = batch
        with torch.no_grad():
            outputs = model(b_input_ids, attention_mask=b_input_mask)

        logits = outputs.logits.detach().cpu().numpy()
        predictions.extend(np.argmax(logits, axis=1).flatten())

    # --- 5. 展示结果 ---
    evaluate_performance(predictions, test_labels, model_name="Qwen (微调后) @ 对抗数据")