import pandas as pd
import numpy as np
import torch
import os
from transformers import BertTokenizer, BertForSequenceClassification, AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm  # 引入进度条库


# ===================================================================
#                       数据加载与准备部分
# ===================================================================
def load_and_prepare_data(train_filepath, test_filepath):
    train_df = pd.read_csv(train_filepath)
    test_df = pd.read_csv(test_filepath)
    print(f"原始训练集数量: {len(train_df)} 条")
    print(f"原始测试集数量: {len(test_df)} 条")
    print("-" * 30)

    def _clean_and_extract(df):
        # 确保标签列不为空
        df = df.dropna(subset=['is_fraud']).copy()
        df['is_fraud'] = df['is_fraud'].astype(int)
        texts = df['specific_dialogue_content'].astype(str).tolist()  # 确保是字符串
        labels = df['is_fraud'].tolist()
        return texts, labels

    train_texts, train_labels = _clean_and_extract(train_df)
    test_texts, test_labels = _clean_and_extract(test_df)

    print(f"处理后的训练集数量: {len(train_texts)} 条")
    print(f"处理后的测试集数量: {len(test_texts)} 条")

    return train_texts, train_labels, test_texts, test_labels


# ===================================================================
#                       性能评估部分
# ===================================================================
def evaluate_performance(predictions, true_labels, model_name=""):
    """
    计算并打印分类模型的性能指标。
    """
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)

    print("\n" + "=" * 10 + f" {model_name} 模型性能评估 " + "=" * 10)

    accuracy = np.mean(predictions == true_labels)
    print(f"预测正确的总数量: {np.sum(predictions == true_labels)}")
    print(f"总样本数量: {len(true_labels)}")
    print(f"总体准确率 (accuracy): {accuracy:.4f}")
    print("-" * 30)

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


def train_and_predict_qwen(train_texts, train_labels, test_texts, test_labels=None):
    """
    使用Qwen模型进行训练(微调)和预测，并在微调前进行评估，微调后保存模型。
    """
    model_local_path = '/tmp/pycharm_project_891/qwen_local'
    save_model_path = './qwen_fraud_finetuned'  # 微调后模型的保存路径

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f'正在使用 GPU: {torch.cuda.get_device_name(device)}')
    else:
        print('警告：未检测到GPU，正在使用CPU。')

    # 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_local_path,
        local_files_only=True,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载模型
    print(f"正在从本地路径加载基础模型: {model_local_path}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_local_path,
        num_labels=2,
        local_files_only=True,
        trust_remote_code=True,
        pad_token_id=tokenizer.pad_token_id
    )

    model.to(device)

    # --- 数据编码 ---
    def encode_texts(texts):
        return tokenizer.batch_encode_plus(
            texts,
            add_special_tokens=True,
            return_attention_mask=True,
            padding='max_length',
            truncation=True,
            max_length=256,
            return_tensors='pt'
        )

    print("正在对文本进行编码...")
    encoded_train = encode_texts(train_texts)
    encoded_test = encode_texts(test_texts)

    batch_size = 16  # 根据GPU显存调整
    train_dataset = TensorDataset(encoded_train['input_ids'], encoded_train['attention_mask'],
                                  torch.tensor(train_labels))
    train_dataloader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=batch_size)

    test_input_dataset = TensorDataset(encoded_test['input_ids'], encoded_test['attention_mask'])
    test_dataloader = DataLoader(test_input_dataset, sampler=SequentialSampler(test_input_dataset),
                                 batch_size=batch_size)

    # --- 微调前评估 ---
    if test_labels is not None:
        print("\n[Qwen] 微调前评估性能...")
        model.eval()
        pretrain_predictions = []
        for batch in tqdm(test_dataloader, desc="评估中(微调前)"):
            batch = tuple(t.to(device) for t in batch)
            b_input_ids, b_input_mask = batch
            with torch.no_grad():
                outputs = model(b_input_ids, attention_mask=b_input_mask)
            logits = outputs.logits.detach().cpu().numpy()
            pretrain_predictions.extend(np.argmax(logits, axis=1).flatten())
        evaluate_performance(pretrain_predictions, test_labels, model_name="Qwen (微调前)")

    # --- 模型微调 ---
    print("\n[Qwen] 开始在训练集上微调模型...")

    epochs = 1
    optimizer = AdamW(model.parameters(), lr=5e-6, eps=1e-8)
    total_steps = len(train_dataloader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    for epoch_i in range(epochs):
        print(f"\n--- Epoch {epoch_i + 1} / {epochs} ---")
        total_train_loss = 0
        model.train()

        progress_bar = tqdm(train_dataloader, desc=f"训练中 Epoch {epoch_i + 1}")

        for step, batch in enumerate(progress_bar):
            b_input_ids = batch[0].to(device)
            b_input_mask = batch[1].to(device)
            b_labels = batch[2].to(device)

            model.zero_grad()
            result = model(b_input_ids, attention_mask=b_input_mask, labels=b_labels)

            loss = result.loss
            total_train_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f"Epoch {epoch_i + 1} 平均训练损失: {avg_train_loss:.4f}")

    print("\n[Qwen] 微调完成！")

    # =============================================================
    # 新增内容：保存微调后的模型和分词器
    # =============================================================
    if not os.path.exists(save_model_path):
        os.makedirs(save_model_path)

    print(f"正在保存微调后的模型至: {save_model_path}")
    # 保存模型权重和配置文件
    model.save_pretrained(save_model_path)
    # 保存分词器配置，方便后续直接加载
    tokenizer.save_pretrained(save_model_path)
    print("模型及分词器已成功保存！")
    # =============================================================

    # --- 微调后预测 ---
    print("[Qwen] 正在对测试集进行预测...")
    model.eval()
    predictions = []
    for batch in tqdm(test_dataloader, desc="预测中(微调后)"):
        batch = tuple(t.to(device) for t in batch)
        b_input_ids, b_input_mask = batch
        with torch.no_grad():
            outputs = model(b_input_ids, attention_mask=b_input_mask)
        logits = outputs.logits.detach().cpu().numpy()
        predictions.extend(np.argmax(logits, axis=1).flatten())

    print(f"[Qwen] 预测出 {len(predictions)} 条结果。")
    return np.array(predictions)


# ===================================================================
#                       主程序执行部分
# ===================================================================
if __name__ == "__main__":

    train_csv_path = '训练集结果.csv'
    test_csv_path = '测试集结果.csv'

    data = load_and_prepare_data(train_csv_path, test_csv_path)

    if data[0] is not None:
        train_texts, train_labels, test_texts, test_labels = data

        # --- 使用 Qwen 模型进行训练并保存 ---
        qwen_predictions = train_and_predict_qwen(train_texts, train_labels, test_texts, test_labels)

        # 评估最终结果
        evaluate_performance(qwen_predictions, test_labels, model_name="Qwen (微调后)")