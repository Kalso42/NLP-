import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler

# ===================================================================
#                       数据加载与准备部分
# ===================================================================
def load_and_prepare_data(train_filepath, test_filepath):
    """
    加载、清洗并准备训练集和测试集数据。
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
        df.dropna(subset=['is_fraud'], inplace=True)
        df['is_fraud'] = df['is_fraud'].astype(int)
        texts = df['specific_dialogue_content'].tolist()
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

# ===================================================================
#                       模型训练与预测部分 (BERT版本)
# ===================================================================
def train_and_predict_bert(train_texts, train_labels, test_texts, test_labels=None):
    """
    使用BERT模型进行训练(微调)和预测，并在微调前进行评估。
    """
    model_name = 'bert-base-chinese'
    mirror_url = 'https://hf-mirror.com'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f'正在使用 GPU: {torch.cuda.get_device_name(0)}')
    else:
        print('警告：未检测到GPU，正在使用CPU。训练过程会非常慢。')

    tokenizer = BertTokenizer.from_pretrained(model_name, cache_dir='./cache', mirror=mirror_url)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2, cache_dir='./cache', mirror=mirror_url)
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

    encoded_train = encode_texts(train_texts)
    encoded_test = encode_texts(test_texts)

    batch_size = 64
    train_dataset = TensorDataset(encoded_train['input_ids'], encoded_train['attention_mask'],
                                  torch.tensor(train_labels))
    train_dataloader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=batch_size)

    test_dataset = TensorDataset(encoded_test['input_ids'], encoded_test['attention_mask'])
    test_dataloader = DataLoader(test_dataset, sampler=SequentialSampler(test_dataset), batch_size=batch_size)

    # --- 微调前评估 ---
    if test_labels is not None:
        print("\n[BERT] 微调前评估性能...")
        model.eval()
        pretrain_predictions = []
        for batch in test_dataloader:
            batch = tuple(t.to(device) for t in batch)
            b_input_ids, b_input_mask = batch
            with torch.no_grad():
                outputs = model(b_input_ids, token_type_ids=None, attention_mask=b_input_mask)
            logits = outputs.logits.detach().cpu().numpy()
            pretrain_predictions.extend(np.argmax(logits, axis=1).flatten())
        evaluate_performance(pretrain_predictions, test_labels, model_name="BERT (微调前)")

    # --- 模型微调 ---
    print("\n[BERT] 开始在训练集上微调模型...")
    epochs = 3
    optimizer = AdamW(model.parameters(), lr=2e-5, eps=1e-8)
    total_steps = len(train_dataloader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    for epoch_i in range(epochs):
        print(f'\n======== Epoch {epoch_i + 1} / {epochs} ========')
        total_train_loss = 0
        model.train()
        for step, batch in enumerate(train_dataloader):
            if step % 50 == 0 and step != 0:
                print(f'  Batch {step} of {len(train_dataloader)}.')

            b_input_ids = batch[0].to(device)
            b_input_mask = batch[1].to(device)
            b_labels = batch[2].to(device)

            model.zero_grad()
            result = model(b_input_ids, token_type_ids=None, attention_mask=b_input_mask, labels=b_labels)
            loss = result.loss
            total_train_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f"平均训练损失: {avg_train_loss:.2f}")

    print("\n[BERT] 微调完成！")

    # --- 微调后预测 ---
    print("[BERT] 正在对测试集进行预测...")
    model.eval()
    predictions = []
    for batch in test_dataloader:
        batch = tuple(t.to(device) for t in batch)
        b_input_ids, b_input_mask = batch
        with torch.no_grad():
            outputs = model(b_input_ids, token_type_ids=None, attention_mask=b_input_mask)
        logits = outputs.logits.detach().cpu().numpy()
        predictions.extend(np.argmax(logits, axis=1).flatten())

    print(f"[BERT] 预测出 {len(predictions)} 条结果。")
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

        # --- 使用 BERT 模型 ---
        bert_predictions = train_and_predict_bert(train_texts, train_labels, test_texts, test_labels)
        evaluate_performance(bert_predictions, test_labels, model_name="BERT (微调后)")
