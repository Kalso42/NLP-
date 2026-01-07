import pandas as pd
import numpy as np
import torch
import os
from transformers import BertTokenizer, BertForMaskedLM
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import jieba
from tqdm import tqdm  # 导入进度条库


# ===================================================================
# 1. 加载靶子模型
# ===================================================================
def train_victim_svm(train_texts, train_labels):
    vectorizer = TfidfVectorizer(max_features=5000)
    train_vectors = vectorizer.fit_transform(train_texts)
    # 增加 probability=True 以支持 predict_proba
    model = SVC(kernel='linear', probability=True)
    model.fit(train_vectors, train_labels)
    return vectorizer, model


# ===================================================================
# 2. BERT-Attack 改写核心类
# ===================================================================
class BertAttackRewriter:
    def __init__(self, vectorizer, svm_model, bert_path):
        self.vectorizer = vectorizer
        self.svm_model = svm_model

        print(f"正在从本地加载 BERT 生成器: {bert_path}")
        self.tokenizer = BertTokenizer.from_pretrained(bert_path, local_files_only=True)
        self.bert_mlm = BertForMaskedLM.from_pretrained(bert_path, local_files_only=True).cuda()
        self.bert_mlm.eval()

    def get_importance_score(self, words, original_proba):
        scores = []
        # 限制计算重要性的词数，如果太长只计算前500个，防止性能过慢
        for i in range(min(len(words), 500)):
            temp_words = words[:i] + words[i + 1:]
            temp_text = "".join(temp_words)
            temp_vec = self.vectorizer.transform([temp_text])
            current_proba = self.svm_model.predict_proba(temp_vec)[0][1]
            scores.append(original_proba - current_proba)

        # 如果句子超过500词，后面补0
        if len(words) > 500:
            scores += [0] * (len(words) - 500)
        return scores

    def get_bert_substitutes(self, words, index, k=10):
        masked_words = words.copy()
        masked_words[index] = '[MASK]'
        masked_text = "".join(masked_words)

        # 核心修复点：添加 truncation=True 和 max_length=512 解决超出长度报错
        inputs = self.tokenizer(
            masked_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to("cuda")

        with torch.no_grad():
            outputs = self.bert_mlm(**inputs)

        # 找到 [MASK] 对应的位置
        mask_pos = (inputs.input_ids[0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        if len(mask_pos) == 0: return []

        logits = outputs.logits[0, mask_pos[0]]
        top_k_tokens = torch.topk(logits, k).indices.tolist()

        results = []
        for t in top_k_tokens:
            token = self.tokenizer.decode([t]).replace(" ", "")
            # 只保留长度一致的词，确保语义不偏离太远
            if len(token) == len(words[index]):
                results.append(token)
        return results

    def attack_sentence(self, text):
        original_vec = self.vectorizer.transform([text])
        original_proba = self.svm_model.predict_proba(original_vec)[0][1]

        if original_proba < 0.5:
            return text, False

        # 分词
        words = list(jieba.cut(text))

        # 计算每个词对识别结果的贡献
        importance_scores = self.get_importance_score(words, original_proba)
        top_indices = np.argsort(importance_scores)[::-1]

        current_words = words.copy()
        success = False

        # 对前 30 个最重要的词尝试改写（限制次数以提升速度）
        for idx in top_indices[:30]:
            if importance_scores[idx] <= 0: continue

            substitutes = self.get_bert_substitutes(current_words, idx)
            for sub in substitutes:
                if sub == current_words[idx]: continue

                temp_words = current_words.copy()
                temp_words[idx] = sub
                temp_text = "".join(temp_words)

                temp_vec = self.vectorizer.transform([temp_text])
                new_proba = self.svm_model.predict_proba(temp_vec)[0][1]

                # 如果概率降到 0.5 以下，说明攻击成功
                if new_proba < 0.5:
                    current_words = temp_words
                    success = True
                    break
            if success: break

        return "".join(current_words), success


# ===================================================================
# 3. 主程序
# ===================================================================
if __name__ == "__main__":
    bert_local_path = '/tmp/pycharm_project_455/bert_local'

    if not os.path.exists('./cache'):
        os.makedirs('./cache')

    print("正在加载数据并训练靶子模型...")
    train_df = pd.read_csv('训练集结果.csv').dropna(subset=['is_fraud'])
    test_df = pd.read_csv('测试集结果.csv').dropna(subset=['is_fraud'])

    train_texts = train_df['specific_dialogue_content'].tolist()
    train_labels = train_df['is_fraud'].astype(int).tolist()

    vec, model = train_victim_svm(train_texts, train_labels)

    attacker = BertAttackRewriter(vec, model, bert_local_path)

    # 提取所有诈骗样本进行攻击
    fraud_test = test_df[test_df['is_fraud'].astype(str).str.lower() == 'true'].copy()
    fraud_contents = fraud_test['specific_dialogue_content'].tolist()

    print(f"开始攻击 {len(fraud_contents)} 条诈骗对话...")
    rewritten_list = []
    success_count = 0

    # 使用 tqdm 包装循环，添加进度条
    pbar = tqdm(fraud_contents, desc="对抗攻击进度")
    for text in pbar:
        new_text, is_success = attacker.attack_sentence(text)
        rewritten_list.append(new_text)
        if is_success:
            success_count += 1

        # 在进度条右侧实时更新成功率
        pbar.set_postfix({"成功数": success_count, "成功率": f"{(success_count / len(rewritten_list)) * 100:.2f}%"})

    print(f"\n改写完成！最终成功翻转标签数量: {success_count}/{len(fraud_test)}")

    # 保存结果
    fraud_test['specific_dialogue_content'] = rewritten_list
    non_fraud_test = test_df[test_df['is_fraud'].astype(str).str.lower() == 'false']
    adversarial_df = pd.concat([fraud_test, non_fraud_test])

    output_file = '对抗测试集_BERT_Attack.csv'
    adversarial_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"对抗数据集已保存至：{output_file}")