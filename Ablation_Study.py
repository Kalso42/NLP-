import pandas as pd
import numpy as np
import torch
import os
import jieba
import random
from transformers import BertTokenizer, BertForMaskedLM, AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from tqdm import tqdm

# ===================================================================
# 1. 环境与路径配置 (请确保路径正确)
# ===================================================================
BERT_LOCAL_PATH = '/tmp/pycharm_project_455/bert_local'
QWEN_FINETUNED_PATH = './qwen_fraud_finetuned'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===================================================================
# 2. 被攻击模型包装器 (Victim Models)
# ===================================================================
class VictimModels:
    def __init__(self, train_texts, train_labels):
        # 训练 SVM
        self.vectorizer = TfidfVectorizer(max_features=5000)
        train_vectors = self.vectorizer.fit_transform(train_texts)
        self.svm = SVC(kernel='linear', probability=True)
        self.svm.fit(train_vectors, train_labels)
        
        # 加载微调后的 Qwen (如果路径不存在则跳过 Qwen 测试)
        if os.path.exists(QWEN_FINETUNED_PATH):
            self.qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_FINETUNED_PATH)
            self.qwen_model = AutoModelForSequenceClassification.from_pretrained(QWEN_FINETUNED_PATH).to(DEVICE)
            self.qwen_model.eval()
            self.has_qwen = True
        else:
            print("警告: 未找到微调后的Qwen模型，实验将仅针对SVM进行。")
            self.has_qwen = False

    def predict_svm(self, text):
        vec = self.vectorizer.transform([text])
        return self.svm.predict_proba(vec)[0][1]

    def predict_qwen(self, text):
        inputs = self.qwen_tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
        with torch.no_grad():
            outputs = self.qwen_model(**inputs)
        return torch.softmax(outputs.logits, dim=-1)[0][1].item()

# ===================================================================
# 3. 对抗改写核心类 (支持三种消融模式)
# ===================================================================
class AblationAttacker:
    def __init__(self, victim, bert_path):
        self.victim = victim
        self.tokenizer = BertTokenizer.from_pretrained(bert_path)
        self.bert_mlm = BertForMaskedLM.from_pretrained(bert_path).to(DEVICE).eval()

    def get_importance_scores(self, words, original_proba):
        scores = []
        for i in range(min(len(words), 100)): # 性能考量，长句子只看前100词
            temp_text = "".join(words[:i] + words[i+1:])
            current_proba = self.victim.predict_svm(temp_text)
            scores.append(original_proba - current_proba)
        return scores

    def attack(self, text, mode="bert_attack"):
        original_proba = self.victim.predict_svm(text)
        if original_proba < 0.5: return text, False
        
        words = list(jieba.cut(text))
        
        # --- 模式选择 ---
        if mode == "random":
            # 模式 1: 随机选 15% 的位置进行替换
            target_indices = random.sample(range(len(words)), int(len(words)*0.15))
        else:
            # 模式 2 & 3: 计算重要度
            scores = self.get_importance_scores(words, original_proba)
            target_indices = np.argsort(scores)[::-1][:15] # 选前 15 个最重要的

        current_words = words.copy()
        success = False

        for idx in target_indices:
            if mode == "bert_attack":
                # 模式 3: BERT MLM 预测 (完整方法)
                substitutes = self._get_bert_substitutes(current_words, idx)
            else:
                # 模式 1 & 2: 静态替换 (随便换一个词或占位符)
                substitutes = ["某物", "操作", "核对"] 

            for sub in substitutes:
                temp_words = current_words.copy()
                temp_words[idx] = sub
                temp_text = "".join(temp_words)
                
                if self.victim.predict_svm(temp_text) < 0.5:
                    current_words = temp_words
                    success = True
                    break
            if success: break
            
        return "".join(current_words), success

    def _get_bert_substitutes(self, words, index):
        masked_words = words.copy()
        masked_words[index] = '[MASK]'
        inputs = self.tokenizer("".join(masked_words), return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            outputs = self.bert_mlm(**inputs)
        mask_pos = (inputs.input_ids[0] == self.tokenizer.mask_token_id).nonzero()
        if len(mask_pos) == 0: return []
        logits = outputs.logits[0, mask_pos[0]]
        top_k = torch.topk(logits, 5).indices.tolist()
        return [self.tokenizer.decode([t]).replace(" ", "") for t in top_k if len(self.tokenizer.decode([t]).replace(" ", "")) == len(words[index])]

# ===================================================================
# 4. 实验运行主函数
# ===================================================================
def main():
    print("加载数据与训练 Victim 模型...")
    train_df = pd.read_csv('训练集结果.csv').dropna(subset=['is_fraud'])
    test_df = pd.read_csv('测试集结果.csv').dropna(subset=['is_fraud'])
    
    victim = VictimModels(
        train_df['specific_dialogue_content'].tolist(),
        train_df['is_fraud'].astype(int).tolist()
    )
    
    attacker = AblationAttacker(victim, BERT_LOCAL_PATH)
    fraud_test = test_df[test_df['is_fraud'].astype(str).str.lower() == 'true'].sample(n=200, random_state=42) # 抽样200条以节省时间

    results = []
    for mode in ["random", "static", "bert_attack"]:
        print(f"\n开始消融实验模式: {mode}")
        success_count = 0
        for text in tqdm(fraud_test['specific_dialogue_content']):
            _, is_success = attacker.attack(text, mode=mode)
            if is_success: success_count += 1
        
        fraud_acc = (len(fraud_test) - success_count) / len(fraud_test)
        results.append({"Mode": mode, "Fraud_Accuracy": fraud_acc})

    print("\n" + "="*30 + " 消融实验最终数据 " + "="*30)
    print(pd.DataFrame(results))

if __name__ == "__main__":
    main()