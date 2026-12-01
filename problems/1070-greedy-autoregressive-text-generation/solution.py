import numpy as np

def generate_greedy(model, idx: list, max_new_tokens: int, context_size: int) -> list:
    # 遍历需要生成的新 token 数量
    for _ in range(max_new_tokens):
        # 1. 截取上下文：只保留当前序列的最后 context_size 个 token
        current_seq = idx[-context_size:]
        
        # 2. 转换为模型的输入格式：(1, T)
        input_array = np.array(current_seq).reshape(1, -1)
        
        # 3. 模型前向传播，获取 logits，形状为 (1, T, vocab_size)
        logits = model(input_array)
        
        # 4. 只取最后一个时间步的 logits（因为我们要预测下一个词）
        # logits[0, -1, :] 的形状为 (vocab_size,)
        last_logits = logits[0, -1, :]
        
        # 5. 贪婪策略：找出 logits 最大的 token 索引
        next_token = np.argmax(last_logits)
        
        # 6. 将新 token 拼接到序列末尾
        # 注意：np.argmax 返回的是 np.int64 类型，为了满足题目要求，转为 Python 的 int
        idx.append(int(next_token))
        
    return idx