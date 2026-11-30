import numpy as np

def bigram_counts(words):
    # Your code here
    chars = set()
    for w in words:
        chars.update(w)
    
    # 2. 构建词汇表，'.' 排在最前面
    vocab = ['.'] + sorted(list(chars))
    V = len(vocab)
    
    # 3. 构建字符到索引的映射
    stoi = {ch: i for i, ch in enumerate(vocab)}
    
    # 4. 初始化 V x V 的零矩阵
    N = np.zeros((V, V), dtype=int)
    
    # 5. 遍历所有单词，统计相邻字符对
    for w in words:
        # 加边界符
        seq = ['.'] + list(w) + ['.']
        # 遍历相邻对
        for i in range(len(seq) - 1):
            a = seq[i]
            b = seq[i + 1]
            N[stoi[a], stoi[b]] += 1
            
    # 6. 返回嵌套列表格式
    return N.tolist()