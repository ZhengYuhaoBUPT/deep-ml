import numpy as np

def train_bigram_nn(xs, ys, vocab_size, lr=10.0, num_iters=100, alpha=0.0):
    """
    Train a one-layer neural-net bigram language model with full-batch gradient descent.

    Args:
        xs: list[int] of length N - input character indices in [0, vocab_size)
        ys: list[int] of length N - target next-character indices in [0, vocab_size)
        vocab_size: int V - number of distinct characters
        lr: float - learning rate
        num_iters: int - number of gradient descent steps
        alpha: float - L2 regularization strength on mean(W**2)

    Returns:
        list[list[float]] - trained weight matrix W of shape (V, V)
    """
    V = vocab_size
    N = len(xs)
    
    # 初始化权重 W 为全零矩阵
    W = np.zeros((V, V))
    
    # 如果数据为空或迭代次数为 0，直接返回
    if N == 0 or num_iters == 0:
        return W.tolist()

    # 预先生成 One-hot 编码矩阵（为了效率）
    X = np.eye(V)[xs]  # 形状 (N, V)
    Y = np.eye(V)[ys]  # 形状 (N, V)

    for _ in range(num_iters):
        # 1. 前向传播：Logits 和 Softmax
        Z = X @ W  # 形状 (N, V)
        
        # Softmax（减去最大值防止指数溢出，数值稳定）
        Z_stable = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z_stable)
        P = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)  # 形状 (N, V)
        
        # 2. 计算梯度
        # 数据梯度: 1/N * X^T (P - Y)
        dW_data = (X.T @ (P - Y)) / N
        
        # L2 正则化梯度: (2 * alpha / V^2) * W
        dW_l2 = (2 * alpha / (V ** 2)) * W
        
        dW = dW_data + dW_l2
        
        # 3. 梯度下降更新权重
        W -= lr * dW

    return W.tolist()