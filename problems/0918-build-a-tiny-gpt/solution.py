import torch
import torch.nn as nn

class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, num_layers: int, max_seq_len: int):
        super().__init__()
        
        # 1. 词嵌入与位置嵌入
        self.pos_emb = nn.Embedding(max_seq_len,d_model)
        self.token_emb = nn.Embedding(vocab_size,d_model)
        
        # 2. Transformer 模块堆叠
        # 题目要求使用 nn.TransformerEncoderLayer 并配置为 Pre-LN (norm_first=True)
        # 虽然叫 EncoderLayer，但在加上因果掩码后，它完全等价于 Decoder 的模块
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                d_model = d_model,
                nhead=num_heads,
                dim_feedforward=4 * d_model,
                activation='gelu',
                batch_first=True,
                norm_first=True,
                dropout=0.0
                ) for _ in range(num_layers)
            ]
        )
        
        # 3. 最后的 LayerNorm 和输出头
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        
        # 1. 生成 Token 嵌入和 Position 嵌入
        # 位置索引 0 到 T-1
        positions = torch.arange(T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)
        
        # 2. 生成因果掩码 (Causal Mask)
        # 生成一个上三角矩阵（对角线以上为 -inf），保证位置 t 只能看到 t 及以前的内容
        mask = nn.Transformer.generate_square_subsequent_mask(T).to(idx.device)
        
        # 3. 依次通过所有的 Transformer Block
        for block in self.blocks:
            x = block(x, src_mask=mask)
            
        # 4. 最后的 LayerNorm
        x = self.ln_f(x)
        
        # 5. 映射回词表大小
        logits = self.head(x)
        
        return logits