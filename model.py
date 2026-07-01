import torch
import torch.nn as nn

class InputEmbedding(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x) * (self.d_model ** 0.5)
    
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.dropout = nn.Dropout(torch.dropout)

    pe = torch.zeros(max_len, d_model) # matrix of shape (max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # vector of shape (max_len, 1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))

    pe [:, 0::2] = torch.sin(position * div_term) # apply sin to even indices in the array
    pe[:, 1::2] = torch.cos(position * div_term) # apply cos

    pe = pe.unsqueeze(0) # (1, max_len, d_model)
    self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :].requires_grad_(False) # add positional encoding to input embeddings
        return self.dropout(x)
    
class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, d_ff) # W1 AND B1
        self.linear2 = nn.Linear(d_ff, d_model) # W2 AND B2 

    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h : int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model must be divisible by num_heads"
        
        self.d_k = d_model // h
        self.dropout = nn.Dropout(dropout)
        self.q_linear = nn.Linear(d_model, d_model) #wq
        self.k_linear = nn.Linear(d_model, d_model) #wk
        self.v_linear = nn.Linear(d_model, d_model) #wv
        self.out_linear = nn.Linear(d_model, d_model) #wo

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.dropout):
        d_k = query.size(-1)
        attention_scores = (query @ key.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim=-1)
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        
        return (attention_scores @ value, attention_scores)

    def forward(self, q, k, v, mask):
        query = self.q_linear(q)
        key = self.k_linear(k)
        value = self.v_linear(v)
        
        query = query.view(query.size(0), -1, self.h, self.d_k).transpose(1, 2)
        key = key.view(key.size(0), -1, self.h, self.d_k).transpose(1, 2)
        value = value.view(value.size(0), -1, self.h, self.d_k).transpose(1, 2) 

        x, attention_scores = self.attention(query, key, value, mask, self.dropout)
        x= x.transpose(1, 2).contiguous().view(x.size(0), -1, self.h * self.d_k) 

        return self.out_linear(x)
    
class ResidualConnection(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = LayerNorm()

    def forward(self, x, sublayer):
        return self.layer_norm(x + self.dropout(sublayer(x)))
    
    