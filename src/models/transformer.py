import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension to make it shape (1, max_len, d_model) for batch_first=True
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Arguments:
            x: Tensor, shape ``[batch_size, seq_len, embedding_dim]``
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class MusicTransformer(nn.Module):
    """
    Decoder-only Transformer for Music Generation.
    
    Vocabulary (size=92):
        0 = PAD
        1 = BOS
        2 = EOS
        3 = REST
        4-91 = Pitches
    """
    def __init__(self, 
                 vocab_size: int = 92, 
                 d_model: int = 256, 
                 nhead: int = 8, 
                 num_layers: int = 6, 
                 dim_feedforward: int = 1024, 
                 dropout: float = 0.1,
                 max_seq_len: int = 2048):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=max_seq_len)
        
        # Using TransformerEncoder as a decoder-only model by applying causal masking
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.linear = nn.Linear(d_model, vocab_size)
        
        self._init_weights()

    def _init_weights(self):
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.linear.bias.data.zero_()
        self.linear.weight.data.uniform_(-initrange, initrange)

    def generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Generates an upper-triangular matrix of -inf, with zeros on diag for causal masking."""
        mask = torch.triu(torch.ones(sz, sz, device=device) * float('-inf'), diagonal=1)
        return mask

    def forward(self, src: torch.Tensor, src_pad_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Arguments:
            src: Tensor, shape ``[batch_size, seq_len]`` comprising token IDs.
            src_pad_mask: Tensor, shape ``[batch_size, seq_len]``, where True means pad token.
            
        Returns:
            output: Tensor, shape ``[batch_size, seq_len, vocab_size]`` representing logits.
        """
        batch_size, seq_len = src.shape
        
        # Causal mask to prevent attending to future tokens
        causal_mask = self.generate_square_subsequent_mask(seq_len, src.device)
        
        # Optional: Auto-generate padding mask if not provided based on PAD token (idx 0)
        if src_pad_mask is None:
            src_pad_mask = (src == 0)
            
        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        
        # Transformer pass
        output = self.transformer_encoder(src, mask=causal_mask, src_key_padding_mask=src_pad_mask)
        
        # Project to vocabulary logits
        logits = self.linear(output)
        return logits
