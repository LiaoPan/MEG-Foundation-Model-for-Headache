import torch.nn as nn
import torch

class AttentionGateForClassification(nn.Module):
    def __init__(self, token_dim):
        super(AttentionGateForClassification, self).__init__()
        self.token_transform = nn.Linear(token_dim, token_dim)
        self.guide_transform = nn.Linear(token_dim, token_dim)
        self.attention_weight = nn.Linear(token_dim, 1)
        
    def forward(self, tokens, guide_vector):
        """
        :param tokens: shape = (batch_size, num_tokens, token_dim)
        :param guide_vector: shape = (batch_size, token_dim)
        :return: aggregated token, shape = (batch_size, token_dim)
        """
        transformed_tokens = self.token_transform(tokens)  # shape = (batch_size, num_tokens, token_dim)
        transformed_guide = self.guide_transform(guide_vector).unsqueeze(1)  # shape = (batch_size, 1, token_dim)
        
        combined_features = torch.relu(transformed_tokens + transformed_guide)  # shape = (batch_size, num_tokens, token_dim)
        
        attention_scores = self.attention_weight(combined_features)  # shape = (batch_size, num_tokens, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)  # shape = (batch_size, num_tokens, 1)
        
        aggregated_token = (tokens * attention_weights).sum(dim=1)  # shape = (batch_size, token_dim)
        
        return attention_weights, aggregated_token

class MLP_512(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()

        self.lin1 = nn.Linear(input_size, hidden_size)
        self.act1 = nn.ReLU()
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.act2 = nn.ReLU()
        self.lin3 = nn.Linear(hidden_size, output_size)
        self.apply(self._init_weights)

    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            torch.nn.init.normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        b, c, l = x.shape
        x = x.reshape(b, -1)
        x = self.lin1(x)
        x = self.act1(x)
        x = self.lin2(x)
        x = self.act2(x)
        logits = self.lin3(x)
        return logits
    
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (bs, c, t)
        b, c, t = x.shape 
        x = torch.mean(x.reshape(b, c, 10, t//10), dim=2)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        last_time_step_out = lstm_out[:, -1, :]
        out = self.fc(last_time_step_out)
        return out

class GRU_Model(nn.Module):
    def __init__(self, input_size, hidden_size, output_size=1, num_layers=1):
        super(GRU_Model, self).__init__()
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, x):
        gru_out, h_n = self.gru(x)
        out = self.fc(gru_out[:, -1, :])
        return out

    
class VisionTransformer(nn.Module):
    def __init__(self, in_chan=306, patch_size=100, num_classes=2, embed_dim=768, num_heads=4, num_layers=8, dropout=0):
        super(VisionTransformer, self).__init__()
        
        self.patch_embed = nn.Linear(patch_size, embed_dim)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=2048, dropout=dropout),
            num_layers=num_layers
        )
        self.attn_gate = AttentionGateForClassification(embed_dim)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x): # (bs, c, t)
        b, c, t = x.shape
        x = torch.mean(x.reshape(b, c, 10, t//10), dim=2)
        x = self.patch_embed(x)
        x = self.encoder(x)
        attention_weights, x = self.attn_gate(x, torch.ones(b, x.shape[-1]).to(x.device))
        x = self.fc(x)
        return x

