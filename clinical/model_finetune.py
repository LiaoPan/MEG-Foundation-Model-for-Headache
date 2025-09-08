import numpy as np 
import math
import torch
import torch.nn as nn
from torch import Tensor
from einops import rearrange
from functools import partial
import os
import torch.nn.functional as F

import sys
sys.path.append('../')
import mae_utils as ut
from pretrain.models_mae import MAEmeg
from pretrain.mask_transformer import Mlp, MyMLP, Block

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


class Clinical_predict_meg(MAEmeg):
    def __init__(self, num_parcs=38, patch_size=200, embed_dim=512,
                 depth=10, num_heads=16, out_dim = 1,
                 mlp_ratio=4., norm_layer=nn.LayerNorm,
                 loss_fc = 'cross', drop= 0.0, attn_drop=0.0, drop_path=0.0, 
                 clinical_target = "sex", coord=None, load_decoder=0,
                 only_cls = 1, shuffle_time=0
                 ):
        super(Clinical_predict_meg, self).__init__()

        self.num_parcs = num_parcs
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.loss_fc = loss_fc
        self.class_n = out_dim
        self.drop = drop
        self.attn_drop = attn_drop
        self.drop_path = drop_path
        self.clinical_target = clinical_target
        self.coord = coord
        self.load_decoder = load_decoder
        self.only_cls = only_cls
        self.shuffle_time = shuffle_time

        # encoder
        self.patch_embed = nn.Conv1d(self.num_parcs, self.num_parcs*self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size, groups=self.num_parcs)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        if self.coord != None:
            self.parc_embed = ut.CoordEncoding(num_parcs = self.num_parcs, d_model=self.embed_dim, dropout = self.drop, coord = self.coord)
        else:
            self.parc_embed = ut.ParcEncoding(d_model=self.embed_dim, dropout = self.drop)
        self.pos_embed = ut.PositionalEncoding(d_model=self.embed_dim, dropout = self.drop)
        self.blocks = nn.ModuleList(
            Block(self.embed_dim,num_heads,mlp_ratio,qkv_bias=True,drop=self.drop, attn_drop=self.attn_drop,
                 drop_path=self.drop_path, norm_layer=norm_layer)
            for i in range(self.depth)
            ) # Block drop 0 by default
        self.norm = norm_layer(self.embed_dim)

        # decoder
        del self.mask_token
        del self.decoder_dim
        del self.de_parc_embed
        del self.de_pos_embed
        del self.de_blocks
        del self.de_norm
        del self.de_embed
        del self.decoder
        del self.de_num_heads
        del self.decoder_depth
        
        if self.load_decoder == 1:
            if self.coord != None:
                self.de_parc_embed = ut.CoordEncoding(num_parcs = self.num_parcs, d_model=self.embed_dim, dropout = self.drop, coord = self.coord)
            else:
                self.de_parc_embed = ut.ParcEncoding(d_model=self.embed_dim, dropout = self.drop)
            self.de_pos_embed = ut.PositionalEncoding(d_model=self.embed_dim, dropout = self.drop)
            self.de_blocks = nn.ModuleList([
                Block(self.embed_dim, self.num_heads, self.mlp_ratio, qkv_bias=True,drop=self.drop, attn_drop=self.attn_drop,
                    drop_path=self.drop_path, norm_layer=norm_layer)
                for i in range(self.depth)]
                )
        
            self.de_norm = norm_layer(self.embed_dim)
        
        if self.only_cls==0:
            self.de_attn_gate = AttentionGateForClassification(self.embed_dim)
        self.de_mlp = MyMLP(self.embed_dim, int(self.embed_dim//2), self.class_n)
        self.initialize_weights()
    
    def initialize_weights(self):
        # initialization
        torch.nn.init.normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def c_random_masking(self, x, pn, mask_ratio, future_mask, shuffle_time): # [bs, c*pn, ps]
        N, L, D = x.shape
        C = L/pn
        assert C%3 == 0, "channels should be devided by 3."
        len_keep = int(L * (1 - mask_ratio)) # lenght of sequence unmasked

        # # random ids
        noise = torch.rand(N, int(C//3), pn, device=x.device) 
        if future_mask == 1:
            noise[:, :, -int(pn*mask_ratio):] = 1.01
        noise = noise.unsqueeze(2).repeat(1, 1, 3, 1)
        noise = rearrange(noise, 'B C CC P -> B (C CC P)')
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # # mask x
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # # Corresponding mask: [N, L], 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        if mask_ratio>0:
            return x_masked, mask, ids_restore
        else:
            if shuffle_time==1:
                time_noise = torch.rand(N, int(C//3), pn, device=x.device) 
                time_noise = time_noise.unsqueeze(2).repeat(1, 1, 3, 1)
                time_noise = rearrange(time_noise, 'B C CC P -> B (C CC) P')
                time_ids_shuffle = torch.argsort(time_noise, dim=2)
                x = rearrange(x, 'N (C P) D -> N C P D', C=L//pn)
                x = torch.gather(x, dim=2, index=time_ids_shuffle.unsqueeze(-1).repeat(1, 1, 1, D))
                x = rearrange(x, 'N C P D -> N (C P) D')
            return x, mask, ids_restore

    def forward_encoder(self, signal, mask_ratio):

        # assert S%self.patch_size == 0, 'patch_size should be divisible by seq_len'

        # add parc and pos
        B, C, S = signal.shape
        # embed patches  [bs, parc, seq]→[bs, parc*tokens, d_model]
        x_proj = rearrange(self.patch_embed(signal), 'B (C D) P -> B (C P) D', C=self.num_parcs)
        x = rearrange(x_proj, 'B (C P) D -> B C P D', C=self.num_parcs)
        x = self.parc_embed(x)
        x = self.pos_embed(x)
        x = rearrange(x, 'B C P D -> B (C P) D', C=self.num_parcs)

        # mask (no mask token)
        if self.num_parcs in [75, 153, 306]:
            x, mask, ids_restore = self.c_random_masking(x, int(S//self.patch_size), mask_ratio, self.future_mask, self.shuffle_time)
        else:
            x, mask, ids_restore = self.random_masking(x, int(S//self.patch_size), self.num_parcs, mask_ratio, self.future_mask) # return: x:[bs, keep_len, dim]

        # append cls token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x_ = torch.cat((cls_tokens, x), dim=1)  # CLS token idx 0

        # apply Transformer blocks
        # laycls = []
        # attn_maps = []
        for i, blk in enumerate(self.blocks):
            x_ = blk(x_)
            # x_, attn_map = blk(x_)
            # attn_maps.append(attn_map.detach().cpu().numpy())
            # laycls.append(x_[:, 0].detach().cpu().numpy())
        x_ = self.norm(x_)

        # return x_proj, x_, mask, ids_restore, attn_maps, laycls
        return x_proj, x_, mask, ids_restore

    def forward_decoder(self, x):
        if self.load_decoder == 1:
            latent = x[:, 1:]
            x_embed = rearrange(latent, 'B (C P) D -> B C P D', C=self.num_parcs)
            x_embed = self.de_parc_embed(x_embed)
            x_embed = self.de_pos_embed(x_embed)
            x_embed = rearrange(x_embed, 'B C P D -> B (C P) D', C=self.num_parcs)
            x_ = torch.cat([x[:, :1, :], x_embed], dim=1)
            for i, blk in enumerate(self.de_blocks):
                x_ = blk(x_)
            x = self.de_norm(x_)
        if self.only_cls == 1:
            x = x[:, 0]
            last_latent, logits = self.de_mlp(x) # [bs, out_dim]
            return last_latent, logits
        else:
            cls_latent, x = x[:, 0], x[:, 1:]
            b, c, d = x.shape 
            x = x.reshape(b, c//10, 10, d).mean(dim=2) # (b, 306, d)
            attention_weights, x = self.de_attn_gate(x, cls_latent)
            last_latent, logits = self.de_mlp(x)
            return attention_weights, logits
        

    def forward_loss(self, logits, target, pos_weight):
        if self.clinical_target in ["subj_type", "datatype"]:
            criterion = nn.CrossEntropyLoss()
            loss = criterion(logits, target.long())
        elif self.clinical_target in ["sex", "Nausea", "Vomit", "Photophobia", "Phonophobia"]:
            criterion = nn.BCEWithLogitsLoss(pos_weight)
            logits = logits.squeeze(-1)
            loss = criterion(logits, target) 
        else:
            logits = logits.squeeze(-1)
            loss = ((logits - target) ** 2).sum()/logits.shape[0]
        return loss

    def forward(self, signal, target, pos_weight):

        x_proj, latent, mask, ids_restore = self.forward_encoder(signal, mask_ratio=0)
        # x_proj, latent, mask, ids_restore, attn_maps, laycls = self.forward_encoder(signal, mask_ratio=0)
        last_latent, logits = self.forward_decoder(latent)
        loss = self.forward_loss(logits, target, pos_weight)

        return loss, logits, latent[:, 0, :], last_latent
        # return loss, logits, latent[:, 0, :], last_latent, np.array(attn_maps), np.array(laycls)