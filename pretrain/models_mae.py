import math
import torch
import torch.nn as nn
from torch import Tensor
import timm.optim.optim_factory as optim_factory
from einops import rearrange
from torch.utils.data import DataLoader
import sys
sys.path.append('../')
import mae_utils as ut
try:
    from mask_transformer import Mlp, Block
except:
    from .mask_transformer import Mlp, Block
# from timm.models.vision_transformer import Block
from dataset.meg_dataset import MEGDataset

class MAEmeg(nn.Module):
    def __init__(self, num_parcs=38, patch_size=200, embed_dim=512,
                 depth=10, num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm,
                 loss_fc = 'l1', drop= 0.0, attn_drop=0.0, drop_path=0.0,
                 coord=None, de_embed_option=0, future_mask = 0, meg_recon=0):
        super(MAEmeg, self).__init__()

        self.num_parcs = num_parcs
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.loss_fc = loss_fc
        self.drop = drop
        self.attn_drop = attn_drop
        self.drop_path = drop_path
        self.coord = coord
        self.de_embed_option = de_embed_option
        self.future_mask = future_mask
        self.meg_recon = meg_recon

        # encoder
        self.patch_embed = nn.Conv1d(self.num_parcs, self.num_parcs*self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size, groups=self.num_parcs)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        if self.coord != None:
            self.parc_embed = ut.CoordEncoding(num_parcs = self.num_parcs, d_model=self.embed_dim, dropout = self.drop, coord = self.coord)
        else:
            self.parc_embed = ut.ParcEncoding(d_model=self.embed_dim, dropout = self.drop)
        self.pos_embed = ut.PositionalEncoding(d_model=self.embed_dim, dropout = self.drop)
        self.blocks = nn.ModuleList(
            Block(self.embed_dim,self.num_heads,self.mlp_ratio,qkv_bias=True,drop=self.drop, attn_drop=self.attn_drop,
                 drop_path=self.drop_path, norm_layer=norm_layer)
            for i in range(self.depth)
            ) # Block drop 0 by default
        self.norm = norm_layer(self.embed_dim)

        # decoder
        if self.de_embed_option == 1:
            if self.embed_dim==1024:
                self.decoder_dim = self.embed_dim//2
            elif self.embed_dim==3072:
                self.decoder_dim = 256
            elif self.embed_dim==768:
                self.decoder_dim = 256
            else:
                self.decoder_dim = 256
            if self.depth==12:
                self.decoder_depth = 8
            elif self.depth==8:
                self.decoder_depth = 2
            elif self.depth==4:
                self.decoder_depth = 2
            else:
                self.decoder_depth = 2
            if self.num_heads==16:
                self.de_num_heads=16
            elif self.num_heads==48:
                self.de_num_heads=8
            elif self.num_heads==4:
                self.de_num_heads=2
            else:
                self.de_num_heads=8
        else:
            self.decoder_dim = self.embed_dim
            self.decoder_depth = self.depth
            self.de_num_heads = self.num_heads
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        self.de_embed = nn.Linear(self.embed_dim, self.decoder_dim)
        if self.coord != None:
            self.de_parc_embed = ut.CoordEncoding(num_parcs = self.num_parcs, d_model=self.decoder_dim, dropout = self.drop, coord = self.coord)
        else:
            self.de_parc_embed = ut.ParcEncoding(d_model=self.decoder_dim, dropout = self.drop)
        self.de_pos_embed = ut.PositionalEncoding(d_model=self.decoder_dim, dropout = self.drop)
        self.de_blocks = nn.ModuleList([
            Block(self.decoder_dim, self.de_num_heads, self.mlp_ratio, qkv_bias=True,drop=self.drop, attn_drop=self.attn_drop,
                 drop_path=self.drop_path, norm_layer=norm_layer)
            for i in range(self.decoder_depth)]
            )
        
        self.de_norm = norm_layer(self.decoder_dim)
        self.decoder = nn.Conv1d(self.num_parcs*self.decoder_dim, self.num_parcs*self.patch_size, kernel_size=1, stride=1, groups=self.num_parcs)
        self.initialize_weights()

    def initialize_weights(self):
        # initialization
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)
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

    def random_masking(self, x, pn, c, mask_ratio, future_mask): 
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio)) # lenght of sequence unmasked

        # # random ids
        noise = torch.rand(N, L, device=x.device)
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
            return x, mask, ids_restore
        
    def random_masking_seg_and_ch(self, x, pn, c, mask_ratio, future_mask):
        """
        Randomly mask tokens in input `x` with two strategies:
        1. Token-level masking (default).
        2. Channel-level masking (if `channel_masking=True`).
        With 50% probability, one of the strategies is randomly chosen if `channel_masking=None`.

        Args:
            x (torch.Tensor): Input tensor of shape [N, L, D].
            pn, c: Unused variables, included to match existing interface.
            mask_ratio (float): Proportion of tokens/channels to mask.
            future_mask (bool): Unused, included to match existing interface.
            channel_masking (bool or None): 
                - If True, perform channel-based masking.
                - If False, perform token-based masking.
                - If None, randomly choose one strategy with 50% probability.

        Returns:
            x_masked (torch.Tensor): Masked input tensor.
            mask (torch.Tensor): Mask indicating which tokens/channels were masked.
            ids_restore (torch.Tensor): Indices to restore the original order.
        """
        N, L, D = x.shape
        
        channel_masking = torch.rand(1).item() < 0.5  # 50% probability for each strategy

        if channel_masking:
            # 第二种策略：基于通道掩码
            num_channels = L // 10  # 每个通道含有 10 个 token
            len_keep = int(num_channels * (1 - mask_ratio)) * 10
            # Generate random token indices
            noise = torch.rand(N, num_channels, device=x.device)
            noise = noise.unsqueeze(-1).repeat(1, 1, 10).view(N, -1)  # 扩展维度并重复 10 次，形状 [N, num_channels, 10]
            ids_shuffle = torch.argsort(noise, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)

            # Mask tokens
            ids_keep = ids_shuffle[:, :len_keep]
            x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

            # Create token-level mask
            mask = torch.ones([N, L], device=x.device)
            mask[:, :len_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)

        else:
            # Token-based masking
            len_keep = int(L * (1 - mask_ratio))
            # Generate random token indices
            noise = torch.rand(N, L, device=x.device)
            ids_shuffle = torch.argsort(noise, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)

            # Mask tokens
            ids_keep = ids_shuffle[:, :len_keep]
            x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

            # Create token-level mask
            mask = torch.ones([N, L], device=x.device)
            mask[:, :len_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)

        if mask_ratio > 0:
            return x_masked, mask, ids_restore
        else:
            return x, mask, ids_restore
    
    def c_random_masking(self, x, pn, mask_ratio, future_mask): # [bs, c*pn, ps]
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
            # print("remain token oder.")
            return x, mask, ids_restore
    
    def forward_encoder(self, signal, mask_ratio):

        B, C, S = signal.shape
        assert S%self.patch_size == 0, 'patch_size should be divisible by seq_len'

        # embed patches  [bs, parc, seq]→[bs, parc*tokens, d_model]
        x_proj = rearrange(self.patch_embed(signal), 'B (C D) P -> B (C P) D', C=self.num_parcs)

        # add parc and pos
        x = rearrange(x_proj, 'B (C P) D -> B C P D', C=self.num_parcs)
        if self.coord != None:
            x = self.parc_embed(x)
        x = self.pos_embed(x)
        x = rearrange(x, 'B C P D -> B (C P) D', C=self.num_parcs)

        # mask (no mask token)
        if self.num_parcs in [75, 153, 306]:
            x, mask, ids_restore = self.c_random_masking(x, int(S//self.patch_size), mask_ratio, self.future_mask)
        else:
            if self.meg_recon==1:
                x, mask, ids_restore = self.random_masking_seg_and_ch(x, int(S//self.patch_size), self.num_parcs, mask_ratio, self.future_mask)
            else:
                x, mask, ids_restore = self.random_masking(x, int(S//self.patch_size), self.num_parcs, mask_ratio, self.future_mask) # return: x:[bs, keep_len, dim]

        # append cls token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x_ = torch.cat((cls_tokens, x), dim=1)  # CLS token idx 0

        # apply Transformer blocks
        # attn_maps = []
        # x_embeddings = []
        for i, blk in enumerate(self.blocks):
            x_ = blk(x_)
            # x_, attn_map = blk(x_)
            # attn_maps.append(attn_map.detach().cpu().numpy())
            # x_embeddings.append(x_.detach().cpu().numpy())
        x_ = self.norm(x_)

        return x_proj, x_, mask, ids_restore
        # return x_proj, x_, mask, ids_restore, attn_maps, x_embeddings
    
    def forward_decoder(self, latent, ids_restore, mask_ratio):
        # # decoder embedding
        if self.de_embed_option == 1:
            latent = self.de_embed(latent)

        # add mask token
        if mask_ratio>0:
            mask_token = self.mask_token.expand(latent.shape[0], ids_restore.shape[1] + 1 - latent.shape[1], -1)
            x =  torch.cat([latent[:, 1:, :], mask_token], dim=1)
            x = torch.gather(x, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        else:
            x = latent[:, 1:, :]
        
        # add parc and pos
        x = rearrange(x, 'B (C P) D -> B C P D', C=self.num_parcs)
        if self.coord != None:
            x = self.de_parc_embed(x)
        x = self.de_pos_embed(x)
        x = rearrange(x, 'B C P D -> B (C P) D', C=self.num_parcs)

        # add cls token
        x_ = torch.cat([latent[:, :1, :], x], dim=1)

        # apply Transformer blocks
        for i, blk in enumerate(self.de_blocks):
            x_ = blk(x_)
            # x_, attn_map = blk(x_)
        x_ = self.de_norm(x_)

        # decoder
        x = x_[:, 1:, :]
        x = rearrange(x, 'B (C P) D -> B (C D) P', C=self.num_parcs)
        logits = self.decoder(x) # [bs, parc*patch_size, n_tokens]
        logits = rearrange(logits, 'B (C D) P -> B (C P) D', C=self.num_parcs)

        return logits, x_[:, 0]

    def forward_loss(self, signal, logits, mask):
        """
        signal: [bs, n_parcs, patch_size*num_patch_tokens]
        logits: [bs, len, patch_size]
        mask: [bs, len], 0 is keep, 1 is mask,
        """
        B, L, D = logits.shape
        logits = rearrange(logits, 'B (C P) D -> B C P D', C=self.num_parcs)
        signal = rearrange(signal, 'B C (P D) -> B C P D', C=self.num_parcs, D=self.patch_size)
        mask = rearrange(mask, 'B (C P) -> B C P', C=self.num_parcs)
        mask = mask.unsqueeze(-1).repeat(1, 1, 1, D) 
        if self.loss_fc == 'l1':
            loss = (torch.abs(logits - signal) * mask).sum() / mask.sum()
        elif self.loss_fc == 'l2':
            loss = (((logits - signal) ** 2) * mask).sum() / mask.sum()
        else:
            loss = (((logits - signal) ** 2) * mask).sum() / mask.sum()
        return loss

    def forward(self, signal, mask_ratio):

        x_proj, latent, mask, ids_restore = self.forward_encoder(signal, mask_ratio)
        # x_proj, latent, mask, ids_restore, attn_maps, x_embeddings = self.forward_encoder(signal, mask_ratio)
        logits, de_token = self.forward_decoder(latent, ids_restore, mask_ratio)
        loss = self.forward_loss(signal, logits, mask)
        return x_proj, loss, logits, mask, latent[:, 0], latent[:, 1:], de_token
        # return x_proj, loss, logits, mask, latent[:, 0], latent[:, 1:], de_token, attn_maps, x_embeddings