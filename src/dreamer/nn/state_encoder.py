import torch
import torch.nn as nn

from src.dreamer.nn.blocks import PreNormTransformerBlock


class StateEncoder(nn.Module):
    def __init__(self,
                 image_size,            # int or tuple (H, W)
                 input_channels: int,
                 latent_dim: int,
                 encoder_params: dict = None):
        super().__init__()
        params = encoder_params or {}
        self.depth = params.get("depth", 4)
        self.heads = params.get("heads", 8)
        self.mlp_dim = params.get("mlp_dim", 512)
        self.emb_dim = params.get("transformer_dim", 64)
        self.dropout = params.get("dropout", 0.2)
        self.emb_dropout = params.get("emb_dropout", 0.2)
        self.scaled_pos = params.get("scaled_position_embeddings", False)
        self.vocab_size = params.get("colors_vocab_size", 11)
        # The five per-grid statistics (height, width, number of colours, most and least common colour) as prefix
        # tokens. They cannot be recomputed differentiably from a predicted grid (docs/PLAN.md, E14), so new runs
        # set this to false; the forward arguments are then accepted and ignored.
        self.use_grid_statistics = params.get("use_grid_statistics", True)
        self.padding_value = -1

        # determine max rows/cols
        if isinstance(image_size, int):
            H = W = image_size
        else:
            H, W = image_size
        self.max_rows = H
        self.max_cols = W

        # color embedding (shift x by +1 so -1→0 is padding_idx)
        self.color_embed = nn.Embedding(self.vocab_size, self.emb_dim, padding_idx=0)

        # positional embeddings
        if self.scaled_pos:
            self.pos_row_embed = nn.Parameter(torch.randn(self.emb_dim))
            self.pos_col_embed = nn.Parameter(torch.randn(self.emb_dim))
        else:
            self.pos_row_embed = nn.Embedding(self.max_rows, self.emb_dim)
            self.pos_col_embed = nn.Embedding(self.max_cols, self.emb_dim)

        if self.use_grid_statistics:
            # shape tokens
            self.row_shape_embed = nn.Embedding(self.max_rows, self.emb_dim)
            self.col_shape_embed = nn.Embedding(self.max_cols, self.emb_dim)

            # statistic tokens
            self.most_common_embed = nn.Embedding(self.vocab_size, self.emb_dim)
            self.least_common_embed = nn.Embedding(self.vocab_size, self.emb_dim)
            self.unique_count_embed = nn.Embedding(self.vocab_size + 1, self.emb_dim)

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.emb_dim))

        # How many tokens come before the H*W grid tokens: CLS, then (unless
        # `use_grid_statistics` is false) the five metadata tokens. Callers that read
        # the grid part of the sequence back out (the world model's heads) slice at this offset.
        self.num_prefix_tokens = 6 if self.use_grid_statistics else 1

        # dropout on embeddings
        self.emb_drop = nn.Dropout(self.emb_dropout)

        # stack of pre-norm transformer blocks
        self.layers = nn.ModuleList([
            PreNormTransformerBlock(
                emb_dim=self.emb_dim,
                heads=self.heads,
                mlp_dim=self.mlp_dim,
                dropout=self.dropout
            )
            for _ in range(self.depth)
        ])

        # final projection
        self.to_latent = nn.Linear(self.emb_dim, latent_dim) \
            if self.emb_dim != latent_dim else nn.Identity()
        
        # final normalization for CLS token
        self.final_norm = nn.LayerNorm(self.emb_dim)
        
        # print model statistics
        num_params = sum(p.numel() for p in self.parameters())
        print(f"[StateEncoder] Number of parameters: {num_params}")

    def forward(self,
                x: torch.LongTensor,
                shape_h: torch.LongTensor = None,
                shape_w: torch.LongTensor = None,
                most_common_color: torch.LongTensor = None,
                least_common_color: torch.LongTensor = None,
                num_unique_colors: torch.LongTensor = None,
                return_tokens: bool = False):
        """
        Args:
            x: (B, H, W) ints in [-1..vocab_size-2], where -1 is padding.
            shape_h: (B,) ints in [1..H]
            shape_w: (B,) ints in [1..W]
            most_common_color, least_common_color: (B,) ints in [0..vocab_size-1]
            num_unique_colors: (B,) ints in [0..vocab_size]
            return_tokens: return the whole sequence instead of pooling to CLS.
        Returns:
            (B, latent_dim) pooled CLS representation, or, when `return_tokens`,
            the pair ((B, 1+5+H*W, latent_dim), (B, 1+5+H*W) padding mask).
        """

        if x.dim() == 4 and x.shape[1] == 1:
            x = x.squeeze(1)  # (B, H, W)

        B, H, W = x.shape

        # 1) mask & shift tokens
        grid_mask = (x != self.padding_value)            # (B, H, W)
        x_tok = (x + 1).clamp(min=0)                     # -1→0, others shift
        x_emb = self.color_embed(x_tok)                  # (B, H, W, emb_dim)

        # 2) positional embeddings
        if self.scaled_pos:
            rows = torch.arange(1, H+1, device=x.device).unsqueeze(1)  # (H,1)
            cols = torch.arange(1, W+1, device=x.device).unsqueeze(1)  # (W,1)
            pos_row = rows * self.pos_row_embed                       # (H,emb_dim)
            pos_col = cols * self.pos_col_embed                       # (W,emb_dim)
        else:
            pos_row = self.pos_row_embed(torch.arange(H, device=x.device))
            pos_col = self.pos_col_embed(torch.arange(W, device=x.device))
        pos = pos_row[:, None, :] + pos_col[None, :, :]               # (H, W, emb_dim)
        x_emb = x_emb + pos.unsqueeze(0)                              # (B, H, W, emb_dim)

        # flatten grid
        x_flat = x_emb.view(B, H*W, self.emb_dim)                     # (B, H*W, emb_dim)
        grid_mask = grid_mask.view(B, H*W)                            # (B, H*W)

        # 3) shape + stats + CLS tokens
        cls = self.cls_token.expand(B, -1, -1)                        # (B,1,emb_dim)
        if self.use_grid_statistics:
            if shape_h is None or num_unique_colors is None:
                raise ValueError("this encoder reads the five grid statistics; pass them or set "
                                 "encoder_params.use_grid_statistics: false")
            row_tok = self.row_shape_embed(shape_h - 1)               # (B, emb_dim)
            col_tok = self.col_shape_embed(shape_w - 1)               # (B, emb_dim)
            mc_tok  = self.most_common_embed(most_common_color)       # (B, emb_dim)
            lc_tok  = self.least_common_embed(least_common_color)     # (B, emb_dim)
            uq_tok  = self.unique_count_embed(num_unique_colors)      # (B, emb_dim)
            extras = torch.stack([row_tok, col_tok, mc_tok, lc_tok, uq_tok], dim=1)  # (B,5,emb_dim)
            seq = torch.cat([cls, extras, x_flat], dim=1)             # (B,1+5+H*W,emb_dim)
        else:
            seq = torch.cat([cls, x_flat], dim=1)                     # (B,1+H*W,emb_dim)

        # 4) dropout
        seq = self.emb_drop(seq)

        # 5) padding mask (True = mask out)
        extras_mask = torch.zeros(B, self.num_prefix_tokens, dtype=torch.bool, device=x.device)  # CLS (+5) always kept
        full_mask = torch.cat([extras_mask, ~grid_mask], dim=1)             # (B,prefix+H*W)

        # 6) apply pre‐norm transformer blocks
        out = seq
        for layer in self.layers:
            out = layer(out, src_key_padding_mask=full_mask)

        # 7) either hand back every token, or pool to CLS
        if return_tokens:
            # Pooling to CLS throws away where in the grid each piece of
            # information was, which is the bottleneck the world model avoids.
            # The same LayerNorm and projection are applied per token as the CLS
            # path applies to one, so the two are directly comparable and every
            # parameter of the encoder still gets a gradient.
            return self.to_latent(self.final_norm(out)), full_mask
        cls_out = out[:, 0, :]                                          # (B, emb_dim)
        cls_out = self.final_norm(cls_out)                              # Apply final LayerNorm
        return self.to_latent(cls_out)                                  # (B, latent_dim)
