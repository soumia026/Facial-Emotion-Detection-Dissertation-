# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from torch import Tensor
from typing import Optional, Tuple

from timm.models.vision_transformer import VisionTransformer, _cfg
from timm.models.registry import register_model
from timm.models.layers import trunc_normal_

from timm.models.layers import DropPath, PatchEmbed
from timm.models.vision_transformer import _load_weights

import math

from collections import namedtuple

from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.utils.generation import GenerationMixin
from mamba_ssm.utils.hf import load_config_hf, load_state_dict_hf

from rope import *
import random

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

from models_mamba import Block, create_block, _init_weights, segm_init_weights


class MultiModalVisionMamba(nn.Module):
    """
    Multi-modal Vision Mamba for facial emotion classification.
    Supports RGB only, thermal only, and combined RGB+thermal with early and late fusion strategies.
    """
    def __init__(self, 
                 img_size=224, 
                 patch_size=16, 
                 depth=24, 
                 embed_dim=192, 
                 channels=3, 
                 num_classes=7,  # 7 emotion classes
                 modality='combined',
                 fusion_type='late',
                 ssm_cfg=None, 
                 drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_epsilon: float = 1e-5, 
                 rms_norm: bool = False, 
                 initializer_cfg=None,
                 fused_add_norm=False,
                 residual_in_fp32=False,
                 device=None,
                 dtype=None,
                 ft_seq_len=None,
                 pt_hw_seq_len=14,
                 final_pool_type='none',
                 if_abs_pos_embed=False,
                 if_rope=False,
                 if_rope_residual=False,
                 bimamba_type="none",
                 if_cls_token=False,
                 **kwargs):
        factory_kwargs = {"device": device, "dtype": dtype}
        kwargs.update(factory_kwargs) 
        super().__init__()
        
        self.modality = modality
        self.fusion_type = fusion_type
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.final_pool_type = final_pool_type
        self.if_abs_pos_embed = if_abs_pos_embed
        self.if_rope = if_rope
        self.if_rope_residual = if_rope_residual
        self.if_cls_token = if_cls_token
        self.num_tokens = 1 if if_cls_token else 0

        # pretrain parameters
        self.num_classes = num_classes
        self.d_model = self.num_features = self.embed_dim = embed_dim

        # Adjust input channels based on modality
        if modality == 'combined' and fusion_type == 'early':
            # Early fusion: concatenate RGB and thermal along channel dimension
            input_channels = channels * 2  # 6 channels (3 RGB + 3 thermal)
        else:
            input_channels = channels  # 3 channels for single modality

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=input_channels, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        if if_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        if if_abs_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, self.embed_dim))
            self.pos_drop = nn.Dropout(p=drop_rate)

        if if_rope:
            half_head_dim = embed_dim // 2
            hw_seq_len = img_size // patch_size
            self.rope = VisionRotaryEmbeddingFast(
                dim=half_head_dim,
                pt_seq_len=pt_hw_seq_len,
                ft_seq_len=hw_seq_len
            )

        # For late fusion, create separate encoders for RGB and thermal
        if modality == 'combined' and fusion_type == 'late':
            # RGB encoder
            self.rgb_patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=channels, embed_dim=embed_dim)
            
            # Thermal encoder
            self.thermal_patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=channels, embed_dim=embed_dim)
            
            # Fusion layer for late fusion
            self.fusion_layer = nn.Linear(embed_dim * 2, embed_dim)
            
            # Position embeddings for late fusion
            if if_abs_pos_embed:
                self.rgb_pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, self.embed_dim))
                self.thermal_pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, self.embed_dim))

        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        # TODO: release this comment
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        
        # transformer blocks
        self.layers = nn.ModuleList(
            [
                create_block(
                    embed_dim,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    bimamba_type=bimamba_type,
                    drop_path=inter_dpr[i],
                    **factory_kwargs,
                )
                for i in range(depth)
            ]
        )
        
        # For late fusion, create separate layers for RGB and thermal
        if modality == 'combined' and fusion_type == 'late':
            self.rgb_layers = nn.ModuleList(
                [
                    create_block(
                        embed_dim,
                        ssm_cfg=ssm_cfg,
                        norm_epsilon=norm_epsilon,
                        rms_norm=rms_norm,
                        residual_in_fp32=residual_in_fp32,
                        fused_add_norm=fused_add_norm,
                        layer_idx=i,
                        bimamba_type=bimamba_type,
                        drop_path=inter_dpr[i],
                        **factory_kwargs,
                    )
                    for i in range(depth)
                ]
            )
            
            self.thermal_layers = nn.ModuleList(
                [
                    create_block(
                        embed_dim,
                        ssm_cfg=ssm_cfg,
                        norm_epsilon=norm_epsilon,
                        rms_norm=rms_norm,
                        residual_in_fp32=residual_in_fp32,
                        fused_add_norm=fused_add_norm,
                        layer_idx=i,
                        bimamba_type=bimamba_type,
                        drop_path=inter_dpr[i],
                        **factory_kwargs,
                    )
                    for i in range(depth)
                ]
            )
        
        # output head
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            embed_dim, eps=norm_epsilon, **factory_kwargs
        )

        self.pre_logits = nn.Identity()

        # original init
        self.apply(segm_init_weights)
        self.head.apply(segm_init_weights)
        if if_abs_pos_embed:
            trunc_normal_(self.pos_embed, std=.02)
            if modality == 'combined' and fusion_type == 'late':
                trunc_normal_(self.rgb_pos_embed, std=.02)
                trunc_normal_(self.thermal_pos_embed, std=.02)

        # mamba init
        self.apply(
            partial(
                _init_weights,
                n_layer=depth,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "dist_token", "rgb_pos_embed", "thermal_pos_embed"}

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path, prefix=""):
        _load_weights(self, checkpoint_path, prefix)

    def _forward_single_modality(self, x, layers, patch_embed, pos_embed, inference_params=None):
        """Forward pass for a single modality with specific patch embedding."""
        B = x.shape[0]
        x = patch_embed(x)
        
        if self.if_cls_token:
            cls_token = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)

        if self.if_abs_pos_embed and pos_embed is not None:
            x = x + pos_embed
            x = self.pos_drop(x)

        # mamba impl
        residual = None
        hidden_states = x
        for layer in layers:
            # rope about
            if self.if_rope:
                hidden_states = self.rope(hidden_states)
                if residual is not None and self.if_rope_residual:
                    residual = self.rope(residual)

            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params
            )

        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            # Set prenorm=False here since we don't need the residual
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_add_norm_fn(
                self.drop_path(hidden_states),
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        # return only cls token if it exists
        if self.if_cls_token:
            return hidden_states[:, 0, :]

        if self.final_pool_type == 'none':
            return hidden_states[:, -1, :]
        elif self.final_pool_type == 'mean':
            return hidden_states.mean(dim=1)
        elif self.final_pool_type == 'max':
            return hidden_states.max(dim=1)
        elif self.final_pool_type == 'all':
            return hidden_states
        else:
            raise NotImplementedError

    def forward_features_single(self, x, layers, pos_embed=None, inference_params=None):
        """Forward pass for single modality (RGB or thermal only)."""
        return self._forward_single_modality(x, layers, self.patch_embed, pos_embed, inference_params)

    def forward_features(self, x, inference_params=None):
        """Forward pass for features extraction."""
        if self.modality == 'rgb' or self.modality == 'thermal':
            # Single modality
            return self.forward_features_single(x, self.layers, inference_params=inference_params)
        
        elif self.modality == 'combined':
            if self.fusion_type == 'early':
                # Early fusion: x is already concatenated along channel dimension
                return self.forward_features_single(x, self.layers, inference_params=inference_params)
            
            elif self.fusion_type == 'late':
                # Late fusion: x is a tuple of (rgb_image, thermal_image)
                rgb_image, thermal_image = x
                
                # Process RGB image with RGB-specific components
                rgb_features = self._forward_single_modality(
                    rgb_image, self.rgb_layers, self.rgb_patch_embed, 
                    self.rgb_pos_embed if hasattr(self, 'rgb_pos_embed') else self.pos_embed, 
                    inference_params
                )
                
                # Process thermal image with thermal-specific components
                thermal_features = self._forward_single_modality(
                    thermal_image, self.thermal_layers, self.thermal_patch_embed,
                    self.thermal_pos_embed if hasattr(self, 'thermal_pos_embed') else self.pos_embed,
                    inference_params
                )
                
                # Fuse features
                combined_features = torch.cat([rgb_features, thermal_features], dim=-1)
                fused_features = self.fusion_layer(combined_features)
                
                return fused_features
        
        else:
            raise ValueError(f"Unknown modality: {self.modality}")

    def forward(self, x, return_features=False, inference_params=None):
        x = self.forward_features(x, inference_params)
        if return_features:
            return x
        x = self.head(x)
        return x


# Model registration functions for different modalities
@register_model
def vim_tiny_patch16_224_facial_emotion_rgb(pretrained=False, **kwargs):
    """Vision Mamba for RGB-only facial emotion classification."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=192, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='rgb', num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vim_tiny_patch16_224_facial_emotion_thermal(pretrained=False, **kwargs):
    """Vision Mamba for thermal-only facial emotion classification."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=192, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='thermal', num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vim_tiny_patch16_224_facial_emotion_combined_early(pretrained=False, **kwargs):
    """Vision Mamba for combined RGB+thermal facial emotion classification with early fusion."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=192, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='combined', fusion_type='early', 
        num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vim_tiny_patch16_224_facial_emotion_combined_late(pretrained=False, **kwargs):
    """Vision Mamba for combined RGB+thermal facial emotion classification with late fusion."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=192, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='combined', fusion_type='late', 
        num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model


# Larger model variants
@register_model
def vim_small_patch16_224_facial_emotion_rgb(pretrained=False, **kwargs):
    """Small Vision Mamba for RGB-only facial emotion classification."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=384, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='rgb', num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vim_small_patch16_224_facial_emotion_thermal(pretrained=False, **kwargs):
    """Small Vision Mamba for thermal-only facial emotion classification."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=384, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='thermal', num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vim_small_patch16_224_facial_emotion_combined_early(pretrained=False, **kwargs):
    """Small Vision Mamba for combined RGB+thermal facial emotion classification with early fusion."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=384, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='combined', fusion_type='early', 
        num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def vim_small_patch16_224_facial_emotion_combined_late(pretrained=False, **kwargs):
    """Small Vision Mamba for combined RGB+thermal facial emotion classification with late fusion."""
    model = MultiModalVisionMamba(
        patch_size=16, embed_dim=384, depth=24, rms_norm=True, 
        residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', 
        if_abs_pos_embed=True, if_rope=True, if_rope_residual=True, 
        bimamba_type="v2", modality='combined', fusion_type='late', 
        num_classes=7, **kwargs)
    model.default_cfg = _cfg()
    return model 