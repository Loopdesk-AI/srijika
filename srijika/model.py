"""Srijika diffusion components.

- StyleEncoder: frozen Lipika convnextv2_tiny backbone -> K style tokens
  (projection head + learned null token for classifier-free guidance)
- ContentAdapter: optional multi-scale content injection
- build_unet: diffusers UNet2DConditionModel, 128 px, 1-channel output,
  content conditioning by channel concat
- ddim_sample: v-prediction DDIM sampling with CFG
"""

from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn
from diffusers import DDIMScheduler, UNet2DConditionModel

LIPIKA_TIMM = "convnextv2_tiny.fcmae_ft_in22k_in1k"


def load_lipika_backbone(weights: str | Path | None) -> nn.Module:
    """timm convnextv2_tiny in feature mode with Lipika recognizer weights.

    `weights` = local Lipika model.safetensors, or None for ImageNet init.
    """
    net = timm.create_model(LIPIKA_TIMM, pretrained=weights is None,
                            num_classes=0)
    if weights is not None:
        from safetensors.torch import load_file

        sd = load_file(str(weights))
        bb = {k.removeprefix("backbone."): v for k, v in sd.items()
              if k.startswith("backbone.")}
        _, unexpected = net.load_state_dict(bb, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    return net


class StyleEncoder(nn.Module):
    """K reference images -> K style tokens for UNet cross-attention.

    The frozen backbone may be shared between encoders (and the critic):
    pass an already-loaded module as `backbone`.
    """

    def __init__(self, weights: str | Path | None = None,
                 token_dim: int = 768, backbone: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone if backbone is not None \
            else load_lipika_backbone(weights)
        self.backbone.requires_grad_(False)
        dim = self.backbone.num_features  # 768
        self.proj = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, token_dim), nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.null_token = nn.Parameter(torch.zeros(1, 1, token_dim))

    def forward(self, refs: torch.Tensor) -> torch.Tensor:
        """refs [B,K,3,224,224] in [0,1] -> tokens [B,K,token_dim]."""
        B, K = refs.shape[:2]
        self.backbone.eval()
        with torch.no_grad():
            feats = self.backbone(refs.flatten(0, 1))
        return self.proj(feats.view(B, K, -1))

    def null_tokens(self, B: int, K: int) -> torch.Tensor:
        return self.null_token.expand(B, K, -1)


class ContentAdapter(nn.Module):
    """Multi-scale content injection (T2I-Adapter style): re-injects
    template-structure features at every down-block scale via diffusers'
    `down_intrablock_additional_residuals`.

    Output order matches the UNet's pop order:
      [128@64 (post block0), 256@32 (post block1),
       384@32 (intra block2), 512@16 (intra block3)]
    """

    def __init__(self):
        super().__init__()

        def zero_conv(cin, cout):
            c = nn.Conv2d(cin, cout, 3, padding=1)
            nn.init.zeros_(c.weight)
            nn.init.zeros_(c.bias)
            return c

        self.s1 = nn.Sequential(  # 128 -> 64px
            nn.Conv2d(1, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU())
        self.s2 = nn.Sequential(  # 64 -> 32px
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.SiLU())
        self.s3 = nn.Sequential(  # 32 -> 16px
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.SiLU())
        self.h1 = zero_conv(64, 128)
        self.h2 = zero_conv(128, 256)
        self.h3 = zero_conv(128, 384)
        self.h4 = zero_conv(256, 512)

    def forward(self, content: torch.Tensor) -> list[torch.Tensor]:
        """content [B,1,128,128] in [-1,1] -> 4 per-scale feature maps."""
        f1 = self.s1(content)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        return [self.h1(f1), self.h2(f2), self.h3(f2), self.h4(f3)]


def build_unet(cross_dim: int = 768,
               cond_channels: int = 1) -> UNet2DConditionModel:
    return UNet2DConditionModel(
        sample_size=128,
        in_channels=1 + cond_channels,  # noisy target + content [+ skeleton]
        out_channels=1,
        layers_per_block=2,
        block_out_channels=(128, 256, 384, 512),
        down_block_types=(
            "DownBlock2D",            # 128px: conv only
            "DownBlock2D",            # 64px: conv only
            "CrossAttnDownBlock2D",   # 32px
            "CrossAttnDownBlock2D",   # 16px
        ),
        up_block_types=(
            "CrossAttnUpBlock2D",     # 16px
            "CrossAttnUpBlock2D",     # 32px
            "UpBlock2D",              # 64px
            "UpBlock2D",              # 128px
        ),
        cross_attention_dim=cross_dim,
        attention_head_dim=8,
    )


def make_sample_scheduler() -> DDIMScheduler:
    return DDIMScheduler(
        num_train_timesteps=1000,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="v_prediction",
        clip_sample=False,
        set_alpha_to_one=False,
    )


@torch.no_grad()
def ddim_sample(
    unet: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    content: torch.Tensor,           # [B,C,128,128]
    tokens: torch.Tensor,            # [B,K,D]
    null_tokens: torch.Tensor,       # [B,K,D]
    steps: int = 30,
    guidance: float = 3.0,
    generator: torch.Generator | None = None,
    adapter_feats: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    device = content.device
    B = content.shape[0]
    x = torch.randn(B, 1, 128, 128, device=device, generator=generator)
    scheduler.set_timesteps(steps, device=device)
    for t in scheduler.timesteps:
        inp = torch.cat([torch.cat([x, content], dim=1)] * 2)
        cond = torch.cat([tokens, null_tokens])
        tt = t.expand(2 * B)
        extra = {}
        if adapter_feats is not None:
            # same feats for cond + uncond; fresh list every call (the
            # unet pops it in place)
            extra["down_intrablock_additional_residuals"] = [
                torch.cat([f, f]) for f in adapter_feats]
        pred = unet(inp, tt, encoder_hidden_states=cond, **extra).sample
        pc, pu = pred.chunk(2)
        pred = pu + guidance * (pc - pu)
        x = scheduler.step(pred, t, x).prev_sample
    return x.clamp(-1, 1)
