# ═══════════════════════════════════════════════════════════════════════════════
# Phase  4 complete 
# FFT Branch
# ═══════════════════════════════════════════════════════════════════════════════
import gc
import math
import torch
import torch.nn as nn

from torchvision.models import (
    efficientnet_b2,
    EfficientNet_B2_Weights
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_MULTI_GPU = False

IMG_SIZE = 224
NUM_FRAMES = 32

EMBED_DIM = 384
FFT_DIM = 256

N_HEADS = 8
N_LAYERS = 4

UNCERTAINTY_T = 0.10
# Final calibrated thresholds
OPT_THRESHOLD  = 0.5669
REAL_THRESHOLD = 0.4669
FAKE_THRESHOLD = 0.6669

IMAGENET_MEAN = [0.485,0.456,0.406]
IMAGENET_STD  = [0.229,0.224,0.225]


class FFTBranch(nn.Module):
    """
    Frequency-domain branch for deepfake detection.

    Input:
        [B*T, 3, H, W]

    Output:
        [B*T, FFT_DIM]

    Notes:
        • Receives ImageNet-normalized tensors
        • Converts back to pixel space
        • Computes log-magnitude FFT spectrum
        • Learns frequency artifacts
    """

    

    def __init__(
        self,
        img_size: int = 224,
        out_dim: int = FFT_DIM      # FFT_DIM = 128
    ):
        super().__init__()

        self.img_size = img_size
        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN,dtype=torch.float32).view(1,3,1,1)
        )

        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD,dtype=torch.float32).view(1,3,1,1)
        )

        self.encoder = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.GELU(),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.GELU(),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.GELU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),

            nn.Linear(
                128 * 16,
                out_dim          # 128
            ),

            nn.LayerNorm(out_dim)
        )

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        # ----------------------------------------------------------
        # Undo ImageNet normalization
        # ----------------------------------------------------------
        x = x * self.std.to(dtype=x.dtype) + self.mean.to(dtype=x.dtype)

        # ----------------------------------------------------------
        # RGB → grayscale
        # ----------------------------------------------------------
        gray = (
            0.299 * x[:, 0]
            + 0.587 * x[:, 1]
            + 0.114 * x[:, 2]
        ).unsqueeze(1)

        # ----------------------------------------------------------
        # FFT
        # ----------------------------------------------------------
        fft = torch.fft.fft2(
            gray,
            norm="ortho"
        )

        fft = torch.fft.fftshift(
            fft,
            dim=(-2, -1)
        )

        magnitude = torch.log1p(
            fft.abs()
        )

        # ----------------------------------------------------------
        # Per-image normalization
        # ----------------------------------------------------------
        mean = magnitude.mean(
            dim=(-2,-1),
            keepdim=True
        )

        std = magnitude.std(
            dim=(-2,-1),
            keepdim=True
        )

        magnitude = (
            magnitude - mean
        ) / (
            std + 1e-6
        )

        # ----------------------------------------------------------
        # Frequency encoder
        # ----------------------------------------------------------
        return self.encoder(
            magnitude
        )


class SpatialBranch(nn.Module):

    def __init__(
        self,
        out_dim=EMBED_DIM,
        freeze_backbone=True
    ):
        super().__init__()

        backbone = efficientnet_b2(
            weights=EfficientNet_B2_Weights.IMAGENET1K_V1
        )

        self.features = backbone.features
        self.avgpool = backbone.avgpool

        if freeze_backbone:

            # freeze everything
            for p in self.features.parameters():
                p.requires_grad = False

            # train blocks 4–8
            for idx in [4,5,6,7,8]:
                for p in self.features[idx].parameters():
                    p.requires_grad = True

        self.proj = nn.Sequential(
            nn.Linear(1408, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU()
        )

    def forward(self,x):

        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x,1)

        return self.proj(x)


class SinusoidalPositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_len=500
    ):
        super().__init__()

        pe = torch.zeros(max_len,d_model)

        position = torch.arange(
            0,
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2
            )
            *
            (-math.log(10000.0)/d_model)
        )

        pe[:,0::2] = torch.sin(
            position*div_term
        )

        pe[:,1::2] = torch.cos(
            position*div_term
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0)
        )

    def forward(self,x):

        return x + self.pe[:,:x.size(1)]


class GatedAttentionPooling(nn.Module):

    def __init__(
        self,
        dim
    ):
        super().__init__()

        self.attn_v = nn.Sequential(
            nn.Linear(dim,128),
            nn.Tanh()
        )

        self.attn_u = nn.Sequential(
            nn.Linear(dim,128),
            nn.Sigmoid()
        )

        self.attn_w = nn.Linear(
            128,
            1
        )

    def forward(self,x):

        a = self.attn_v(x)
        b = self.attn_u(x)

        scores = self.attn_w(
            a*b
        )

        weights = torch.softmax(
            scores,
            dim=1
        )

        pooled = (
            x*weights
        ).sum(dim=1)

        return pooled, weights

# ═══════════════════════════════════════════════════════════════════════════════
# DeepfakeDetectorV3
# ═══════════════════════════════════════════════════════════════════════════════

class DeepfakeDetectorV3(nn.Module):

    def __init__(
        self,
        num_frames=NUM_FRAMES,
        img_size=IMG_SIZE,
        embed_dim=EMBED_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        dropout=0.2,
        freeze_backbone=True
    ):
        super().__init__()

        self.num_frames = num_frames
        self.embed_dim = embed_dim

        # branches
        self.spatial_branch = SpatialBranch(
            out_dim=embed_dim,
            freeze_backbone=freeze_backbone
        )

        self.fft_branch = FFTBranch(
            img_size=img_size,
            out_dim=FFT_DIM
        )

        # fusion 384 -> 256
        self.fusion = nn.Sequential(

            nn.Linear(
                embed_dim + FFT_DIM,
                embed_dim
            ),

            nn.LayerNorm(embed_dim),

            nn.GELU(),

            nn.Dropout(dropout)
        )

        # positional encoding
        self.pos_enc = SinusoidalPositionalEncoding(
            embed_dim,
            num_frames
        )

        # transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=768,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False
        )
        self.post_transformer_norm = nn.LayerNorm(
            embed_dim
        )

        # gated attention
        self.attn_pool = GatedAttentionPooling(
            embed_dim
        )

        # deep classifier
        self.classifier = nn.Sequential(

            nn.Linear(
                embed_dim,
                256
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                256,
                128
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                128,
                1
            )
        )

        self._init_weights()

    # ------------------------------------------------------------------

    def _init_weights(self):

        for m in [
            self.fusion,
            self.classifier,
            self.attn_pool
        ]:

            for layer in m.modules():

                if isinstance(
                    layer,
                    nn.Linear
                ):

                    nn.init.xavier_uniform_(
                        layer.weight
                    )

                    if layer.bias is not None:
                        nn.init.zeros_(
                            layer.bias
                        )

    # ------------------------------------------------------------------

    def extract_frame_features(
        self,
        x
    ):

        B,T,C,H,W = x.shape

        x = x.view(
            B*T,
            C,
            H,
            W
        )

        spatial = self.spatial_branch(
            x
        )

        fft = self.fft_branch(
            x
        )

        fused = self.fusion(
            torch.cat(
                [
                    spatial,
                    fft
                ],
                dim=-1
            )
        )

        return fused.view(
            B,
            T,
            self.embed_dim
        )

    # ------------------------------------------------------------------

    def forward(
        self,
        x,
        return_attention=False
    ):

        feats = self.extract_frame_features(
            x
        )

        feats = self.pos_enc(
            feats
        )

        context = self.transformer(
            feats
        )

        # residual
        context = context + feats
        context = self.post_transformer_norm(
            context
        )

        pooled, attn = self.attn_pool(
            context
        )

        logits = self.classifier(
            pooled
        ).squeeze(1)

        if return_attention:
            return logits, attn
        return logits

    # ------------------------------------------------------------------

    def predict_with_uncertainty(
        self,
        x,
        opt_threshold=0.5,
        uncertainty_margin=UNCERTAINTY_T
    ):

        with torch.no_grad():

            logits = self.forward(
                x
            )

            probs = torch.sigmoid(
                logits
            )

        results = []

        for p in probs.cpu().numpy():

            d = abs(
                float(p)
                -
                opt_threshold
            )

            if d < uncertainty_margin:

                results.append(
                    (
                        "UNCERTAIN",
                        float(p)
                    )
                )

            elif p >= opt_threshold:

                results.append(
                    (
                        "FAKE",
                        float(p)
                    )
                )

            else:

                results.append(
                    (
                        "REAL",
                        float(p)
                    )
                )

        return results

