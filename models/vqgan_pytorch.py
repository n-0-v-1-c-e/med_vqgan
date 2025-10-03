"""
Pure PyTorch implementation of VQ-GAN
Based on "Taming Transformers for High-Resolution Image Synthesis"
https://arxiv.org/abs/2012.09841

This implementation uses the existing encoder/decoder and quantizer 
from med_vqgan/models/vqvae/ and provides a clean PyTorch interface.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any, Optional

# Import existing implementations
from .vqvae.model import Encoder, Decoder
from .vqvae.quantize import VectorQuantizer2 as VectorQuantizer
from .vqvae.quantize import GumbelQuantize, EMAVectorQuantizer


class VQModel(nn.Module):
    """
    Base VQ-GAN model with standard Vector Quantizer.
    """
    def __init__(self,
                 ddconfig: Dict[str, Any],
                 n_embed: int,
                 embed_dim: int,
                 ckpt_path: Optional[str] = None,
                 ignore_keys: list = [],
                 image_key: str = "image",
                 colorize_nlabels: Optional[int] = None,
                 monitor: Optional[str] = None,
                 remap: Optional[str] = None,
                 sane_index_shape: bool = False,
                 beta: float = 0.25):
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize = VectorQuantizer(n_embed, embed_dim, beta=beta,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        # Store common config details useful to subclasses
        self._z_channels = int(ddconfig.get("z_channels", 0))
        self._out_channels = int(ddconfig.get("out_ch", 0))
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels) == int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

    def init_from_ckpt(self, path: str, ignore_keys: list = []):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        """Encode input to quantized representation"""
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        return quant, emb_loss, info

    def decode(self, quant: torch.Tensor) -> torch.Tensor:
        """Decode quantized representation to image"""
        quant = self.post_quant_conv(quant)
        wider_dec = self.decoder(quant)
        dec = torch.sigmoid(wider_dec)
        return dec

    def decode_code(self, code_b: torch.Tensor) -> torch.Tensor:
        """Decode from codebook indices"""
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: encode -> quantize -> decode"""
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def get_input(self, batch: Dict[str, torch.Tensor], k: str = None) -> torch.Tensor:
        """Extract input tensor from batch"""
        if k is None:
            k = self.image_key
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def get_last_layer(self):
        """Get last layer for gradient calculations"""
        return self.decoder.conv_out.weight

    @torch.no_grad()
    def encode_to_indices(self, x: torch.Tensor) -> torch.Tensor:
        """Encode image to discrete indices"""
        h = self.encoder(x)
        h = self.quant_conv(h)
        _, _, (_, _, indices) = self.quantize(h)
        return indices

    @torch.no_grad()
    def decode_from_indices(self, indices: torch.Tensor, z_shape: Tuple[int, ...] = None) -> torch.Tensor:
        """Decode image from discrete indices"""
        z_q = self.quantize.get_codebook_entry(indices, shape=z_shape)
        return self.decode(z_q)

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2. * (x - x.min()) / (x.max() - x.min()) - 1.
        return x


class VQSegmentationModel(VQModel):
    """VQ-GAN model for segmentation masks"""
    def __init__(self, n_labels: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("colorize", torch.randn(3, n_labels, 1, 1))

    @torch.no_grad()
    def log_images(self, batch: Dict[str, torch.Tensor], **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        if x.shape[1] > 3:
            # colorize with random projection
            assert xrec.shape[1] > 3
            # convert logits to indices
            xrec = torch.argmax(xrec, dim=1, keepdim=True)
            xrec = F.one_hot(xrec, num_classes=x.shape[1])
            xrec = xrec.squeeze(1).permute(0, 3, 1, 2).float()
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log


class GumbelVQ(VQModel):
    """VQ-GAN model with Gumbel Quantizer"""
    def __init__(self,
                 ddconfig: Dict[str, Any],
                 n_embed: int,
                 embed_dim: int,
                 temperature_scheduler_config: Dict[str, Any] = None,
                 ckpt_path: Optional[str] = None,
                 ignore_keys: list = [],
                 image_key: str = "image",
                 colorize_nlabels: Optional[int] = None,
                 monitor: Optional[str] = None,
                 kl_weight: float = 1e-8,
                 temp_init: float = 1.0,
                 remap: Optional[str] = None):

        z_channels = ddconfig["z_channels"]
        super().__init__(ddconfig,
                         None,  # lossconfig placeholder
                         n_embed,
                         embed_dim,
                         ckpt_path=None,
                         ignore_keys=ignore_keys,
                         image_key=image_key,
                         colorize_nlabels=colorize_nlabels,
                         monitor=monitor,
                         )

        self.vocab_size = n_embed
        self.quantize = GumbelQuantize(z_channels, embed_dim,
                                       n_embed=n_embed,
                                       kl_weight=kl_weight, temp_init=temp_init,
                                       remap=remap)

        if temperature_scheduler_config is not None:
            # Temperature scheduler would need to be implemented
            pass

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

    def temperature_scheduling(self):
        # Temperature scheduling would be implemented here
        pass

    def encode_to_prequant(self, x: torch.Tensor):
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

    def decode_code(self, code_b: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Gumbel quantizer doesn't support decode_code")

    @torch.no_grad()
    def log_images(self, batch: Dict[str, torch.Tensor], **kwargs):
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        # encode
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, _, _ = self.quantize(h)
        # decode
        x_rec = self.decode(quant)
        log["inputs"] = x
        log["reconstructions"] = x_rec
        return log


class EMAVQ(VQModel):
    """VQ-GAN model with EMA Vector Quantizer"""
    def __init__(self,
                 ddconfig: Dict[str, Any],
                 n_embed: int,
                 embed_dim: int,
                 ckpt_path: Optional[str] = None,
                 ignore_keys: list = [],
                 image_key: str = "image",
                 colorize_nlabels: Optional[int] = None,
                 monitor: Optional[str] = None,
                 remap: Optional[str] = None,
                 sane_index_shape: bool = False,
                 beta: float = 0.25,
                 decay: float = 0.99,
                 eps: float = 1e-5):
        super().__init__(ddconfig,
                         n_embed,
                         embed_dim,
                         ckpt_path=None,
                         ignore_keys=ignore_keys,
                         image_key=image_key,
                         colorize_nlabels=colorize_nlabels,
                         monitor=monitor,
                         )
        self.quantize = EMAVectorQuantizer(n_embed=n_embed,
                                           embedding_dim=embed_dim,
                                           beta=beta,
                                           decay=decay,
                                           eps=eps,
                                           remap=remap)

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)


class VQNoDiscModel(VQModel):
    """VQ-GAN model without discriminator (for reconstruction-only training)"""
    def __init__(self,
                 ddconfig: Dict[str, Any],
                 n_embed: int,
                 embed_dim: int,
                 ckpt_path: Optional[str] = None,
                 ignore_keys: list = [],
                 image_key: str = "image",
                 colorize_nlabels: Optional[int] = None,
                 beta: float = 0.25):
        super().__init__(ddconfig=ddconfig, 
                         n_embed=n_embed, 
                         embed_dim=embed_dim,
                         ckpt_path=ckpt_path, 
                         ignore_keys=ignore_keys, 
                         image_key=image_key,
                         colorize_nlabels=colorize_nlabels,
                         beta=beta)


def create_vqgan_model(
    # Image dimensions
    resolution: int = 256,
    in_channels: int = 3,
    out_channels: int = 3,
    # Architecture
    ch: int = 128,
    ch_mult: Tuple[int, ...] = (1, 1, 2, 2, 4),
    num_res_blocks: int = 2,
    attn_resolutions: Tuple[int, ...] = (16,),
    z_channels: int = 256,
    # Quantizer
    quantizer_type: str = "vector",  # "vector", "gumbel", "ema", "no_disc"
    n_embed: int = 1024,
    embed_dim: int = 256,
    beta: float = 0.25,
    # Other
    dropout: float = 0.0,
    double_z: bool = False,
    **kwargs
):
    """
    Factory function to create a VQ-GAN model with reasonable defaults.
    
    Args:
        resolution: Input image resolution
        in_channels: Number of input channels (3 for RGB)
        out_channels: Number of output channels (3 for RGB)
        ch: Base number of channels
        ch_mult: Channel multipliers for each resolution level
        num_res_blocks: Number of residual blocks per level
        attn_resolutions: Resolutions to apply self-attention
        z_channels: Number of channels in latent space
        quantizer_type: Type of quantizer ("vector", "gumbel", "ema", "no_disc")
        n_embed: Size of codebook
        embed_dim: Dimension of codebook entries
        beta: Commitment loss weight
        dropout: Dropout probability
        double_z: Whether to double z channels for variance modeling
        
    Returns:
        VQ-GAN model instance
    """
    ddconfig = {
        "double_z": double_z,
        "z_channels": z_channels,
        "resolution": resolution,
        "in_channels": in_channels,
        "out_ch": out_channels,
        "ch": ch,
        "ch_mult": list(ch_mult),
        "num_res_blocks": num_res_blocks,
        "attn_resolutions": list(attn_resolutions),
        "dropout": dropout
    }
    
    if quantizer_type == "vector":
        return VQModel(
            ddconfig=ddconfig,
            n_embed=n_embed,
            embed_dim=embed_dim,
            beta=beta,
            **kwargs
        )
    elif quantizer_type == "gumbel":
        return GumbelVQ(
        ddconfig=ddconfig,
        n_embed=n_embed,
        embed_dim=embed_dim,
        **kwargs
    )
    elif quantizer_type == "ema":
        return EMAVQ(
            ddconfig=ddconfig,
            n_embed=n_embed,
            embed_dim=embed_dim,
            beta=beta,
            **kwargs
        )
    elif quantizer_type == "no_disc":
        return VQNoDiscModel(
            ddconfig=ddconfig,
            n_embed=n_embed,
            embed_dim=embed_dim,
            beta=beta,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown quantizer type: {quantizer_type}") 