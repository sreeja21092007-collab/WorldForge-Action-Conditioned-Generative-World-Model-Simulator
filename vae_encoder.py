"""
WorldForge — Week 1 Pretrained VAE Encoder Wrapper
GitHub Branch: week1-latent-encoding

Wraps a pretrained Variational Autoencoder (default: `stabilityai/sd-vae-ft-mse`
via Hugging Face `diffusers`) to compress preprocessed RGB frames [B, 3, H, W]
into latent tensor representations [B, 4, H/8, W/8].

Week 1 Scope: Encoder-only representation extraction. No Diffusion Transformer,
no action-conditioned prediction, and no autoregressive rollout.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
from diffusers import AutoencoderKL

logger = logging.getLogger(__name__)

DEFAULT_VAE_MODEL_ID = "stabilityai/sd-vae-ft-mse"


class PretrainedVAEEncoder:
    """Loads a frozen pretrained AutoencoderKL and encodes RGB images into latents."""

    def __init__(
        self,
        model_id: str = DEFAULT_VAE_MODEL_ID,
        device: Optional[str] = None,
        dtype: str = "float32",
        use_deterministic_mean: bool = True,
    ) -> None:
        self.model_id = model_id
        self.use_deterministic_mean = use_deterministic_mean
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = self._resolve_dtype(dtype, self.device)

        logger.info("Loading pretrained VAE '%s' on %s (%s)", model_id, self.device, self.dtype)
        try:
            self.vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=self.dtype)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load pretrained VAE '{model_id}'. "
                "Verify internet access or point --model-id to a local checkpoint directory."
            ) from exc

        self.vae.to(self.device)
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad_(False)

        self.scaling_factor: float = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        self.latent_channels: int = int(getattr(self.vae.config, "latent_channels", 4))
        self.downsample_factor: int = 8

    @staticmethod
    def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if dtype_name.lower() not in mapping:
            raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from: {sorted(mapping)}")
        resolved = mapping[dtype_name.lower()]
        if device.type == "cpu" and resolved == torch.float16:
            logger.warning("float16 on CPU is slow or unsupported; falling back to float32.")
            return torch.float32
        return resolved

    def expected_latent_shape(self, input_shape: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Compute expected [B, C_latent, H/8, W/8] output shape for a [B, 3, H, W] input."""
        batch, channels, height, width = input_shape
        if channels != 3:
            raise ValueError(f"Expected 3 RGB input channels, received {channels}.")
        if height % self.downsample_factor != 0 or width % self.downsample_factor != 0:
            raise ValueError(
                f"Input spatial dimensions ({height}x{width}) must be divisible by "
                f"{self.downsample_factor}."
            )
        return (
            batch,
            self.latent_channels,
            height // self.downsample_factor,
            width // self.downsample_factor,
        )

    @torch.no_grad()
    def encode(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of RGB tensors scaled to [-1.0, 1.0].

        Args:
            image_tensor: Float tensor of shape [B, 3, H, W] in [-1, 1].

        Returns:
            Scaled latent tensor of shape [B, 4, H/8, W/8] on CPU (float32).
        """
        if image_tensor.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, 3, H, W], got shape {tuple(image_tensor.shape)}.")

        expected_out = self.expected_latent_shape(tuple(image_tensor.shape))  # type: ignore[arg-type]
        inputs = image_tensor.to(device=self.device, dtype=self.dtype)

        posterior = self.vae.encode(inputs).latent_dist
        latents = posterior.mean if self.use_deterministic_mean else posterior.sample()
        latents = latents * self.scaling_factor

        if tuple(latents.shape) != expected_out:
            raise RuntimeError(
                f"VAE output shape mismatch: expected {expected_out}, got {tuple(latents.shape)}."
            )

        return latents.detach().to(device="cpu", dtype=torch.float32)
