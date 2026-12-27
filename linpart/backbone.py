"""Frozen DINOv2 backbone."""
import timm
import torch

MODEL = "vit_base_patch14_reg4_dinov2.lvd142m"


def load_backbone(image_size, device):
    """DINOv2-B/14 with registers. timm downloads the weights on first use."""
    backbone = timm.create_model(MODEL, pretrained=True, img_size=image_size)
    return backbone.eval().to(device).requires_grad_(False)


def patch_tokens(backbone, images):
    """Patch tokens [B, N, D] after the final layer normalization."""
    return backbone.forward_features(images.float())[:, backbone.num_prefix_tokens:]


def patch_tokens_and_attention(backbone, images):
    """Patch tokens, and the attention [B, N] of the class token to them in the last block.

    The attention is averaged over the heads and divided by its mean over the image.
    """
    block, seen = backbone.blocks[-1], {}
    hook = block.register_forward_pre_hook(lambda module, inputs: seen.update(x=inputs[0]))
    try:
        tokens = patch_tokens(backbone, images)
    finally:
        hook.remove()
    with torch.no_grad():
        x, attn = block.norm1(seen["x"]), block.attn
        B, L, D = x.shape
        qkv = attn.qkv(x).reshape(B, L, 3, attn.num_heads, D // attn.num_heads)
        query, key, _ = qkv.permute(2, 0, 3, 1, 4)
        attention = ((query[:, :, :1] * attn.scale) @ key.transpose(-2, -1)).float().softmax(-1)
        attention = attention[:, :, 0, backbone.num_prefix_tokens:].mean(1)
    return tokens, attention / attention.mean(1, keepdim=True)
