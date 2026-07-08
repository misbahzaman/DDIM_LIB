import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, List, Optional, Union, Sequence


class TimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        # Corrected division for half_dim, ensuring it's at least 1 for log argument
        if half_dim == 0: # Should not happen if dim > 0, but as a safeguard
            if self.dim == 1: # if original dim was 1, half_dim is 0.
                 # Handle this edge case, e.g., by returning a zero tensor or simple mapping
                 # For now, let's ensure half_dim is at least 1 for the formula
                 half_dim = 1 # This would mean dim becomes effectively 2 for the formula below
            else: # dim is 0, which is problematic
                return torch.zeros(time.shape[0], self.dim, device=device)


        embeddings = math.log(10000) / (half_dim - 1 if half_dim > 1 else 1) # Avoid division by zero if half_dim is 1
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        if self.dim % 2 == 1 and self.dim > 1: # Pad if original dim was odd and >1
            embeddings = F.pad(embeddings, (0, 1))
        elif self.dim == 1 and embeddings.shape[1] == 2: # If original dim was 1, half_dim became 1, embeddings is (B,2)
            embeddings = embeddings[:,0:1] # Take only one component
        return embeddings


class ResidualBlock(nn.Module):
    """
    A residual block with two convolutional layers, group normalization, and SiLU activation.
    Time embedding is incorporated using scale and shift (`GroupNorm(h)*(w+1)+b` style [cite: 220]).
    """
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.1, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.act1 = nn.SiLU()

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.act2 = nn.SiLU()

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels * 2)  # For scale and shift
        )

        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        out = self.norm1(self.conv1(x)) # Apply Norm before scaling/shifting, as per paper's GroupNorm(h)*(w+1)+b

        time_out = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        scale, shift = time_out.chunk(2, dim=1)
        out = out * (scale + 1) + shift # This matches GroupNorm(h)*(scale) + shift, where scale is (w+1)

        out = self.act1(out) # Activation after time conditioning

        out_res = self.act2(self.norm2(self.conv2(self.dropout(out)))) # Apply dropout before second conv

        return out_res + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """
    An attention block using nn.MultiheadAttention[cite: 218].
    """
    def __init__(self, channels: int, num_heads: int = 4, head_channels: Optional[int] = None, groups: int = 8):
        super().__init__()
        self.channels = channels
        if head_channels is None:
            # The paper uses 4 attention heads while keeping total channels same [cite: 218]
            assert channels % num_heads == 0, f"Channels ({channels}) must be divisible by num_heads ({num_heads})"
            self.head_channels = channels // num_heads
        else:
            self.head_channels = head_channels
            assert num_heads * self.head_channels == channels, "num_heads * head_channels must equal channels"

        self.norm = nn.GroupNorm(groups, channels)
        self.qkv_proj = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.attention = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # t_emb is accepted for signature consistency but not used in this standard attention block.
        B, C, H, W = x.shape
        residual = x

        x_norm = self.norm(x)
        qkv = self.qkv_proj(x_norm)
        
        qkv = qkv.view(B, 3 * C, H * W).permute(0, 2, 1) 
        q, k, v = torch.chunk(qkv, 3, dim=2)

        attn_output, _ = self.attention(q, k, v)

        attn_output = attn_output.permute(0, 2, 1).view(B, C, H, W)
        return self.out_proj(attn_output) + residual


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self,
        image_size: int,
        in_channels: int = 3,
        model_channels: int = 64,  # Base channel count C [cite: 226]
        out_channels: int = 3,     # Output image channels
        num_res_blocks: int = 2,   # Number of residual blocks per level [cite: 223, 228]
        attention_resolutions: Tuple[int, ...] = (16, 8), # Resolutions for attention [cite: 219]
        channel_mult: Sequence[int] = (1, 2, 4, 8), # Channel multipliers for UNet stages [cite: 225]
        dropout: float = 0.1,      # Dropout rate
        time_embedding_dim: Optional[int] = None, # Dimension for time embedding
        num_heads: int = 4,        # Number of attention heads [cite: 218]
        groups: int = 8,           # GroupNorm groups
        model_output_type: str = "epsilon_pred", # "epsilon_pred", "v_pred" (for learned variance)
                                                  # Or "both" if predicting epsilon and v together
    ):
        super().__init__()

        if time_embedding_dim is None:
            time_embedding_dim = model_channels * 4 # Common choice
        self.time_embedding_dim = time_embedding_dim
        self.time_embed = nn.Sequential(
            TimeEmbedding(model_channels), # Initial embedding size based on model_channels
            nn.Linear(model_channels, self.time_embedding_dim),
            nn.SiLU(),
            nn.Linear(self.time_embedding_dim, self.time_embedding_dim),
        )

        self.image_size = image_size
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.channel_mult = channel_mult
        self.attention_resolutions = attention_resolutions
        self.model_output_type = model_output_type


        self.down_blocks = nn.ModuleList()
        self.down_block_skip_channel_counts = [] 

        current_ch = model_channels # Initial channel count C
        current_resolution = image_size
        self.init_conv = nn.Conv2d(in_channels, current_ch, kernel_size=3, padding=1)

        # Downsampling Path
        for i, mult in enumerate(channel_mult):
            out_ch_for_level = model_channels * mult
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResidualBlock(current_ch, out_ch_for_level, self.time_embedding_dim, dropout, groups))
                current_ch = out_ch_for_level
            
            self.down_block_skip_channel_counts.append(current_ch) # Save channels for skip connection

            if current_resolution in attention_resolutions:
                self.down_blocks.append(AttentionBlock(current_ch, num_heads=num_heads, groups=groups))
            
            if i != len(channel_mult) - 1: # If not the last multiplier (deepest layer before bottleneck)
                self.down_blocks.append(Downsample(current_ch))
                current_resolution //= 2
        
        # Bottleneck
        self.bottleneck = nn.ModuleList([
            ResidualBlock(current_ch, current_ch, self.time_embedding_dim, dropout, groups),
            AttentionBlock(current_ch, num_heads=num_heads, groups=groups),
            ResidualBlock(current_ch, current_ch, self.time_embedding_dim, dropout, groups),
        ])
        
        # Upsampling Path
        self.up_blocks = nn.ModuleList()
        for i, mult in reversed(list(enumerate(channel_mult))):
            target_ch_for_level = model_channels * mult
            skip_channels_from_down_path = self.down_block_skip_channel_counts[i]
            in_ch_for_first_resblock = current_ch + skip_channels_from_down_path # current_ch is from previous up-level or bottleneck
            
            self.up_blocks.append(ResidualBlock(
                in_ch_for_first_resblock,
                target_ch_for_level,
                self.time_embedding_dim, dropout, groups
            ))
            current_ch_after_concat_resblock = target_ch_for_level

            for _ in range(num_res_blocks - 1):
                self.up_blocks.append(ResidualBlock(
                    current_ch_after_concat_resblock,
                    target_ch_for_level,
                    self.time_embedding_dim, dropout, groups
                ))
            
            level_resolution = image_size // (2**(len(channel_mult) - 1 - i))
            if level_resolution in attention_resolutions:
                self.up_blocks.append(AttentionBlock(target_ch_for_level, num_heads=num_heads, groups=groups))
            
            if i != 0: # If not the first multiplier in reversed list (i.e., not the highest resolution yet)
                self.up_blocks.append(Upsample(target_ch_for_level))
            
            current_ch = target_ch_for_level # This becomes input to next (finer) upsampling stage's first ResBlock

        # Final Layer
        self.final_norm = nn.GroupNorm(groups, model_channels) # Output from up_blocks should be model_channels
        self.final_act = nn.SiLU()

        # Determine output channels for the final convolution based on model_output_type
        if self.model_output_type == "epsilon_pred": # Predicts only noise
            final_conv_out_channels = out_channels
        elif self.model_output_type == "v_pred": # Predicts only variance parameter 'v'
            final_conv_out_channels = out_channels # 'v' has same C,H,W dimensions as image/noise
        elif self.model_output_type == "both": # Predicts both noise and 'v'
            final_conv_out_channels = out_channels * 2 # Concatenated: [epsilon, v]
        else:
            raise ValueError(f"Unsupported model_output_type: {self.model_output_type}")
        
        self.final_conv = nn.Conv2d(model_channels, final_conv_out_channels, kernel_size=3, padding=1)


    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(time)
        x = self.init_conv(x)

        actual_skip_tensors = []
        current_feature_map = x
        down_block_iter = iter(self.down_blocks)
        current_resolution_tracker = self.image_size # Tracks resolution for attention logic

        for level_idx in range(len(self.channel_mult)):
            for _ in range(self.num_res_blocks):
                res_block = next(down_block_iter)
                current_feature_map = res_block(current_feature_map, t_emb)
            
            actual_skip_tensors.append(current_feature_map) # Store skip after ResBlocks
            
            if current_resolution_tracker in self.attention_resolutions:
                attn_block = next(down_block_iter)
                current_feature_map = attn_block(current_feature_map, t_emb) 

            if level_idx < len(self.channel_mult) - 1:
                downsample_layer = next(down_block_iter)
                current_feature_map = downsample_layer(current_feature_map)
                current_resolution_tracker //= 2
        
        x = current_feature_map # To bottleneck

        for block in self.bottleneck:
            x = block(x, t_emb) 
        
        up_block_iter = iter(self.up_blocks)
        # current_resolution_tracker is now at its smallest (after all downsampling)
        for level_idx in reversed(range(len(self.channel_mult))):
            skip_connection = actual_skip_tensors.pop()
            
            # Ensure spatial dimensions match before concatenation
            if x.shape[-2:] != skip_connection.shape[-2:]:
                 x = F.interpolate(x, size=skip_connection.shape[-2:], mode='bilinear', align_corners=False)

            concat_res_block = next(up_block_iter) # This is the first ResBlock of the up-level
            x = torch.cat([x, skip_connection], dim=1)
            x = concat_res_block(x, t_emb)

            for _ in range(self.num_res_blocks - 1): # Subsequent ResBlocks in this up-level
                res_block = next(up_block_iter)
                x = res_block(x, t_emb)
            
            # Update current_resolution_tracker for the upsampling path before attention check
            # After the current level's ResBlocks, before potential upsampling for *next* level
            current_up_level_resolution = self.image_size // (2**(len(self.channel_mult) - 1 - level_idx))
            if current_up_level_resolution in self.attention_resolutions:
                attn_block = next(up_block_iter)
                x = attn_block(x, t_emb)

            if level_idx != 0: # If not the highest resolution level yet
                upsample_layer = next(up_block_iter)
                x = upsample_layer(x)
                # current_resolution_tracker would double here if needed for next iter's logic
        
        x = self.final_norm(x)
        x = self.final_act(x)
        model_predictions = self.final_conv(x)
        return model_predictions


# Example usage
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = 64
    img_channels = 3 # For RGB

    print("\n--- Testing UNet for 'epsilon_pred' (standard DDPM) ---")
    unet_eps = UNet(
        image_size=img_size, in_channels=img_channels, model_channels=64, out_channels=img_channels,
        num_res_blocks=2, attention_resolutions=(16, 8), channel_mult=(1, 2, 4), # 3 levels for 64->8
        model_output_type="epsilon_pred"
    ).to(device)
    dummy_img = torch.randn(2, img_channels, img_size, img_size, device=device)
    dummy_time = torch.randint(0, 1000, (2,), device=device).float()
    output_eps = unet_eps(dummy_img, dummy_time)
    print(f"Input: {dummy_img.shape}, Output (epsilon_pred): {output_eps.shape}")
    assert output_eps.shape == (2, img_channels, img_size, img_size)
    print("epsilon_pred test PASSED.")

    print("\n--- Testing UNet for 'both' (Improved DDPM: epsilon and v) ---")
    unet_both = UNet(
        image_size=img_size, in_channels=img_channels, model_channels=64, out_channels=img_channels,
        num_res_blocks=2, attention_resolutions=(16, 8), channel_mult=(1, 2, 4),
        model_output_type="both" # Key change for Improved DDPM
    ).to(device)
    output_both = unet_both(dummy_img, dummy_time)
    print(f"Input: {dummy_img.shape}, Output (both): {output_both.shape}")
    # Expected output channels = img_channels (for epsilon) + img_channels (for v)
    assert output_both.shape == (2, img_channels * 2, img_size, img_size) 
    epsilon_part, v_part = torch.chunk(output_both, 2, dim=1)
    assert epsilon_part.shape == (2, img_channels, img_size, img_size)
    assert v_part.shape == (2, img_channels, img_size, img_size)
    print("Output successfully split into epsilon and v parts.")
    print("Improved DDPM 'both' test PASSED.")

    num_params_both = sum(p.numel() for p in unet_both.parameters() if p.requires_grad)
    print(f"Number of trainable parameters in UNet (output='both'): {num_params_both:,}")