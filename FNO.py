import torch
import torch.nn as nn
import torch.nn.functional as F


class FNO_block(nn.Module):
    """One Fourier layer: spectral convolution plus a pointwise linear path."""

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes, modes)
        # rfft2 keeps only non-negative frequencies along the last axis, but both
        # signs along the first, so the low modes sit in two corners.
        self.weights_pos = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))
        self.weights_neg = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))

        self.w = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        B, C, H, W = x.shape
        m = self.modes

        if 2 * m > H or m > W // 2 + 1:
            raise ValueError(f"modes={m} is too large for a {H}x{W} grid")

        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1, device=x.device, dtype=x_ft.dtype)

        out_ft[:, :, :m, :m] = self.compl_mul2d(x_ft[:, :, :m, :m], self.weights_pos)
        out_ft[:, :, -m:, :m] = self.compl_mul2d(x_ft[:, :, -m:, :m], self.weights_neg)

        x_spectral = torch.fft.irfft2(out_ft, s=(H, W))

        return x_spectral + self.w(x)


class FNO_network(nn.Module):
    def __init__(self, in_channels, out_channels, modes, width=64, n_blocks=4, dropout=0.0, padding=8):
        super().__init__()
        self.padding = padding

        # pointwise lifting; the +2 is for the x and y coordinates
        self.input_proj = nn.Conv2d(in_channels + 2, width, 1)
        self.blocks = nn.ModuleList([
            FNO_block(width, width, modes) for _ in range(n_blocks)
        ])
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Sequential(
            nn.Conv2d(width, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, out_channels, 1))

    def get_grid(self, x):
        B, _, H, W = x.shape
        ys = torch.linspace(0, 1, H, device=x.device, dtype=x.dtype)
        xs = torch.linspace(0, 1, W, device=x.device, dtype=x.dtype)
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij"))
        return grid.expand(B, -1, -1, -1)

    def forward(self, x):
        H, W = x.shape[-2:]
        x = torch.cat([x, self.get_grid(x)], dim=1)
        x = self.input_proj(x)

        # zero padding, because the flow domain is not periodic
        x = F.pad(x, (0, self.padding, 0, self.padding))

        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.blocks) - 1:
                x = self.dropout(F.gelu(x))

        x = x[..., :H, :W]

        return self.output_proj(x)
