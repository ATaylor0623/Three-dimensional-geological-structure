"""GC-Diffusion for conditional 3D geological modeling."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


GPM_DENSITY_XYZ = (0.85, 0.85, 0.55)
DIFFUSION_STEPS = 1000
BETA_START, BETA_END = 1e-4, 0.02
SNR_GAMMA = 5.0
FFT_WEIGHT = 0.1
FFT_EPSILON = 1e-6


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


def parse_den_tuple(den_value, fallback=None):
    if den_value is None:
        den_value = fallback
    if den_value is None:
        return None
    if isinstance(den_value, (tuple, list)):
        return tuple(float(v) for v in den_value)
    values = [v.strip() for v in str(den_value).split(",") if v.strip()]
    if not values:
        return None
    return tuple(float(v) for v in values)


def _triple_value(v):
    if isinstance(v, tuple):
        return v
    if isinstance(v, list):
        return tuple(v)
    return (v, v, v)


def _same_padding(kernel_size):
    return tuple(k // 2 for k in kernel_size)


class GeoWConv3d(nn.Module):
    """
    Geological anisotropy-guided weighted 3D convolution.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        den=(0.7,),
        den_y=None,
        den_z=None,
        stride=1,
        padding=None,
        groups=1,
        dilation=1,
        bias=False,
        learnable=True,
        eps=1e-4,
    ):
        super().__init__()
        kernel_size = _triple_value(kernel_size)
        if padding is None:
            padding = _same_padding(kernel_size)

        self.kernel_size = kernel_size
        self.padding = _triple_value(padding)
        self.stride = _triple_value(stride)
        self.groups = groups
        self.dilation = _triple_value(dilation)
        self.learnable = learnable
        self.eps = eps

        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        den_x = torch.tensor(parse_den_tuple(den, fallback=(0.7,)), dtype=torch.float32)
        den_y = torch.tensor(
            parse_den_tuple(den_y, fallback=tuple(den_x.tolist())), dtype=torch.float32
        )
        den_z = torch.tensor(
            parse_den_tuple(den_z, fallback=tuple(den_x.tolist())), dtype=torch.float32
        )

        if learnable:
            self.den_x_param = nn.Parameter(self._inv_sigmoid(den_x))
            self.den_y_param = nn.Parameter(self._inv_sigmoid(den_y))
            self.den_z_param = nn.Parameter(self._inv_sigmoid(den_z))
        else:
            self.register_buffer("den_x_buffer", den_x)
            self.register_buffer("den_y_buffer", den_y)
            self.register_buffer("den_z_buffer", den_z)

    def _inv_sigmoid(self, x):
        x = x.clamp(self.eps, 1.0 - self.eps)
        return torch.log(x) - torch.log1p(-x)

    def _axis_den(self, axis):
        if self.learnable:
            return torch.sigmoid(getattr(self, f"den_{axis}_param"))
        return getattr(self, f"den_{axis}_buffer")

    def _axis_profile(self, axis, device, dtype):
        den = self._axis_den(axis).to(device=device, dtype=dtype)
        center = torch.ones(1, device=device, dtype=dtype)
        return torch.cat([den, center, torch.flip(den, dims=[0])], dim=0)

    def _phi(self, device, dtype):
        alpha_z = self._axis_profile("z", device, dtype)
        alpha_y = self._axis_profile("y", device, dtype)
        alpha_x = self._axis_profile("x", device, dtype)
        phi = torch.einsum("i,j,k->ijk", alpha_z, alpha_y, alpha_x)
        if phi.shape != self.kernel_size:
            phi = (
                F.interpolate(
                    phi.unsqueeze(0).unsqueeze(0),
                    size=self.kernel_size,
                    mode="trilinear",
                    align_corners=False,
                )
                .squeeze(0)
                .squeeze(0)
            )
        return phi / phi.max().clamp_min(1e-6)

    @torch.no_grad()
    def axis_profiles(self):
        return {
            "z": self._axis_profile("z", self.weight.device, self.weight.dtype).detach().cpu(),
            "y": self._axis_profile("y", self.weight.device, self.weight.dtype).detach().cpu(),
            "x": self._axis_profile("x", self.weight.device, self.weight.dtype).detach().cpu(),
        }

    def forward(self, x):
        Phi = self._phi(x.device, self.weight.dtype)
        return F.conv3d(
            x,
            self.weight * Phi,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
            dilation=self.dilation,
        )


def make_conv3d(
    in_ch,
    out_ch,
    kernel_size=3,
    stride=1,
    padding=None,
    bias=False,
    use_wconv=False,
    den=(0.7,),
    den_y=None,
    den_z=None,
    learnable_wconv=True,
    groups=1,
    dilation=1,
):
    kernel_size = _triple_value(kernel_size)
    padding = _same_padding(kernel_size) if padding is None else _triple_value(padding)
    use_weighted = use_wconv and all(k > 1 for k in kernel_size)
    if use_weighted:
        return GeoWConv3d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            den=den,
            den_y=den_y,
            den_z=den_z,
            stride=stride,
            padding=padding,
            groups=groups,
            dilation=dilation,
            bias=bias,
            learnable=learnable_wconv,
        )
    layer = nn.Conv3d(
        in_ch,
        out_ch,
        kernel_size,
        stride=stride,
        padding=padding,
        groups=groups,
        dilation=dilation,
        bias=bias,
    )
    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class LinearAttention3D(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv3d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv3d(hidden_dim, dim, 1), nn.GroupNorm(16, dim))

    def forward(self, x):
        b, c, d, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: t.reshape(b, self.heads, -1, d * h * w), qkv)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)

        out = out.reshape(b, -1, d, h, w)
        return self.to_out(out) + x


def _pad_crop_to(x, ref):
    _, _, D, H, W = x.shape
    _, _, Dr, Hr, Wr = ref.shape
    if (D, H, W) == (Dr, Hr, Wr):
        return x
    return F.interpolate(x, size=(Dr, Hr, Wr), mode="trilinear", align_corners=False)


def _align_like(x, ref):
    return _pad_crop_to(x, ref)


class GeoDownSample3D(nn.Module):
    def __init__(
        self, in_ch, use_wconv=False, den=(0.7,), den_y=None, den_z=None, learnable_wconv=True
    ):
        super().__init__()
        self.main = make_conv3d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
            use_wconv=use_wconv,
            den=den,
            den_y=den_y,
            den_z=den_z,
            learnable_wconv=learnable_wconv,
        )

    def forward(self, x, temb):
        return self.main(x)


class GeoUpSample3D(nn.Module):
    def __init__(
        self, in_ch, use_wconv=False, den=(0.7,), den_y=None, den_z=None, learnable_wconv=True
    ):
        super().__init__()
        self.post = make_conv3d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            use_wconv=use_wconv,
            den=den,
            den_y=den_y,
            den_z=den_z,
            learnable_wconv=learnable_wconv,
        )

    def forward(self, x, temb):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.post(x)


class GeoResBlock(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        tdim,
        dropout=0.1,
        use_wconv=False,
        den=(0.7,),
        den_y=None,
        den_z=None,
        learnable_wconv=True,
    ):
        super().__init__()
        self.norm1 = nn.GroupNorm(16, in_ch)
        self.act1 = Swish()
        self.conv1 = make_conv3d(
            in_ch,
            out_ch,
            kernel_size=3,
            padding=1,
            bias=False,
            use_wconv=use_wconv,
            den=den,
            den_y=den_y,
            den_z=den_z,
            learnable_wconv=learnable_wconv,
        )
        self.temb_proj = nn.Sequential(Swish(), nn.Linear(tdim, out_ch))
        self.norm2 = nn.GroupNorm(16, out_ch)
        self.act2 = Swish()
        self.drop = nn.Dropout(dropout)
        self.conv2 = make_conv3d(
            out_ch,
            out_ch,
            kernel_size=3,
            padding=1,
            bias=False,
            use_wconv=use_wconv,
            den=den,
            den_y=den_y,
            den_z=den_z,
            learnable_wconv=learnable_wconv,
        )
        self.short = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(self.act1(self.norm1(x)))
        h = h + self.temb_proj(temb)[:, :, None, None, None]
        h = self.conv2(self.drop(self.act2(self.norm2(h))))
        return h + self.short(x)


class UKAN3D_V5(nn.Module):
    """3D residual U-Net with a time embedding and bottleneck attention."""

    def __init__(
        self,
        in_ch=3,
        out_ch=1,
        base_ch=16,
        ch_mult=(1, 2, 4),
        num_res_blocks=2,
        dropout=0.1,
        use_wconv=True,
        den=(0.7,),
        den_y=None,
        den_z=None,
        learnable_wconv=True,
        ext_temb_dim=256,
    ):
        super().__init__()
        self.tdim = base_ch * 4
        self.ext_proj = nn.Linear(ext_temb_dim, self.tdim)

        # Input projection
        self.head = make_conv3d(
            in_ch,
            base_ch,
            kernel_size=3,
            padding=1,
            bias=False,
            use_wconv=use_wconv,
            den=den,
            den_y=den_y,
            den_z=den_z,
            learnable_wconv=learnable_wconv,
        )

        # Down Path
        self.down = nn.ModuleList()
        chs = [base_ch]
        now = base_ch
        for i, mult in enumerate(ch_mult):
            outc = base_ch * mult
            for _ in range(num_res_blocks):
                self.down.append(
                    GeoResBlock(
                        now,
                        outc,
                        self.tdim,
                        dropout,
                        use_wconv=use_wconv,
                        den=den,
                        den_y=den_y,
                        den_z=den_z,
                        learnable_wconv=learnable_wconv,
                    )
                )
                now = outc
                chs.append(now)
            if i != len(ch_mult) - 1:
                self.down.append(
                    GeoDownSample3D(
                        now,
                        use_wconv=use_wconv,
                        den=den,
                        den_y=den_y,
                        den_z=den_z,
                        learnable_wconv=learnable_wconv,
                    )
                )
                chs.append(now)

        # Bottleneck (Conv -> LinearAttention -> Conv)
        self.mid_in = nn.Sequential(nn.Conv3d(now, now, 1, bias=False), nn.GELU())
        self.mid_attn = LinearAttention3D(now, heads=4, dim_head=32)
        self.mid_out = nn.Sequential(nn.Conv3d(now, now, 1, bias=False), nn.GELU())

        # Up Path
        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            outc = base_ch * mult
            for _ in range(num_res_blocks + 1):
                self.up.append(
                    GeoResBlock(
                        chs.pop() + now,
                        outc,
                        self.tdim,
                        dropout,
                        use_wconv=use_wconv,
                        den=den,
                        den_y=den_y,
                        den_z=den_z,
                        learnable_wconv=learnable_wconv,
                    )
                )
                now = outc
            if i != 0:
                self.up.append(
                    GeoUpSample3D(
                        now,
                        use_wconv=use_wconv,
                        den=den,
                        den_y=den_y,
                        den_z=den_z,
                        learnable_wconv=learnable_wconv,
                    )
                )

        self.tail = nn.Sequential(
            nn.GroupNorm(16, now),
            Swish(),
            make_conv3d(
                now,
                out_ch,
                kernel_size=3,
                padding=1,
                bias=True,
                use_wconv=use_wconv,
                den=den,
                den_y=den_y,
                den_z=den_z,
                learnable_wconv=learnable_wconv,
            ),
        )

    def forward(self, x, t_emb):
        # Auto-padding for odd dimensions
        B, C, D0, H0, W0 = x.shape
        downs = sum(1 for m in self.down if isinstance(m, GeoDownSample3D))
        factor = 2**downs if downs > 0 else 1

        padD = (factor - D0 % factor) % factor
        padH = (factor - H0 % factor) % factor
        padW = (factor - W0 % factor) % factor

        if padD or padH or padW:
            x = F.pad(x, (0, padW, 0, padH, 0, padD), mode="replicate")

        temb = self.ext_proj(t_emb)
        h = self.head(x)
        hs = [h]

        for layer in self.down:
            h = layer(h, temb)
            hs.append(h)

        # Bottleneck with Attention
        h = self.mid_in(h)
        h = self.mid_attn(h)  # Global context mixing
        h = self.mid_out(h)

        for layer in self.up:
            if isinstance(layer, GeoResBlock):
                skip = hs.pop()
                h = _align_like(h, skip)
                h = torch.cat([h, skip], dim=1)
            h = layer(h, temb)

        out = self.tail(h)
        if padD or padH or padW:
            out = out[:, :, :D0, :H0, :W0]
        return out


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32)
            * -(math.log(10000.0) / (half - 1))
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


def coordinate_grid(shape, device):
    """Broadcast Z, Y, X coordinates in the order expected by the backbone."""
    depth, height, width = shape
    z = torch.linspace(-1, 1, depth, device=device).view(-1, 1, 1).expand(shape)
    y = torch.linspace(-1, 1, height, device=device).view(1, -1, 1).expand(shape)
    x = torch.linspace(-1, 1, width, device=device).view(1, 1, -1).expand(shape)
    return torch.stack((z, y, x), dim=0).unsqueeze(0)


class DDPM(nn.Module):
    def __init__(self, model, conditioning="manuscript"):
        super().__init__()
        if conditioning not in ("manuscript", "legacy"):
            raise ValueError("Unknown conditioning mode")
        self.model = model
        self.conditioning = conditioning
        self.T = DIFFUSION_STEPS
        betas = torch.linspace(BETA_START, BETA_END, self.T)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.t_emb = SinusoidalPosEmb(128)
        self.t_proj = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())

    def training_mask(self, x0):
        batch, _, depth, height, width = x0.shape
        if self.conditioning == "legacy":
            # One full plane with a random Z index.
            z_index = torch.randint(depth, (batch, 1, 1, 1, 1), device=x0.device)
            z = torch.arange(depth, device=x0.device).view(1, 1, -1, 1, 1)
            return (z == z_index).expand_as(x0)

        # Two intersecting sections, one fixed X index and one fixed Y index per volume.
        x_index = torch.randint(width, (batch, 1, 1, 1, 1), device=x0.device)
        y_index = torch.randint(height, (batch, 1, 1, 1, 1), device=x0.device)
        x = torch.arange(width, device=x0.device).view(1, 1, 1, 1, -1)
        y = torch.arange(height, device=x0.device).view(1, 1, 1, -1, 1)
        return ((x == x_index) | (y == y_index)).expand_as(x0)

    def condition_channels(self, observed, mask):
        fill = -1.0 if self.conditioning == "manuscript" else 0.0
        values = torch.where(mask, observed, fill)
        return torch.cat((mask.to(observed.dtype), values), dim=1)

    def predict_noise(self, xt, coords, conditions, timestep):
        model_input = torch.cat((xt, coords.expand(xt.shape[0], -1, -1, -1, -1), conditions), dim=1)
        return self.model(model_input, self.t_proj(self.t_emb(timestep)))

    def loss(self, x0, coords):
        timestep = torch.randint(self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        signal = self.sqrt_alphas_cumprod[timestep].view(-1, 1, 1, 1, 1)
        sigma = self.sqrt_one_minus_alphas_cumprod[timestep].view(-1, 1, 1, 1, 1)
        xt = signal * x0 + sigma * noise
        conditions = self.condition_channels(x0, self.training_mask(x0))
        predicted = self.predict_noise(xt, coords, conditions, timestep).float()

        snr = signal.square() / sigma.square()
        weight = snr.clamp(max=SNR_GAMMA) / snr
        error = predicted - noise
        voxel_loss = (weight * (0.5 * error.square() + 0.5 * error.abs())).mean()

        axes = (-3, -2, -1)
        log_predicted = (torch.fft.fftn(predicted, dim=axes).abs() + FFT_EPSILON).log()
        log_target = (torch.fft.fftn(noise, dim=axes).abs() + FFT_EPSILON).log()
        fft_loss = F.l1_loss(log_predicted, log_target)
        return voxel_loss + FFT_WEIGHT * fft_loss

    @torch.no_grad()
    def sample(self, observed, mask):
        """Sample from an eval model using normalized [B, 1, Z, Y, X] observations.

        The mask has the same shape as observed, with True where data are known.
        Manuscript mode uses the DDPM posterior and per-step hard projection.
        Legacy mode uses the original deterministic update and soft projection.
        """
        device = self.betas.device
        observed = observed.to(device=device, dtype=self.betas.dtype)
        mask = mask.to(device=device, dtype=torch.bool)
        if observed.ndim != 5 or observed.shape[1] != 1 or mask.shape != observed.shape:
            raise ValueError("observed and mask must have the same [B, 1, Z, Y, X] shape")
        x = torch.randn_like(observed)
        coords = coordinate_grid(observed.shape[-3:], device)
        conditions = self.condition_channels(observed, mask)
        if self.conditioning == "legacy":
            observation_noise = torch.randn_like(observed)

        for step in range(self.T - 1, -1, -1):
            timestep = torch.full((x.shape[0],), step, device=device, dtype=torch.long)
            epsilon = self.predict_noise(x, coords, conditions, timestep)
            clean = (
                (x - self.sqrt_one_minus_alphas_cumprod[step] * epsilon)
                / self.sqrt_alphas_cumprod[step]
            ).clamp(-1, 1)
            if step == 0:
                return torch.where(mask, observed, clean)

            alpha_bar = self.alphas_cumprod[step]
            previous_alpha_bar = self.alphas_cumprod[step - 1]
            if self.conditioning == "manuscript":
                beta = self.betas[step]
                mean = (
                    beta * previous_alpha_bar.sqrt() * clean
                    + self.alphas[step].sqrt() * (1.0 - previous_alpha_bar) * x
                ) / (1.0 - alpha_bar)
                variance = beta * (1.0 - previous_alpha_bar) / (1.0 - alpha_bar)
                x = torch.where(mask, observed, mean + variance.sqrt() * torch.randn_like(x))
            else:
                x = previous_alpha_bar.sqrt() * clean + (1.0 - previous_alpha_bar).sqrt() * epsilon
                noisy_obs = (
                    previous_alpha_bar.sqrt() * observed
                    + (1.0 - previous_alpha_bar).sqrt() * observation_noise
                )
                strength = (1.0 - step / (self.T - 1)) ** 2
                x = torch.where(mask, x + strength * (noisy_obs - x), x)


def build_model(base_ch=32, conditioning="manuscript"):
    """Build the full six-channel network with fixed anisotropic convolution profiles."""
    dx, dy, dz = GPM_DENSITY_XYZ
    backbone = UKAN3D_V5(
        in_ch=6,
        out_ch=1,
        base_ch=base_ch,
        ch_mult=(1, 2, 4),
        num_res_blocks=2,
        dropout=0.1,
        use_wconv=True,
        den=(dx,),
        den_y=(dy,),
        den_z=(dz,),
        learnable_wconv=False,
    )
    return DDPM(backbone, conditioning=conditioning)
