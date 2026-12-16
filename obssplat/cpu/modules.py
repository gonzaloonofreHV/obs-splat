"""Module swaps that route eager CPU inference through the native kernels of :mod:`obssplat.cpu.ops`.

:func:`use_native_modules` changes the class of matching modules in place (same parameters, same
state-dict keys); the swapped modules fall back to their PyTorch forward for other devices, dtypes
or autograd.
"""

from __future__ import annotations

import torch
from torch import nn

from obssplat.cpu import ops


class NativeGELU(nn.GELU):
    """``nn.GELU(approximate="tanh")`` through ``obssplat::gelu_tanh`` on FP32 CPU tensors."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            self.approximate == "tanh"
            and input.device.type == "cpu"
            and input.dtype == torch.float32
            and not (torch.is_grad_enabled() and input.requires_grad)
        ):
            return ops.gelu_tanh(input)
        return super().forward(input)


class BF16Conv2d(nn.Conv2d):
    """``nn.Conv2d`` (1 × 1, 3 × 3, 1 × 5 or 5 × 1, stride 1, "same" zero padding) through ``obssplat::conv2d_bf16``:
    BF16 operands, FP32 accumulation and output. The BF16 weights are packed from the parameters by
    :func:`use_bf16_convs` (not part of the state dict); other cases run the module's FP32 forward."""

    _bf16_weight: torch.Tensor | None = None

    def _native(self, input: torch.Tensor) -> bool:
        return (
            self._bf16_weight is not None
            and input.device.type == "cpu"
            and input.dtype == torch.float32
            and input.dim() == 4
            and not (torch.is_grad_enabled() and (input.requires_grad or self.weight.requires_grad))
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.fused(input)

    def fused(
        self,
        input: torch.Tensor,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        relu: bool = False,
        act: int | None = None,
    ) -> torch.Tensor:
        """``residual + act(conv(input) · scale + shift)`` (``scale``, ``shift``: ``[N, C_out]`` per image;
        act: ReLU if ``relu``, or one of ``ops.ACT_*``), the epilogue applied in the GEMM's store."""
        if act is None:
            act = ops.ACT_RELU if relu else ops.ACT_NONE
        if self._native(input) and not (act == ops.ACT_TANH and residual is not None):
            kh, kw = self.kernel_size
            return ops.conv2d_bf16(
                input, self._bf16_weight, self.bias, kh, kw, self.out_channels, scale, shift, residual, act
            )
        out = super().forward(input)
        if scale is not None:
            out = out * scale[:, :, None, None] + shift[:, :, None, None]
        if act == ops.ACT_RELU:
            out = torch.relu(out)
        elif act == ops.ACT_LEAKY_RELU:
            out = torch.nn.functional.leaky_relu(out, 0.1)
        elif act == ops.ACT_TANH:
            out = torch.tanh(out)
        elif act == ops.ACT_GELU_TANH:
            out = torch.nn.functional.gelu(out, approximate="tanh")
        return out if residual is None else residual + out


def bf16_conv_supported(conv: nn.Conv2d) -> bool:
    k = tuple(conv.kernel_size)
    return (
        k in ops.CONV_BF16_KERNELS
        and conv.stride == (1, 1)
        and conv.dilation == (1, 1)
        and conv.groups == 1
        and tuple(conv.padding) == (k[0] // 2, k[1] // 2)
        and conv.padding_mode == "zeros"
        and conv.in_channels % 4 == 0
        and conv.out_channels % 2 == 0
    )


def _chain_3x3(c1: BF16Conv2d, c2: nn.Conv2d, x: torch.Tensor, act2: int = ops.ACT_RELU) -> torch.Tensor:
    """``act2(c2(relu(c1(x))))`` for BF16 convolutions with a 3 x 3 ``c2``: ``c1`` stores its result directly as ``c2``'s
    BF16 padded input (the values of ``c2``'s own padding pass: no FP32 intermediate), the same values as
    ``c2.fused(c1.fused(x, relu=True), act=act2)``."""
    if (
        type(c2) is BF16Conv2d
        and c2._native(x)
        and c1._native(x)
        and tuple(c2.kernel_size) == (3, 3)
        and c1.out_channels % 4 == 0
        and c1.out_channels == c2.in_channels
    ):
        kh, kw = c1.kernel_size
        xp = ops.conv2d_bf16_multi_to_padded(
            [x], c1._bf16_weight, c1.bias, kh, kw, c1.out_channels, ops.ACT_RELU
        )
        return ops.conv2d_bf16_padded(xp, x.shape[-1], c2._bf16_weight, c2.bias, c2.out_channels, act=act2)
    return c2.fused(c1.fused(x, relu=True), act=act2)


class NativeSepConvGRU:
    """RAFT's separable ConvGRU (torchvision ``RecurrentBlock``: 1 × 5 then 5 × 1 ConvGRU on ``[h, context,
    motion]``) on BF16 convolutions (FP32 accumulation, as :class:`BF16Conv2d`), with

    - the context's share of every convolution (and its bias) computed once per flow call
      (:meth:`context_terms`; the context is the same at every iteration) and added in the store;
    - convz and convr (same input) as one convolution with both output blocks.

    The same function as the block up to FP32 summation order. Weights derived from the parameters only.

    ``native_gates`` (set by :func:`use_native_raft_gru`): the gates' arithmetic in two native passes per ConvGRU
    (``obssplat::gru_gates``, ``obssplat::gru_update``) instead of seven tensor operations; the same function up to
    the rounding of exp / tanh."""

    native_gates = False

    def __init__(self, block: nn.Module, context_channels: int):
        hidden = block.hidden_size
        self.hidden = hidden
        self.grus = []
        for g in (block.convgru1, block.convgru2):

            def split(conv):
                w = conv.weight.detach().float()
                hm = torch.cat([w[:, :hidden], w[:, hidden + context_channels :]], 1)
                return hm, w[:, hidden : hidden + context_channels], conv.bias.detach().float()

            (zh, zc, zb), (rh, rc, rb), (qh, qc, qb) = split(g.convz), split(g.convr), split(g.convq)
            self.grus.append(
                {
                    "k": tuple(g.convz.kernel_size),
                    "zr": ops.pack_conv_bf16(torch.cat([zh, rh])),
                    "zr_ctx": ops.pack_conv_bf16(torch.cat([zc, rc])),
                    "zr_bias": torch.cat([zb, rb]),
                    "q": ops.pack_conv_bf16(qh),
                    "q_ctx": ops.pack_conv_bf16(qc),
                    "q_bias": qb,
                }
            )

    def context_terms(self, context: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per ConvGRU: the context's share (+ bias) of convz|convr and of convq."""
        n = self.hidden
        return [
            (
                ops.conv2d_bf16(context, g["zr_ctx"], g["zr_bias"], *g["k"], 2 * n),
                ops.conv2d_bf16(context, g["q_ctx"], g["q_bias"], *g["k"], n),
            )
            for g in self.grus
        ]

    def __call__(self, h: torch.Tensor, motion: torch.Tensor | list[torch.Tensor], terms) -> torch.Tensor:
        """``motion``: the motion features, or their parts along the channels (not concatenated: the convolutions
        gather them). The gates' arithmetic of the block, in place on the fresh convolution outputs."""
        n = self.hidden
        parts = list(motion) if isinstance(motion, (list, tuple)) else [motion]
        if self.native_gates and n % 16 == 0:
            for g, (zr_ctx, q_ctx) in zip(self.grus, terms, strict=True):
                zr = ops.conv2d_bf16_multi([h, *parts], g["zr"], None, *g["k"], 2 * n, residual=zr_ctx)
                z, rh = ops.gru_gates(zr, h)
                q = ops.conv2d_bf16_multi([rh, *parts], g["q"], None, *g["k"], n, residual=q_ctx)
                h = ops.gru_update(q, z, h)
            return h
        for g, (zr_ctx, q_ctx) in zip(self.grus, terms, strict=True):
            zr = ops.conv2d_bf16_multi([h, *parts], g["zr"], None, *g["k"], 2 * n, residual=zr_ctx).sigmoid_()
            z, r = zr[:, :n], zr[:, n:]
            q = ops.conv2d_bf16_multi([r * h, *parts], g["q"], None, *g["k"], n, residual=q_ctx)
            # (1 − z) · h + z · tanh(q)
            h = torch.rsub(z, 1).mul_(h).add_(q.tanh_().mul_(z))
        return h

    @staticmethod
    def motion_parts(encoder: nn.Module, flow: torch.Tensor, corr: torch.Tensor) -> list[torch.Tensor] | None:
        """torchvision's RAFT ``MotionEncoder`` on ``flow``, ``corr`` as the parts [encoded, flow] of its output (the
        concatenation left to the consuming convolutions), with the ReLUs in the BF16 convolutions' stores, the
        concatenation of the two branches gathered by the last convolution, and the 7 × 7 flow convolution in one
        batched call; or None if the encoder's layers are not those."""
        try:
            layers = [
                encoder.convcorr1,
                encoder.convcorr2,
                encoder.convflow1,
                encoder.convflow2,
                encoder.conv,
            ]
        except AttributeError:
            return None
        convs = []
        for layer in layers:
            if not (
                isinstance(layer, nn.Sequential)
                and len(layer) == 2
                and isinstance(layer[0], nn.Conv2d)
                and type(layer[1]) is nn.ReLU
            ):
                return None
            convs.append(layer[0])
        c1, c2, f1, f2, cv = convs
        if not all(type(c) is BF16Conv2d and c._native(corr) for c in (c1, c2, f2, cv)):
            return None
        corr = _chain_3x3(c1, c2, corr)
        fl = f1.direct(flow, ops.ACT_RELU) if hasattr(f1, "direct") else None
        if fl is None:
            fl = torch.relu(torch.nn.functional.conv2d(flow, f1.weight, f1.bias, f1.stride, f1.padding))
        fl = f2.fused(fl, relu=True)
        out = ops.conv2d_bf16_multi(
            [corr, fl], cv._bf16_weight, cv.bias, *cv.kernel_size, cv.out_channels, act=ops.ACT_RELU
        )
        return [out, flow]

    @staticmethod
    def flow_head(head: nn.Module, h: torch.Tensor) -> torch.Tensor:
        """torchvision's RAFT ``FlowHead`` with its ReLU in the first BF16 convolution's store."""
        conv1, conv2 = head.conv1, head.conv2
        if type(conv1) is BF16Conv2d and conv1._native(h):
            return _chain_3x3(conv1, conv2, h, act2=ops.ACT_NONE)
        return head(h)


def use_native_raft_gru(raft: nn.Module, native_gates: bool = False) -> None:
    """Attaches a :class:`NativeSepConvGRU` to RAFT's update block (``native_gru``), used by the flow model's
    CPU inference loop; ``native_gates``: its gates in the native passes."""
    block = raft.update_block.recurrent_block
    g = block.convgru1
    motion = raft.update_block.motion_encoder.out_channels
    context = g.convz.in_channels - block.hidden_size - motion
    convs = [c for gru in (block.convgru1, block.convgru2) for c in (gru.convz, gru.convr, gru.convq)]
    if context > 0 and context % 4 == 0 and all(tuple(c.kernel_size) in ops.CONV_BF16_KERNELS for c in convs):
        raft.update_block.native_gru = NativeSepConvGRU(block, context)
        raft.update_block.native_gru.native_gates = native_gates


def use_native_fp32_convs(module: nn.Module) -> None:
    """Packs the weights of the 3 × 3 stride-1 "same" :class:`~obssplat.runtime.cpu_conv.CPUConv2d` layers of
    ``module`` for ``obssplat::conv2d_f32`` (FP32 direct convolution; derived from the parameters only, repeat
    after changing the weights). 1 × 1 layers keep ATen's GEMM, which is as fast for them."""
    from obssplat.runtime.cpu_conv import CPUConv2d

    for conv in module.modules():
        # few input channels (RAFT's 7 x 7 stems and flow convolution): the direct FP32 convolution
        if (
            type(conv) is CPUConv2d
            and conv.padding_mode == "zeros"
            and isinstance(conv.padding, tuple)
            and ops.conv2d_direct_supported(
                conv.in_channels, conv.out_channels, conv.stride, conv.groups, conv.dilation
            )
        ):
            conv._direct = True
            continue
        if (
            type(conv) is CPUConv2d
            and tuple(conv.kernel_size) == (3, 3)
            and conv.stride == (1, 1)
            and conv.dilation == (1, 1)
            and conv.groups == 1
            and conv.padding == (1, 1)
            and conv.padding_mode == "zeros"
        ):
            conv._f32_weight = ops.pack_conv_f32(conv.weight)


def use_bf16_convs(module: nn.Module) -> None:
    """Switches the supported ``nn.Conv2d`` layers of ``module`` to :class:`BF16Conv2d` and packs their
    weights (derived from the parameters only; repeat after changing the weights)."""
    for conv in module.modules():
        if isinstance(conv, nn.Conv2d) and bf16_conv_supported(conv):
            conv.__class__ = BF16Conv2d
            conv._bf16_weight = ops.pack_conv_bf16(conv.weight)


class BF16Linear(nn.Linear):
    """``nn.Linear`` through ``obssplat::linear_bf16``: BF16 operands, FP32 accumulation and output. The
    BF16 weights are packed from the parameters by :func:`use_bf16_linears` (not part of the state
    dict); other cases run the module's FP32 forward."""

    _bf16_weight: torch.Tensor | None = None

    def _native(self, input: torch.Tensor, bf16_ok: bool = False) -> bool:
        return (
            self._bf16_weight is not None
            and input.device.type == "cpu"
            and (input.dtype == torch.float32 or (bf16_ok and input.dtype == torch.bfloat16))
            and input.numel() > 0
            and not (torch.is_grad_enabled() and (input.requires_grad or self.weight.requires_grad))
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.fused(input)

    def fused(
        self,
        input: torch.Tensor,
        residual: torch.Tensor | None = None,
        gelu: bool = False,
        norm: nn.LayerNorm | None = None,
        bf16_out: bool = False,
    ) -> torch.Tensor:
        """``residual + act(linear(norm(input)))`` (act: tanh-GELU if ``gelu``; ``norm`` an optional LayerNorm
        over the features): the norm in the input's BF16 conversion, the activation and the residual in
        the GEMM's store. A BF16 ``input`` is the operand as is; ``bf16_out`` (no act / residual) returns the
        result rounded to BF16, for consumers that round their operands to BF16 anyway."""
        fusable_norm = norm is None or (
            type(norm) is nn.LayerNorm
            and norm.normalized_shape == (self.in_features,)
            and norm.elementwise_affine
            and norm.weight.dtype == torch.float32
            and input.dtype == torch.float32
        )
        if (
            self._native(input, bf16_ok=True)
            and fusable_norm
            and (residual is None or residual.dtype == torch.float32)
            and not (bf16_out and (gelu or residual is not None))
        ):
            res = None if residual is None else residual.reshape(-1, self.out_features)
            act = ops.ACT_GELU_TANH if gelu else ops.ACT_NONE
            ln_w, ln_b, eps = (None, None, 1e-5) if norm is None else (norm.weight, norm.bias, norm.eps)
            out = ops.linear_bf16(
                input.reshape(-1, self.in_features), self._bf16_weight, self.bias, self.out_features, res, act,
                ln_w, ln_b, eps, bf16_out,
            )  # fmt: skip
            return out.view(*input.shape[:-1], self.out_features)
        input = input.float()
        if norm is not None:
            input = norm(input)
        out = super().forward(input)
        if gelu:
            out = torch.nn.functional.gelu(out, approximate="tanh")
        out = out if residual is None else residual + out
        return out.to(torch.bfloat16) if bf16_out else out


def mlp_native(
    fc1: nn.Linear, fc2: nn.Linear, x: torch.Tensor, residual: torch.Tensor | None, norm: nn.Module | None
) -> torch.Tensor | None:
    """``residual + fc2(gelu_tanh(fc1(norm(x))))`` through ``obssplat::mlp_bf16`` when both layers are
    :class:`BF16Linear` on CPU inference (and ``norm`` a fusable LayerNorm), else None."""
    if not (isinstance(fc1, BF16Linear) and isinstance(fc2, BF16Linear) and fc1._native(x)):
        return None
    if residual is not None and (residual.dtype != torch.float32 or residual.shape[-1] != fc2.out_features):
        return None
    if norm is not None and not (
        type(norm) is nn.LayerNorm
        and norm.normalized_shape == (fc1.in_features,)
        and norm.elementwise_affine
        and norm.weight.dtype == torch.float32
    ):
        return None
    ln_w, ln_b, eps = (None, None, 1e-5) if norm is None else (norm.weight, norm.bias, norm.eps)
    res = None if residual is None else residual.reshape(-1, fc2.out_features)
    out = ops.mlp_bf16(
        x.reshape(-1, fc1.in_features), ln_w, ln_b, eps, fc1._bf16_weight, fc1.bias, fc1.out_features,
        fc2._bf16_weight, fc2.bias, fc2.out_features, res,
    )  # fmt: skip
    return out.view(*x.shape[:-1], fc2.out_features)


def use_bf16_linears(module: nn.Module) -> None:
    """Switches the ``nn.Linear`` layers of ``module`` (in and out features multiples of 8) to
    :class:`BF16Linear` and packs their weights (derived from the parameters only)."""
    for lin in module.modules():
        if type(lin) is nn.Linear and lin.in_features % 8 == 0 and lin.out_features % 8 == 0:
            lin.__class__ = BF16Linear
            lin._bf16_weight = ops.pack_linear_bf16(lin.weight)


def use_bf16_conv_in(stage: nn.Module, dim: int) -> None:
    """BF16 packings of an ``RSTBWithInputConv``'s 3 × 3 input conv for its channel ranges: all input
    channels, and the split of ``RVRT.propagate``'s batched mode (all but the last ``dim`` channels;
    the last ``dim``). Ranges whose width is not a multiple of 4 stay FP32."""
    conv = stage.conv
    c_in = conv.in_channels
    if not (conv.kernel_size == (3, 3) and conv.padding == (1, 1) and conv.stride == (1, 1)):
        return
    if conv.groups != 1 or conv.dilation != (1, 1) or conv.out_channels % 8:
        return
    packs = {}
    for first, width in ((0, c_in), (0, c_in - dim), (c_in - dim, dim)):
        if first >= 0 and width > 0 and first + width <= c_in and width % 4 == 0:
            packs[(first, width)] = ops.pack_conv_bf16(conv.weight[:, first : first + width])
    stage.bf16_conv_in = packs or None


def use_x86_motion(head: nn.Module) -> None:
    """Pack just the shared hidden motion trunk, not its FP32 output convolutions."""
    layers = list(head.trunk)
    convs = layers[::2]
    if (
        convs
        and len(layers) == 2 * len(convs)
        and all(type(a) is nn.LeakyReLU and a.negative_slope == 0.1 for a in layers[1::2])
        and all(
            type(c) is nn.Conv2d
            and bf16_conv_supported(c)
            and c.kernel_size == (3, 3)
            and c.out_channels % 32 == 0
            for c in convs
        )
    ):
        head.x86_trunk = tuple(ops.pack_winograd_bf16(c.weight) for c in convs)


def use_x86_offsets(gda: nn.Module) -> None:
    """Pack the pointwise input/output and 3x3 hidden layers of the offset network."""
    layers = list(gda.conv_offset)
    convs = layers[::2]
    if not (
        len(layers) == 11
        and all(type(a) is nn.LeakyReLU and a.negative_slope == 0.1 for a in layers[1::2])
        and all(type(c) is nn.Conv2d and bf16_conv_supported(c) and c.out_channels % 32 == 0 for c in convs)
        and convs[0].kernel_size == convs[-1].kernel_size == (1, 1)
        and all(c.kernel_size == (3, 3) for c in convs[1:-1])
    ):
        return
    gda.x86_offsets = tuple(
        ops.pack_conv_bf16(c.weight) if c.kernel_size == (1, 1) else ops.pack_winograd_bf16(c.weight)
        for c in convs
    )
    gda.native_bf16_warped = True


def use_x86_winograd_inputs(rvrt: nn.Module) -> None:
    """Pack the fixed and recurrent channel ranges used by batched CPU
    propagation, and the single full-width reconstruction convolution."""
    dim = rvrt.cfg.dim
    if dim % 32:
        return
    for stage in (*rvrt.backbone.values(), rvrt.reconstruction):
        conv = stage.conv
        if conv.kernel_size != (3, 3) or conv.groups != 1 or conv.padding != (1, 1):
            continue
        if stage is rvrt.reconstruction:
            ranges = [(0, conv.in_channels)]
        else:
            split = conv.in_channels - dim
            ranges = [(0, split), (split, dim)]
        stage.wino_conv_in = {
            (first, width): ops.pack_winograd_bf16(conv.weight[:, first : first + width])
            for first, width in ranges
            if width > 0 and width % 16 == 0
        }
    rvrt.x86_clip_inputs = True


def use_winograd_conv_in(stage: nn.Module) -> None:
    """Winograd F(2x2, 3x3) packings (:func:`obssplat.cpu.ops.pack_winograd_bf16`; derived from the parameters only) of
    an ``RSTBWithInputConv``'s input conv for the channel ranges of :func:`use_bf16_conv_in` whose width is a multiple of
    8: its CPU inference then runs :func:`obssplat.cpu.ops.winograd_conv3x3_multi` on those ranges."""
    if not stage.bf16_conv_in:
        return
    conv = stage.conv
    packs = {}
    for first, width in stage.bf16_conv_in:
        if width % 8 == 0:
            packs[(first, width)] = ops.pack_winograd_bf16(conv.weight[:, first : first + width])
    stage.wino_conv_in = packs or None


def _split_projection(lin: nn.Linear, c: int, encoding: torch.Tensor):
    """(callable y [M, c] → y · W[:, :c]ᵀ, constants [taps, C] = encoding · W[:, c:]ᵀ + b) of a linear layer on
    ``[y, encoding]``, in the layer's precision (BF16 operands for :class:`BF16Linear`)."""
    w_y, w_e = lin.weight.detach()[:, :c], lin.weight.detach()[:, c:]
    bias = lin.bias.detach() if lin.bias is not None else None
    if isinstance(lin, BF16Linear):
        packed = ops.pack_linear_bf16(w_y)
        out_features = lin.out_features

        def project(y: torch.Tensor, bf16_out: bool = False) -> torch.Tensor:
            return ops.linear_bf16(y, packed, None, out_features, out_bf16=bf16_out)

        const = torch.nn.functional.linear(
            encoding.to(torch.bfloat16).float(), w_e.to(torch.bfloat16).float(), bias
        )
        return project, const
    w_y = w_y.contiguous()

    def project_fp32(y: torch.Tensor, bf16_out: bool = False) -> torch.Tensor:
        out = torch.nn.functional.linear(y, w_y)
        return out.to(torch.bfloat16) if bf16_out else out

    return project_fp32, torch.nn.functional.linear(encoding, w_e, bias)


def use_native_implicit_warp(model: nn.Module, bf16_kv: bool = False) -> None:
    """Sets up the split-projection CPU path of every ``ImplicitWarp`` in ``model`` (call after
    :func:`use_bf16_linears`, whose precision it follows); ``bf16_kv``: the source keys / values handed to the attention
    in BF16 (as under BF16 autocast; BF16 projections only)."""
    from obssplat.models.encoders.iart_align import ImplicitWarp, sine_dim_t

    for module in model.modules():
        if (
            isinstance(module, ImplicitWarp)
            and module.dim % module.heads == 0
            and (module.dim // module.heads) % 4 == 0
        ):
            enc = module.patch_encoding.float()
            k, kc = _split_projection(module.k, module.dim, enc)
            v, vc = _split_projection(module.v, module.dim, enc)
            feats = module.pe_dim // 2
            # the fractional positions' encoding by obssplat::iart_frac_encoding (F a multiple of 4)
            dim_t = sine_dim_t(feats) if feats % 4 == 0 and feats <= 64 else None
            module.native = {
                "k": k, "v": v, "kc": kc.contiguous(), "vc": vc.contiguous(), "dim_t": dim_t,
                # BF16 projections (k / v BF16 layers): ky / vy may be handed to the attention in BF16
                "bf16_kv": bf16_kv and isinstance(module.k, BF16Linear) and isinstance(module.v, BF16Linear),
            }  # fmt: skip


def use_native_fusion(model: nn.Module) -> None:
    """Packs the 1 × 1 MLP of every ``SetFusion`` of ``model`` (coverage tokens, scale 4, LeakyReLU 0.1, biases)
    for ``obssplat::set_fusion`` (``SetFusion.native``; derived from the parameters only, not in the state dict)."""
    from obssplat.models.fusion import SetFusion

    for fusion in model.modules():
        if not (isinstance(fusion, SetFusion) and fusion.coverage and fusion.scale == 4):
            continue
        conv0, act, conv1 = fusion.embed
        convs = (conv0, conv1, fusion.logits)
        if not (
            all(
                isinstance(c, nn.Conv2d)
                and tuple(c.kernel_size) == (1, 1)
                and c.stride == (1, 1)
                and c.groups == 1
                and c.bias is not None
                for c in convs
            )
            and type(act) is nn.LeakyReLU
            and act.negative_slope == 0.1
            and fusion.logits.out_channels == 1 + fusion.scale**2
            and conv0.out_channels % 4 == 0
        ):
            continue
        fusion.native = ops.pack_set_fusion(
            conv0.weight, conv0.bias, conv1.weight, conv1.bias, fusion.logits.weight, fusion.logits.bias
        )


def use_native_modules(model: nn.Module) -> None:
    """Switches ``model``'s tanh-approximation ``nn.GELU`` modules (exact type) to :class:`NativeGELU`."""
    for module in model.modules():
        if type(module) is nn.GELU and module.approximate == "tanh":
            module.__class__ = NativeGELU


def caching_allocator_cap() -> int:
    """How many bytes of freed tensor blocks :func:`use_caching_allocator` keeps by default: 32 GiB, at most an
    eighth of the physical memory."""
    import os

    try:
        physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        physical = 0
    return min(32 << 30, physical // 8) if physical > 0 else 4 << 30


def use_caching_allocator(cap_bytes: int | None = None) -> list[int]:
    """Makes the extension's caching allocator PyTorch's CPU allocator (process-wide, idempotent): freed tensor
    blocks of 1 MiB or more (up to ``cap_bytes`` in all) are handed to later allocations of their size class
    instead of being unmapped, so the large tensors of each run do not page-fault fresh memory in again. Memory is
    reused, never contents (allocations are uninitialised, as ``torch.empty``). Returns ``[cached bytes, blocks,
    cap]``."""
    return ops.ext.load().install_caching_allocator(
        caching_allocator_cap() if cap_bytes is None else cap_bytes
    )


def _swin_stage_params(stage, *, packed=True) -> list[torch.Tensor] | None:
    """Collect the supported STG pairs in native order, or unpacked for the reference."""
    ni, no = stage.norm_in, stage.norm_out
    params = [ni.weight, ni.bias, no.weight, no.bias]
    window = stage.blocks[0].group.window
    if window not in ((1, 8, 8), (2, 8, 8)) or no.eps != ni.eps:
        return None
    for block in stage.blocks:
        group, linear = block.group, block.linear
        if not (
            len(group.blocks) == 2
            and group.window == window
            and isinstance(linear, BF16Linear)
            and linear.in_features == linear.out_features == 128
            and linear.bias is not None
        ):
            return None
        for layer in group.blocks:
            attn, mlp = layer.attn, layer.mlp
            if not (
                layer.x86_weights is not None
                and attn.native_bias is not None
                and attn.heads == 4
                and mlp.fc1.out_features == 256
                and isinstance(mlp.act, nn.GELU)
                and mlp.act.approximate == "tanh"
                and layer.norm1.eps == layer.norm2.eps == ni.eps
            ):
                return None
            params.extend((layer.norm1.weight, layer.norm1.bias, layer.norm2.weight, layer.norm2.bias))
            for index, op in enumerate((attn.qkv, attn.proj, mlp.fc1, mlp.fc2)):
                if op.bias is None:
                    return None
                params.extend((layer.x86_weights[index] if packed else op.weight, op.bias))
            params.append(attn.native_bias)
        params.extend((linear._bf16_weight if packed else linear.weight, linear.bias))
    return params


def use_x86_stl(model: nn.Module) -> None:
    """Pack just the Swin layers for x86. Leave the ordinary SDPA path intact for other shapes."""
    from obssplat.models.encoders.rvrt.layers import RSTB, STL, RSTBWithInputConv

    use_native_window_bias(model)
    for layer in model.modules():
        if isinstance(layer, RSTB) and layer.linear.out_features % 32 == 0:
            use_bf16_linears(layer.linear)
        if not isinstance(layer, STL):
            continue
        a, m = layer.attn, layer.mlp
        if a.qkv.in_features != 32 * a.heads or m.fc1.out_features % 32:
            continue
        layer.x86_weights = tuple(ops.pack_linear_bf16(l.weight) for l in (a.qkv, a.proj, m.fc1, m.fc2))
    for stage in model.modules():
        if isinstance(stage, RSTBWithInputConv) and len(stage.blocks):
            stage.x86_stage_params = _swin_stage_params(stage)
            last = stage.blocks[-1].linear
            stage.x86_project_norm = (
                isinstance(last, BF16Linear) and last.in_features == last.out_features == 128
            )


def use_native_window_bias(model: nn.Module) -> None:
    """Packs every per-head relative-position bias of ``model``'s window attentions for the full window,
    ``[heads, N, N]`` FP32 contiguous (derived from the parameters only; repeat after changing the weights)."""
    from obssplat.models.encoders.rvrt.layers import WindowAttention

    for attn in model.modules():
        if isinstance(attn, WindowAttention) and attn.relpos == "per_head":
            n = attn.relative_position_index.shape[0]
            attn.native_bias = attn.bias(n).detach().float().contiguous()


def use_bf16_scale_head(head: nn.Module | None) -> None:
    """The learned scale head in BF16 with FP32 accumulation, as under BF16 autocast: its projection (a 1 × 1
    :class:`BF16Conv2d`) and its 64 → 64 hidden linear (packed for ``obssplat::scale_head_mlp_bf16``); derived from
    the parameters only (repeat after changing the weights). The position terms and output layer stay FP32."""
    if head is None:
        return
    use_bf16_convs(head.proj)
    hidden = head.mlp[1]
    if hidden.in_features == 64 and hidden.out_features == 64:
        head.bf16_w1 = ops.pack_linear_bf16(hidden.weight)


def use_winograd_decoder(decoder: nn.Module) -> None:
    """Packs the Winograd F(2x2, 3x3) weights (:func:`obssplat.cpu.ops.pack_winograd_bf16`; derived from the parameters
    only, not in the state dict) of the 3 x 3 convolutions of the decoder's FiLM residual blocks: their CPU inference then
    runs :func:`obssplat.cpu.ops.winograd_conv3x3`."""
    from obssplat.models.decoders.s2d import FiLMResBlock

    for block in decoder.modules():
        if not isinstance(block, FiLMResBlock):
            continue
        convs = (block.conv1, block.conv2)
        if all(
            tuple(c.kernel_size) == (3, 3)
            and c.stride == (1, 1)
            and tuple(c.padding) == (1, 1)
            and c.groups == 1
            and c.in_channels % 8 == 0
            and c.out_channels % 8 == 0
            for c in convs
        ):
            for c in convs:
                c._wino_weight = ops.pack_winograd_bf16(c.weight)
