# UFM static RoPE, information-sharing and graph helpers.
import torch
import torch.nn as nn

class _StaticRoPE2D(nn.Module):
    """Precomputed constant 2D RoPE tables for fixed (H_p, W_p) two-view token sequences."""

    def __init__(self, head_dim: int, h_p: int, w_p: int, base: float = 100.0):
        super().__init__()
        half_d = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half_d, 2, dtype=torch.float32) / float(half_d)))
        ys = torch.arange(h_p, dtype=torch.float32).unsqueeze(1).expand(h_p, w_p).reshape(-1)
        xs = torch.arange(w_p, dtype=torch.float32).unsqueeze(0).expand(h_p, w_p).reshape(-1)
        ys2 = torch.cat([ys, ys], dim=0)
        xs2 = torch.cat([xs, xs], dim=0)
        fy = torch.einsum("i,j->ij", ys2, inv_freq)
        fx = torch.einsum("i,j->ij", xs2, inv_freq)
        fy = torch.cat([fy, fy], dim=-1)[None, None, :, :]
        fx = torch.cat([fx, fx], dim=-1)[None, None, :, :]
        self.register_buffer("cos_y", fy.cos().contiguous(), persistent=False)
        self.register_buffer("sin_y", fy.sin().contiguous(), persistent=False)
        self.register_buffer("cos_x", fx.cos().contiguous(), persistent=False)
        self.register_buffer("sin_x", fx.sin().contiguous(), persistent=False)

    @staticmethod
    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return torch.cat((-x[..., d:], x[..., :d]), dim=-1)

    def forward(self, tokens: torch.Tensor, positions=None) -> torch.Tensor:
        del positions
        y, x = tokens.chunk(2, dim=-1)
        cy = self.cos_y.to(dtype=tokens.dtype)
        sy = self.sin_y.to(dtype=tokens.dtype)
        cx = self.cos_x.to(dtype=tokens.dtype)
        sx = self.sin_x.to(dtype=tokens.dtype)
        y_out = y * cy + self._rot_half(y) * sy
        x_out = x * cx + self._rot_half(x) * sx
        return torch.cat((y_out, x_out), dim=-1)


class _InfoSharingOutputs(nn.Module):
    def _split_view0(self, x: torch.Tensor, apply_norm: bool) -> torch.Tensor:
        B = x.shape[0]
        v0 = x[:, : self.tokens_per_view, :]
        if apply_norm:
            v0 = self.norm(v0)
        return v0.transpose(1, 2).reshape(B, self.dim, self.h_p, self.w_p).contiguous()

    def _split_both(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        xn = self.norm(x)
        v0 = xn[:, : self.tokens_per_view, :].transpose(1, 2).reshape(B, self.dim, self.h_p, self.w_p).contiguous()
        v1 = xn[:, self.tokens_per_view :, :].transpose(1, 2).reshape(B, self.dim, self.h_p, self.w_p).contiguous()
        return v0, v1


class _InfoSharingTraceWrapper(_InfoSharingOutputs):
    """Fast BF16 FlashAttention-2 MultiViewTransformer with precomputed StaticRoPE2D and 4-output projection."""

    def __init__(self, info_sharing: nn.Module, h_p: int, w_p: int):
        super().__init__()
        head_dim = int(info_sharing.dim) // int(info_sharing.num_heads)
        static_rope = (
            _StaticRoPE2D(head_dim, h_p, w_p).to(device=next(info_sharing.parameters()).device)
            if info_sharing.custom_positional_encoding is not None
            else None
        )
        for blk in info_sharing.self_attention_blocks:
            blk.attn.fused_attn = True
            if static_rope is not None:
                blk.attn.custom_positional_encoding = static_rope
        self.proj_embed = info_sharing.proj_embed
        self.blocks = info_sharing.self_attention_blocks
        self.norm = info_sharing.norm
        self.norm_intermediate = bool(getattr(info_sharing, "norm_intermediate", True))
        self.dim = int(info_sharing.dim)
        self.h_p = int(h_p)
        self.w_p = int(w_p)
        self.tokens_per_view = self.h_p * self.w_p

        raw_idx = getattr(info_sharing, "indices", [3, 7])
        n_blocks = len(self.blocks)
        self.inter_indices = list(range(n_blocks - raw_idx, n_blocks)) if isinstance(raw_idx, int) else list(raw_idx)

        dev = next(info_sharing.parameters()).device
        dt = next(info_sharing.parameters()).dtype
        if info_sharing.distinguish_ref_and_non_ref_views:
            self.ref_pe = info_sharing.view_pos_table[0].detach().clone().to(device=dev, dtype=dt).reshape(1, 1, self.dim)
            self.non_ref_pe = (
                info_sharing.view_pos_table[1].detach().clone().to(device=dev, dtype=dt).reshape(1, 1, self.dim)
                if info_sharing.use_pe_for_non_reference_views
                else None
            )
        else:
            self.ref_pe = None
            self.non_ref_pe = None

    def forward(self, fl_a: torch.Tensor, fl_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast("cuda", torch.bfloat16):
            ta = self.proj_embed(fl_a.flatten(2).transpose(1, 2))
            tb = self.proj_embed(fl_b.flatten(2).transpose(1, 2))
            if self.ref_pe is not None:
                ta = ta + self.ref_pe
            if self.non_ref_pe is not None:
                tb = tb + self.non_ref_pe
            x = torch.cat([ta, tb], dim=1)
            inter0 = None
            inter1 = None
            for idx, blk in enumerate(self.blocks):
                x = blk(x, x)
                if idx == self.inter_indices[0]:
                    inter0 = self._split_view0(x, self.norm_intermediate)
                elif len(self.inter_indices) > 1 and idx == self.inter_indices[1]:
                    inter1 = self._split_view0(x, self.norm_intermediate)
            fin_a, fin_b = self._split_both(x)
        return inter0, inter1, fin_a, fin_b


class _CudaGraphCaller:
    """Captures fixed-shape forward call in a CUDA Graph for zero CPU launch overhead."""

    def __init__(self, fn, sample_inputs: tuple[torch.Tensor, ...], pool=None):
        self.fn = fn
        self.static_inputs = [t.clone().contiguous() for t in sample_inputs]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(s):
            for _ in range(3):
                _ = self.fn(*self.static_inputs)
            s.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            graph_ctx = torch.cuda.graph(self.graph, pool=pool, stream=s) if pool is not None else torch.cuda.graph(self.graph, stream=s)
            with graph_ctx:
                out = self.fn(*self.static_inputs)
        torch.cuda.current_stream().wait_stream(s)
        self.static_outputs = out if isinstance(out, tuple) else (out,)
        self._is_tuple = isinstance(out, tuple)

    @torch.no_grad()
    def __call__(self, *inputs: torch.Tensor):
        for dst, src in zip(self.static_inputs, inputs):
            dst.copy_(src)
        self.graph.replay()
        res = tuple(o for o in self.static_outputs)
        return res if self._is_tuple else res[0]


