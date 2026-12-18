"""Gated DeltaNet-2 (GDN-2) sequence mixer in pure PyTorch (no Triton / flash-linear-attention needed).

Recurrence (per head, state S in R^{dk x dv}, channel-wise decay / erase gate on the key axis, write gate on the value axis):

    S_t = (I - k_t (b_t * k_t)^T) Diag(alpha_t) S_{t-1} + k_t (w_t * v_t)^T          o_t = S_t^T q_t
        = S' + k_t u_t^T,   S' = Diag(alpha_t) S_{t-1},   u_t = w_t*v_t - S'^T (b_t*k_t)

gdn2_sequential() is the token-by-token reference; gdn2_chunk() is the fast chunkwise form (intra-chunk part solved
with a unit-triangular solve, inter-chunk state carried sequentially). Only standard torch ops -> runs on CPU/Windows/Ubuntu.
Decays are accumulated in log space, every exponent that is used is <= 0, so there is no division and no overflow.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gdn2_sequential(q, k, v, g, b, w):
    """Reference implementation. q,k,g,b: (B,L,H,dk); v,w: (B,L,H,dv); g = log decay (<=0). q is already scaled."""
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    S = q.new_zeros(B, H, dk, dv)
    out = []
    for t in range(L):
        S = S * torch.exp(g[:, t]).unsqueeze(-1)                                  # Diag(alpha_t) S_{t-1}
        kt = k[:, t]
        u = w[:, t] * v[:, t] - torch.einsum('bhkd,bhk->bhd', S, b[:, t] * kt)    # write minus erased read
        S = S + kt.unsqueeze(-1) * u.unsqueeze(-2)
        out.append(torch.einsum('bhkd,bhk->bhd', S, q[:, t]))
    return torch.stack(out, dim=1)


def gdn2_chunk(q, k, v, g, b, w, chunk_size=64):
    """Chunkwise GDN-2. Same arguments / result as gdn2_sequential: (B,L,H,dv)."""
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    C = chunk_size
    pad = (-L) % C
    if pad:                                  # identity steps: k=0 (no update), g=0 (no decay), v=0
        q, k, g, b = [F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (q, k, g, b)]
        v, w = [F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (v, w)]
    nc = (L + pad) // C

    def chunks(x):                           # (B,L,H,d) -> (B,H,nc,C,d)
        return x.reshape(B, nc, C, H, x.shape[-1]).permute(0, 3, 1, 2, 4)

    q, k, g, b, v, w = map(chunks, (q, k, g, b, v, w))
    wv = w * v
    G = g.cumsum(dim=3)                                              # cumulative log decay inside the chunk
    gam = G.exp()                                                    # gamma_i = prod_{s<=i} alpha_s
    Gc = G[..., -1:, :]                                              # (B,H,nc,1,dk) value at chunk end

    # pairwise decay E[i,j,c] = exp(G_ic - G_jc) for j<=i (0 above the diagonal, masked before exp)
    tril = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    E = (G.unsqueeze(4) - G.unsqueeze(3)).masked_fill(~tril[..., None], float('-inf')).exp()   # (B,H,nc,C,C,dk)
    Ek = E * k.unsqueeze(3)                                          # includes k_j
    Bm = (Ek * q.unsqueeze(4)).sum(-1)                               # B_ij = sum_c q_ic k_jc E_ijc   (j<=i)
    A = (Ek * (k * b).unsqueeze(4)).sum(-1).tril(-1)                 # A_ij = sum_c (b_i k_i)_c k_jc E_ijc (j<i)
    eye = torch.eye(C, dtype=A.dtype, device=A.device)
    M = torch.linalg.solve_triangular(A, eye, upper=False, unitriangular=True)    # (I + A)^-1

    Uw = M @ wv                                                      # (B,H,nc,C,dv)
    MQ = M @ (gam * b * k)                                           # (B,H,nc,C,dk)
    Qg = q * gam
    Kd = k * (Gc - G).exp()                                          # k_j * decay from j to chunk end
    gC = Gc.exp().squeeze(3)                                         # (B,H,nc,dk)

    S = q.new_zeros(B, H, dk, dv)
    outs = []
    for n in range(nc):                                              # sequential over chunks only
        U = Uw[:, :, n] - MQ[:, :, n] @ S                            # corrected writes of this chunk
        outs.append(Qg[:, :, n] @ S + Bm[:, :, n] @ U)
        S = gC[:, :, n].unsqueeze(-1) * S + Kd[:, :, n].transpose(-1, -2) @ U
    o = torch.stack(outs, dim=2)                                     # (B,H,nc,C,dv)
    return o.permute(0, 2, 3, 1, 4).reshape(B, nc * C, H, dv)[:, :L]


class _GDN2Direction(nn.Module):
    """Per-direction parameters: causal depthwise convs on q/k/v, per-head decay rate A_log, per-key-channel dt_bias."""

    def __init__(self, key_dim, value_dim, num_heads, conv_size):
        super().__init__()
        mk = lambda d: nn.Conv1d(d, d, conv_size, groups=d, padding=conv_size - 1, bias=False)
        self.conv_q, self.conv_k, self.conv_v = mk(key_dim), mk(key_dim), mk(value_dim)
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(key_dim))
        self.init_decay()

    @torch.no_grad()
    def init_decay(self, dt_min=1e-3, dt_max=1e-1):
        self.A_log.copy_(torch.log(torch.empty_like(self.A_log).uniform_(1, 16)))
        dt = torch.exp(torch.rand_like(self.dt_bias) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=1e-4)
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))                      # inverse softplus

    @staticmethod
    def _conv(conv, x):                                                            # x: (B,L,D), causal
        L = x.shape[1]
        return F.silu(conv(x.transpose(1, 2))[..., :L]).transpose(1, 2)

    def conv_qkv(self, q, k, v):
        return self._conv(self.conv_q, q), self._conv(self.conv_k, k), self._conv(self.conv_v, v)


class GDN2Mixer(nn.Module):
    """Gated DeltaNet-2 layer over a (B, L, d_model) sequence.

    q/k/v projections -> causal conv + SiLU -> L2-normalised q,k -> GDN-2 recurrence with channel-wise decay,
    erase gate b (key axis) and write gate w (value axis) -> per-head RMSNorm -> low-rank swish output gate -> o_proj.
    With bidirectional=True a flipped copy of the sequence is scanned too (shared projections, own conv/decay) and the two
    outputs are averaged; both directions run in ONE chunk call (extra heads), so the launch count stays the same.
    """

    def __init__(self, d_model, num_heads=4, head_dim_k=64, head_dim_v=80, conv_size=4, gate_rank=32,
                 bidirectional=True, chunk_size=64):
        super().__init__()
        self.H, self.dk, self.dv, self.chunk_size = num_heads, head_dim_k, head_dim_v, chunk_size
        kd, vd = num_heads * head_dim_k, num_heads * head_dim_v
        self.q_proj = nn.Linear(d_model, kd, bias=False)
        self.k_proj = nn.Linear(d_model, kd, bias=False)
        self.v_proj = nn.Linear(d_model, vd, bias=False)
        self.b_proj = nn.Linear(d_model, kd, bias=False)                           # erase gate (key axis)
        self.w_proj = nn.Linear(d_model, vd, bias=False)                           # write gate (value axis)
        self.f_proj = nn.Sequential(nn.Linear(d_model, gate_rank, bias=False), nn.Linear(gate_rank, kd, bias=False))
        self.g_proj = nn.Sequential(nn.Linear(d_model, gate_rank, bias=False), nn.Linear(gate_rank, vd, bias=True))
        self.o_norm_weight = nn.Parameter(torch.ones(head_dim_v))
        self.o_proj = nn.Linear(vd, d_model, bias=False)
        self.dirs = nn.ModuleList([_GDN2Direction(kd, vd, num_heads, conv_size) for _ in range(2 if bidirectional else 1)])
        self.init_gdn2()

    @torch.no_grad()
    def init_gdn2(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=2 ** -2.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.o_norm_weight.fill_(1.0)
        for d in self.dirs:
            d.init_decay()

    def forward(self, u):
        B, L, _ = u.shape
        H, dk, dv = self.H, self.dk, self.dv
        q, k, v, f = self.q_proj(u), self.k_proj(u), self.v_proj(u), self.f_proj(u)
        b, w, gate = torch.sigmoid(self.b_proj(u)), torch.sigmoid(self.w_proj(u)), self.g_proj(u)
        with torch.autocast(device_type=u.device.type, enabled=False):             # recurrence always in fp32
            q, k, v, f, b, w, gate = [x.float() for x in (q, k, v, f, b, w, gate)]
            parts = []
            for i, d in enumerate(self.dirs):
                qi, ki, vi, fi, bi, wi = [x.flip(1) if i == 1 else x for x in (q, k, v, f, b, w)]
                qi, ki, vi = d.conv_qkv(qi, ki, vi)
                qi = F.normalize(qi.reshape(B, L, H, dk), dim=-1) * dk ** -0.5
                ki = F.normalize(ki.reshape(B, L, H, dk), dim=-1)
                gi = -torch.exp(d.A_log).view(1, 1, H, 1) * F.softplus(fi.reshape(B, L, H, dk) + d.dt_bias.view(1, 1, H, dk))
                parts.append((qi, ki, vi.reshape(B, L, H, dv), gi, bi.reshape(B, L, H, dk), wi.reshape(B, L, H, dv)))
            args = [torch.cat([p[j] for p in parts], dim=2) if len(parts) > 1 else parts[0][j] for j in range(6)]
            o = gdn2_chunk(*args, chunk_size=self.chunk_size)                      # (B,L,nd*H,dv)
            outs = o.split(H, dim=2)
            o = sum(x if i == 0 else x.flip(1) for i, x in enumerate(outs)) / len(outs)
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm_weight    # per-head RMSNorm
            o = o.reshape(B, L, H * dv) * F.silu(gate)
        return self.o_proj(o.to(u.dtype))
