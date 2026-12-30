from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import AutoTokenizer


@dataclass
class Qwen3Config:
    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = 151643
    eos_token_id: int = 151643
    head_dim: int = 128
    hidden_act: Literal["silu", "relu"] = "silu"
    hidden_size: int = 1024
    initializer_range: float = 0.02
    intermediate_size: int = 3072
    max_position_embeddings: int = 32768
    max_window_layers: int = 28
    model_type: str = "qwen3"
    num_attention_heads: int = 16
    num_hidden_layers: int = 28
    num_key_value_heads: int = 8
    rms_norm_eps: float = 1e-06
    rope_scaling: None = None
    rope_theta: float = 1000000
    sliding_window: None = None
    tie_word_embeddings: bool = True
    torch_dtype: Literal["float32", "float16", "fp32", "tf32", "bfloat16"] = "bfloat16"
    transformers_version: str = "4.51.0"
    use_cache: bool = True
    use_sliding_window: bool = False
    vocab_size: int = 151936


ACT2FN: dict[Literal["silu", "relu"], Callable] = {"silu": nn.SiLU, "relu": nn.ReLU}
STR2DTYPE: dict[
    Literal["float32", "float16", "fp32", "tf32", "bfloat16"],
    torch.dtype,
] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "fp32": torch.float32,
    "tf32": torch.float32,
    "bfloat16": torch.bfloat16,
}


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, rms_norm_eps: float) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rms_norm_eps = rms_norm_eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.rms_norm_eps)
        return self.weight * hidden_states.to(input_dtype)


class RoPE(nn.Module):
    def __init__(self, theta: float, head_dim: int, max_position_embeddings: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.theta = theta
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self._init_cos_sin()
        self.dtype = dtype

    def _init_cos_sin(self) -> None:
        pos = torch.arange(self.max_position_embeddings, dtype=torch.float32)  # [S]
        base = torch.tensor(self.theta, dtype=torch.float32)  # [1]
        exps = torch.tensor([-2 * (i / self.head_dim) for i in range(self.head_dim // 2)])  # [HD/2]
        block_freqs = torch.pow(base, exps)  # [HD/2]
        freqs = pos[:, None] * block_freqs[None, :]  # [S, HD/2]
        cos, sin = torch.cos(freqs).to(torch.float32), torch.sin(freqs).to(torch.float32)  # 2x [S, HD/2]
        self.register_buffer("cos", torch.cat((cos, cos), dim=-1), persistent=False)  # [S, HD]
        self.register_buffer("sin", torch.cat((sin, sin), dim=-1), persistent=False)  # [S, HD]

    def get_cos_sin(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # buffers: [max_pos_emb, S], input_ids: [B, S]
        cos = self.get_buffer("cos")[position_ids].to(self.dtype).unsqueeze(1)  # [B, 1, S, HD]
        sin = self.get_buffer("sin")[position_ids].to(self.dtype).unsqueeze(1)  # [B, 1, S, HD]
        return cos, sin

    def forward(
        self,
        q: torch.Tensor,  # [B, NH, S, HD]
        k: torch.Tensor,  # [B, NH, S, HD]
        cos: torch.Tensor,  # [B, 1, S, HD]
        sin: torch.Tensor,  # [B, 1, S, HD]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
            For a pair $(a,b)$, rotation gives $(a \\cos-b\\sin, a\\sin+b\\cos)$, in vectorised form we have:
            ```
            \begin{align}
            x_{1}'&= x_{1}\\cos(\theta) - x_{2}\\sin(\theta) \\
            x_{2}'&=x_{2}\\cos(\theta) + x_{1}\\sin(\theta) \\
            \\Leftrightarrow x' &= x \\odot \\cos + \text{rotate\\_half}(x) \\odot \\sin
            \\end{align}
            ```
            Where $\\cos$ and $\\sin$ are pre-computed tables indexed by position and frequency
            and $\text{rotate\\_half} ([x_{1},x_{2}]) = [-x_{2},x_{1}]$.
        """

        def _rotate_half(x: torch.Tensor) -> torch.Tensor:
            assert x.ndim == 4, f"Expected 4-dimensional input, got {x.ndim=}"
            HD = x.shape[-1]
            h1, h2 = torch.split(x, HD // 2, dim=-1)
            return torch.cat((-h2, h1), dim=-1)

        def apply_rotation(x: torch.Tensor) -> torch.Tensor:
            return x * cos + _rotate_half(x) * sin

        return apply_rotation(q), apply_rotation(k)


class SwiGLU(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        hidden_act: Literal["silu", "relu"],
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.act_fn = ACT2FN[hidden_act]()

        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class AttentionBlock(nn.Module):
    def __init__(
        self,
        rotary_emb: RoPE,
        head_dim: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        hidden_size: int,
        hidden_act: Literal["silu", "relu"],
        intermediate_size: int,
        attention_bias: bool,
        attention_dropout: float,
        rms_norm_eps: float,
        sliding_window: None,
        rope_theta: float,
        max_position_embeddings: int,
    ) -> None:
        super().__init__()
        self.rotary_emb = rotary_emb
        self.head_dim = head_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.attention_bias = attention_bias
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.attention_dropout = attention_dropout
        self.rms_norm_eps = rms_norm_eps
        self.sliding_window = sliding_window

        self.q_proj = nn.Linear(in_features=hidden_size, out_features=num_attention_heads * head_dim)
        self.k_proj = nn.Linear(in_features=hidden_size, out_features=num_key_value_heads * head_dim)
        self.v_proj = nn.Linear(in_features=hidden_size, out_features=num_key_value_heads * head_dim)

        self.mlp = SwiGLU(hidden_size=hidden_size, hidden_act=hidden_act, intermediate_size=intermediate_size)
        self.o_proj = nn.Linear(
            in_features=num_attention_heads * head_dim,
            out_features=hidden_size,
            bias=False,
        )

        self.norm1 = RMSNorm(hidden_size=hidden_size, rms_norm_eps=rms_norm_eps)
        self.norm2 = RMSNorm(hidden_size=hidden_size, rms_norm_eps=rms_norm_eps)
        self.q_norm = RMSNorm(hidden_size=head_dim, rms_norm_eps=rms_norm_eps)
        self.k_norm = RMSNorm(hidden_size=head_dim, rms_norm_eps=rms_norm_eps)

        self.q_dim = head_dim * num_attention_heads
        self.kv_dim = head_dim * num_key_value_heads

    @staticmethod
    def _to_multihead(x: torch.Tensor, num_heads: int) -> torch.Tensor:
        assert x.ndim == 3, f"Expected tridimensional input, got {x.ndim=}"
        return rearrange(x, "B S (NH HD) -> B NH S HD", NH=num_heads)

    @staticmethod
    def _merge_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
        assert x.ndim == 4, f"Expected 4-dimensional input, got {x.ndim=}"
        return rearrange(x, "B NH S HD -> B S (NH HD)", NH=num_heads)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool,
    ) -> torch.Tensor:
        residual = hidden_states  # [B, S, D]
        hidden_states = self.norm1(hidden_states)

        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        q, k, v = [
            self._to_multihead(x, num_heads)
            for (x, num_heads) in [
                (q, self.num_attention_heads),
                (k, self.num_key_value_heads),
                (v, self.num_key_value_heads),
            ]
        ]  # 3x [B, NH, S, HD]
        q, k = self.q_norm(q), self.k_norm(k)  # [B, NH, S, HD]
        q, k = self.rotary_emb(q=q, k=k, cos=cos, sin=sin)  # [B, NH, S, HD]

        attn_scores = torch.nn.functional.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
            enable_gqa=True,
        )  # [B, NH, S, HD]
        attn_scores = rearrange(attn_scores, "B NH S HD -> B S (NH HD)")  # [B, S, D]
        attn_scores = self.o_proj(attn_scores)
        attn_scores = attn_scores + residual  # [B, S, D]

        hidden_states = self.mlp(self.norm2(attn_scores))  # [B, S, D]

        return hidden_states + attn_scores


class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config, pad_token_id: int):
        super().__init__()

        for field in cfg.__dataclass_fields__:
            setattr(self, field, getattr(cfg, field))
        self.pad_token_id = pad_token_id
        self.dtype = STR2DTYPE[cfg.torch_dtype]

        self.embed = nn.Embedding(num_embeddings=cfg.vocab_size, embedding_dim=cfg.hidden_size)
        self.norm = RMSNorm(hidden_size=cfg.hidden_size, rms_norm_eps=cfg.rms_norm_eps)
        self.rotary_emb = RoPE(
            theta=cfg.rope_theta,
            head_dim=cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            dtype=self.dtype,
        )
        self.layers = nn.ModuleList(
            [
                AttentionBlock(
                    rotary_emb=self.rotary_emb,
                    head_dim=cfg.head_dim,
                    num_attention_heads=cfg.num_attention_heads,
                    num_key_value_heads=cfg.num_key_value_heads,
                    hidden_size=cfg.hidden_size,
                    hidden_act=cfg.hidden_act,
                    intermediate_size=cfg.intermediate_size,
                    attention_bias=cfg.attention_bias,
                    attention_dropout=cfg.attention_dropout,
                    rms_norm_eps=cfg.rms_norm_eps,
                    sliding_window=cfg.sliding_window,
                    rope_theta=cfg.rope_theta,
                    max_position_embeddings=cfg.max_position_embeddings,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
        )

        if cfg.tie_word_embeddings:
            self.unembed = partial(F.linear, weight=self.embed.weight)
        else:
            self.unembed = nn.Linear(in_features=cfg.hidden_size, out_features=cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        B, S = input_ids.shape
        position_ids = torch.arange(S).unsqueeze(0).expand(B, -1)
        hidden_states = self.embed(input_ids)
        cos, sin = self.rotary_emb.get_cos_sin(position_ids)
        for attn_block in self.layers:
            hidden_states = attn_block(hidden_states=hidden_states, cos=cos, sin=sin, is_causal=is_causal)
        hidden_states = self.norm(hidden_states)
        return self.unembed(hidden_states)

    def get_causal_loss(self, batch: torch.Tensor) -> torch.Tensor:
        input_ids = batch
        inputs = input_ids[:, :-1].contiguous()  # shift left

        targets = input_ids.clone()[:, 1:].contiguous()  # shift right
        targets[targets == self.pad_token_id] = -100  # padding uses the bos/eos token

        logits = self.forward(inputs)
        loss = F.cross_entropy(
            input=logits.view(-1, logits.size(-1)).to(torch.float32), target=targets.view(-1)
        )
        return loss


if __name__ == "__main__":
    cfg = Qwen3Config()
    dtype = STR2DTYPE[cfg.torch_dtype]
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    model = Qwen3Model(cfg=cfg, pad_token_id=tokenizer.pad_token_id).to(device, dtype=dtype)
    print(model)
    with torch.no_grad():
        x = torch.randint(0, cfg.vocab_size, (2, 32)).to(device)
        y = model(x)
    print(y.shape)
