"""Issue #22 (record fidelity, #18 part 1): a per-passage record of m vectors and its soft-token reader.

* **Writer** (ICAE-style, question-blind): ``<|endoftext|>`` + passage tokens + m learned memory-token embeddings
  go through frozen Qwen with a writer-only LoRA (q/k/v/o of every layer, active only in the write pass). The
  record is the final-layer (post-norm) hidden state at the m memory positions: ``[m, hidden]``.
* **Reader**: a projector maps every record vector into Qwen's input-embedding space (RMS matched to the token
  embeddings); the m soft tokens replace the passage text inside the context prompt of issue #6
  (``Passages:\\n[1]<m soft tokens>``). Qwen is frozen at read time; with no record the prompt is plain Qwen.

Padding is always explicit: every Qwen call gets ``position_ids`` computed from the attention mask, so left- and
right-padded batches give the same positions as an unpadded row.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

RECORD_PROMPT_VERSION = "record_context_v1"
RECONSTRUCT_PROMPT_VERSION = "record_reconstruct_v1"
MARK = "RECORD"  # placeholder for the soft tokens; never produced by the tokenizer on real text

# Same wording as issue #6 (``run_banks.CONTEXT_INSTRUCTION``), so text and record prompts differ only in the passage.
CONTEXT_INSTRUCTION = (
    "Use the passages below if they are relevant. "
    "Answer the factual question with only the shortest answer. Do not explain."
)
RECONSTRUCT_INSTRUCTION = "Repeat passage [1] exactly."


CLOSED_INSTRUCTION = "Answer the factual question with only the shortest answer. Do not explain."


def render_closed(question: str) -> str:
    """Issue #5 / #6 closed-book prompt (``triviaqa_short_answer_v1``), byte-identical to ``run_banks.render_closed``."""

    return f"{CLOSED_INSTRUCTION}\n\nQuestion: {question}\nAnswer:"


def render_text_passage(question: str, passage: str) -> str:
    """Issue #6 ``triviaqa_short_answer_context_v1`` with one passage (= ``run_banks.render_context(q, [p])``)."""

    return f"{CONTEXT_INSTRUCTION}\n\nPassages:\n[1] {passage}\n\nQuestion: {question}\nAnswer:"


def render_record_question(question: str) -> str:
    """``record_context_v1``: the #6 context prompt with the passage replaced by MARK (no space after ``[1]``)."""

    return f"{CONTEXT_INSTRUCTION}\n\nPassages:\n[1]{MARK}\n\nQuestion: {question}\nAnswer:"


def render_record_reconstruct() -> str:
    """``record_reconstruct_v1``."""

    return f"Passages:\n[1]{MARK}\n\n{RECONSTRUCT_INSTRUCTION}"


@dataclass(frozen=True)
class RecordConfig:
    memory_tokens: int = 4  # m
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    projector_hidden: int = 2048

    def to_json(self) -> dict:
        return {**asdict(self), "lora_targets": list(self.lora_targets)}

    @classmethod
    def from_json(cls, d: dict) -> "RecordConfig":
        return cls(**{**d, "lora_targets": tuple(d["lora_targets"])})


class WriterLoRA(nn.Module):
    """Frozen linear + float32 LoRA that is active only while ``active`` is set (the write pass)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.active = False
        self.scale = alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if not self.active:
            return out
        return out + (self.up(self.down(x.float())) * self.scale).to(out.dtype)


def install_writer_lora(qwen: nn.Module, config: RecordConfig) -> list[WriterLoRA]:
    modules = []
    for layer in qwen.model.layers:
        attention = layer.self_attn
        for name in config.lora_targets:
            base = getattr(attention, name)
            if isinstance(base, WriterLoRA):
                raise RuntimeError("writer LoRA already installed")
            wrapped = WriterLoRA(base, config.lora_rank, config.lora_alpha)
            setattr(attention, name, wrapped)
            modules.append(wrapped)
    return modules


def mask_positions(mask: Tensor) -> Tensor:
    """Position ids that ignore padding: 0 at the first real token of each row."""

    return (mask.long().cumsum(-1) - 1).clamp_min(0)


class Projector(nn.Module):
    """Record vector -> soft token in the input-embedding space, RMS fixed to that of Qwen's token embeddings."""

    def __init__(self, hidden_size: int, inner: int, target_rms: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, inner)
        self.fc2 = nn.Linear(inner, hidden_size)
        self.gain = nn.Parameter(torch.ones(hidden_size))
        self.register_buffer("target_rms", torch.tensor(float(target_rms)))

    def forward(self, record: Tensor) -> Tensor:
        y = self.fc2(F.gelu(self.fc1(self.norm(record.float()))))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
        return y * self.target_rms * self.gain


class RecordMemory(nn.Module):
    """Writer (LoRA + memory tokens) and reader projector around one frozen Qwen3 causal LM."""

    def __init__(self, qwen: nn.Module, tokenizer, config: RecordConfig) -> None:
        super().__init__()
        self.qwen = [qwen]  # not a submodule: its weights are frozen and never saved here
        self.tokenizer = tokenizer
        self.config = config
        for p in qwen.parameters():
            p.requires_grad_(False)
        embed = qwen.get_input_embeddings().weight
        hidden = embed.shape[1]
        device = embed.device
        self.loras = nn.ModuleList(install_writer_lora(qwen, config))
        with torch.no_grad():
            rms = embed.float().pow(2).mean(-1).sqrt().mean().item()
            init = embed.float().mean(0, keepdim=True) + 0.02 * rms * torch.randn(config.memory_tokens, hidden,
                                                                                  device=device)
        self.memory_tokens = nn.Parameter(init)
        self.projector = Projector(hidden, config.projector_hidden, rms).to(device)
        self.sink_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.end_id

    # ------------------------------------------------------------------ helpers
    @property
    def model(self) -> nn.Module:
        return self.qwen[0]

    @property
    def device(self) -> torch.device:
        return self.memory_tokens.device

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.get_input_embeddings().weight.dtype

    def embed(self, ids: list[int]) -> Tensor:
        return self.model.get_input_embeddings()(torch.tensor(ids, dtype=torch.long, device=self.device))

    def trainable_state(self) -> dict[str, Tensor]:
        """Memory tokens, projector and LoRA adapters; the wrapped frozen Qwen projections are left out."""

        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if ".base." not in k}

    def load_trainable_state(self, state: dict[str, Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if ".base." not in k]
        if missing or unexpected:
            raise RuntimeError(f"record checkpoint mismatch: missing={missing}, unexpected={unexpected}")

    def record_bytes(self, dtype_bytes: int = 2) -> int:
        """Stored size of one record (bf16 by default)."""

        return self.config.memory_tokens * self.memory_tokens.shape[1] * dtype_bytes

    # ------------------------------------------------------------------ writer
    def write(self, passages: list[str]) -> Tensor:
        """Passages -> records ``[B, m, hidden]`` (float32). Grad flows to the LoRA and memory tokens if enabled."""

        m = self.config.memory_tokens
        rows = [[self.sink_id] + self.tokenizer(p, add_special_tokens=False)["input_ids"] for p in passages]
        width = max(map(len, rows))
        hidden = self.memory_tokens.shape[1]
        embeds, masks = [], []
        mem = self.memory_tokens.to(self.embed_dtype)
        for ids in rows:  # left padding, memory tokens last: the m outputs are the last m positions of every row
            pad = width - len(ids)
            parts = [self.embed(ids), mem]
            if pad:
                parts.insert(0, torch.zeros(pad, hidden, dtype=self.embed_dtype, device=self.device))
            embeds.append(torch.cat(parts))
            masks.append([0] * pad + [1] * (len(ids) + m))
        inputs = torch.stack(embeds)
        mask = torch.tensor(masks, device=self.device)
        for lora in self.loras:
            lora.active = True
        try:
            out = self.model.model(inputs_embeds=inputs, attention_mask=mask, position_ids=mask_positions(mask),
                                   use_cache=False)
        finally:
            for lora in self.loras:
                lora.active = False
        return out.last_hidden_state[:, -m:].float()

    # ------------------------------------------------------------------ reader
    def _template(self, text: str) -> tuple[list[int], list[int]]:
        """Chat-formatted user turn split at MARK -> (prefix ids, suffix ids)."""

        formatted = self.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
        tok = lambda s: self.tokenizer(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        marks = formatted.count(MARK)
        if marks == 0:  # plain text prompt (closed-book / passage text baselines): no soft tokens
            return tok(formatted), []
        if marks != 1:
            raise ValueError("prompt must contain at most one MARK")
        prefix, suffix = formatted.split(MARK)
        return tok(prefix), tok(suffix)

    def context_tokens(self, texts: list[str], n_soft: int) -> list[int]:
        """Reader context length per prompt (prompt tokens + soft tokens), the per-query cost proxy."""

        return [sum(map(len, self._template(t))) + (n_soft if MARK in t else 0) for t in texts]

    def build_inputs(self, texts: list[str], soft: Tensor | None, targets: list[str] | None = None,
                     pad_left: bool = False) -> tuple[Tensor, Tensor, Tensor | None]:
        """Embeddings, mask and labels for prompts with one MARK each.

        ``soft`` ``[B, m, hidden]`` replaces MARK (``None``: MARK is removed, i.e. an empty passage slot). With
        ``targets``, each target + ``<|im_end|>`` is appended and labelled; other positions get -100.
        """

        seqs, labels = [], []
        for i, text in enumerate(texts):
            prefix, suffix = self._template(text)
            parts = [self.embed(prefix)]
            n_soft = 0
            if soft is not None:
                if MARK not in text:
                    raise ValueError("soft tokens given for a prompt without MARK")
                parts.append(soft[i].to(self.embed_dtype))
                n_soft = soft.shape[1]
            parts.append(self.embed(suffix))
            label = [-100] * (len(prefix) + n_soft + len(suffix))
            if targets is not None:
                answer = self.tokenizer(targets[i], add_special_tokens=False)["input_ids"] + [self.end_id]
                parts.append(self.embed(answer))
                label += answer
            seqs.append(torch.cat(parts))
            labels.append(label)
        width = max(s.shape[0] for s in seqs)
        hidden = seqs[0].shape[1]
        embeds, masks, label_rows = [], [], []
        for s, label in zip(seqs, labels, strict=True):
            pad = width - s.shape[0]
            filler = torch.zeros(pad, hidden, dtype=s.dtype, device=self.device)
            if pad_left:
                embeds.append(torch.cat([filler, s]))
                masks.append([0] * pad + [1] * s.shape[0])
                label_rows.append([-100] * pad + label)
            else:
                embeds.append(torch.cat([s, filler]))
                masks.append([1] * s.shape[0] + [0] * pad)
                label_rows.append(label + [-100] * pad)
        mask = torch.tensor(masks, device=self.device)
        lab = torch.tensor(label_rows, device=self.device) if targets is not None else None
        return torch.stack(embeds), mask, lab

    def lm_loss(self, texts: list[str], soft: Tensor | None, targets: list[str]) -> Tensor:
        """Mean token CE of ``targets`` given the prompts with soft tokens (teacher forcing)."""

        inputs, mask, labels = self.build_inputs(texts, soft, targets)
        hidden = self.model.model(inputs_embeds=inputs, attention_mask=mask, position_ids=mask_positions(mask),
                                  use_cache=False).last_hidden_state
        shifted = labels[:, 1:]
        keep = shifted != -100
        logits = self.model.lm_head(hidden[:, :-1][keep])
        return F.cross_entropy(logits.float(), shifted[keep])

    @torch.no_grad()
    def generate(self, texts: list[str], soft: Tensor | None, max_new_tokens: int = 32) -> list[str]:
        """Greedy decoding with a KV cache from left-padded embeddings; stops at ``<|im_end|>`` / eos."""

        from transformers import DynamicCache

        inputs, mask, _ = self.build_inputs(texts, soft, pad_left=True)
        positions = mask_positions(mask)
        cache = DynamicCache()
        out = self.model(inputs_embeds=inputs, attention_mask=mask, position_ids=positions, past_key_values=cache,
                         use_cache=True, logits_to_keep=1)
        stop = {t for t in (self.end_id, self.tokenizer.eos_token_id) if t is not None}
        done = torch.zeros(len(texts), dtype=torch.bool, device=self.device)
        generated = []
        next_pos = positions[:, -1:] + 1
        for _ in range(max_new_tokens):
            token = out.logits[:, -1].argmax(-1)
            token = torch.where(done, torch.full_like(token, self.pad_id), token)
            generated.append(token)
            done |= torch.isin(token, torch.tensor(sorted(stop), device=self.device))
            if bool(done.all()):
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            out = self.model(input_ids=token[:, None], attention_mask=mask, position_ids=next_pos,
                             past_key_values=out.past_key_values, use_cache=True)
            next_pos = next_pos + 1
        ids = torch.stack(generated, 1).tolist()
        texts_out = []
        for row in ids:
            cut = next((j for j, t in enumerate(row) if t in stop), len(row))
            texts_out.append(self.tokenizer.decode(row[:cut], skip_special_tokens=True).strip())
        return texts_out


def load_record_memory(qwen: nn.Module, tokenizer, checkpoint: dict) -> RecordMemory:
    config = RecordConfig.from_json(checkpoint["config"])
    memory = RecordMemory(qwen, tokenizer, config)
    memory.load_trainable_state(checkpoint["state"])
    memory.requires_grad_(False)
    return memory
