"""Differentiable recurrent memory, question-free fact decoder and Qwen reader.

Only latent tensors cross the source/application boundary. No gold entity IDs,
addresses, triples, text retrieval or JSON write operations enter this path.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
FORMAT = 'recurrent-semantic-memory-1'
FACT_PROMPT = ('Recover all currently known facts from memory. Return a JSON array of '
               '[subject,relation,value,source_episode] rows sorted by subject then relation. '
               'Relations: works_for, lives_in, headquarters, director. '
               'A repeated confirmation keeps the episode that established the current value.')
ANSWER_PROMPT = ('Answer from memory only. Return one JSON value: a sorted array of distinct '
                 'names for a list question, a string for a name or city, an integer for a count, '
                 'true/false for a yes/no question, or a sorted array of sorted two-name arrays '
                 'for a pair question. Do not explain.\nQuestion: ')


@dataclass
class Config:
    slots: int = 32
    width: int = 128
    heads: int = 4
    layers: tuple = (0, 1, 2, 3)
    organization: str = 'recurrent'


class Writer(nn.Module):
    """Learned slot queries read a message and update a persistent latent bank.

    Slot indices have no assigned entity/relation meaning. Dense attention is
    deliberately the first addressing mechanism; organization must be measured.
    """
    def __init__(self, hidden, cfg):
        super().__init__()
        self.cfg = cfg
        self.source = nn.Linear(hidden, cfg.width)
        self.slot_queries = nn.Parameter(torch.randn(1, cfg.slots, cfg.width)*0.02)
        self.read_source = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        if cfg.organization == 'recurrent':
            self.read_state = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
            self.update = nn.GRUCell(cfg.width*2, cfg.width)
        else:
            self.norm = nn.LayerNorm(cfg.width)
            self.record = nn.Linear(cfg.width, cfg.width)

    def forward(self, previous, source):
        content = self.source(source.float())
        if self.cfg.organization == 'independent':
            # Matched S x d persistent budget; one independent vector per episode,
            # FIFO eviction when full. Not allowed to consult previous content.
            q = self.slot_queries[:, :1].expand(source.shape[0], -1, -1)
            item, _ = self.read_source(q, content, content, need_weights=False)
            return torch.cat([previous[:, 1:], self.record(self.norm(item))], dim=1)
        q = previous + self.slot_queries
        message, _ = self.read_source(q, content, content, need_weights=False)
        neighbors, _ = self.read_state(q, previous, previous, need_weights=False)
        update = torch.cat([message, neighbors], dim=-1)
        return self.update(update.flatten(0, 1), previous.flatten(0, 1)).reshape_as(previous)


class Reader(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.query = nn.Linear(hidden, cfg.width, bias=False)
        self.attention = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)
        self.output = nn.Linear(cfg.width, hidden, bias=False)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, hidden, memory):
        q = self.query(hidden.float())
        value, _ = self.attention(q, memory, memory, need_weights=False)
        return (self.output(value)*torch.sigmoid(self.gate)).to(hidden.dtype)


class System(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        if cfg.slots < 1 or cfg.width < 1 or cfg.width % cfg.heads:
            raise ValueError('invalid slot/width/head configuration')
        if cfg.organization not in ('recurrent', 'independent'):
            raise ValueError('unknown organization')
        if not cfg.layers or len(set(cfg.layers)) != len(cfg.layers) or any(
                i < 0 or i >= len(base.model.layers) for i in cfg.layers):
            raise ValueError('invalid injection layers')
        self.base = base.requires_grad_(False).eval()
        self.cfg = cfg
        hidden = base.config.hidden_size
        self.writer = Writer(hidden, cfg)
        # Distinct read interfaces; shared frozen LLM supplies the output vocabulary.
        self.readers = nn.ModuleDict({str(i): Reader(hidden, cfg) for i in cfg.layers})
        self.decoders = nn.ModuleDict({str(i): Reader(hidden, cfg) for i in cfg.layers})
        self.writer.to(self.device)
        self.readers.to(self.device)
        self.decoders.to(self.device)
        self._active = None
        self._handles = [base.model.layers[i].register_forward_hook(self._hook(i)) for i in cfg.layers]

    @property
    def device(self):
        return self.base.get_input_embeddings().weight.device

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def initial(self):
        return torch.zeros(1, self.cfg.slots, self.cfg.width, device=self.device)

    def _hook(self, index):
        def apply(module, inputs, output):
            if self._active is None:
                return output
            memory, kind = self._active
            hidden = output[0] if isinstance(output, tuple) else output
            interface = self.decoders if kind == 'facts' else self.readers
            hidden = hidden + interface[str(index)](hidden, memory)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        return apply

    @contextmanager
    def reading(self, memory, kind):
        if self._active is not None:
            raise RuntimeError('nested memory scope')
        self._active = (memory, kind)
        try:
            yield
        finally:
            self._active = None

    def write(self, memory, input_ids):
        if self._active is not None:
            raise RuntimeError('writer must not run inside a question/decoder scope')
        with torch.no_grad():
            source = self.base.model(input_ids=input_ids, use_cache=False).last_hidden_state
        return self.writer(memory, source)

    def loss(self, memory, prefix, target, kind='answer'):
        if not prefix or not target or kind not in ('answer', 'facts'):
            raise ValueError('invalid loss input')
        ids = torch.tensor([prefix+target], device=self.device)
        def application(m):
            # Closure re-enters the correct scope during checkpoint recomputation;
            # never rely on mutable hooks left active after a forward call.
            with self.reading(m, kind):
                hidden = self.base.model(input_ids=ids, use_cache=False).last_hidden_state
            return hidden[:, len(prefix)-1:-1]
        h = checkpoint(application, memory, use_reentrant=False) if torch.is_grad_enabled() else application(memory)
        targets = ids[0, len(prefix):]
        def chunk_loss(states, labels):
            return F.cross_entropy(self.base.lm_head(states).float(), labels, reduction='sum')
        loss = h.new_zeros((), dtype=torch.float32)
        for start in range(0, len(targets), 64):
            args = (h[0, start:start+64], targets[start:start+64])
            loss = loss + (checkpoint(chunk_loss, *args, use_reentrant=False)
                           if torch.is_grad_enabled() else chunk_loss(*args))
        return loss/len(targets)

    @torch.no_grad()
    def generate(self, memory, prefix, max_new_tokens, eos, kind='answer'):
        ids = torch.tensor([prefix], device=self.device)
        with self.reading(memory, kind) if memory is not None else nullcontext():
            result = self.base.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                       do_sample=False, max_new_tokens=max_new_tokens,
                                       eos_token_id=eos, pad_token_id=eos, use_cache=True)
        tokens = result[0, len(prefix):].tolist()
        return tokens, bool(tokens and tokens[-1] == eos)

    def weights(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {n: v.detach().cpu().clone() for n, v in self.state_dict().items() if n in names}

    def restore(self, weights):
        if set(weights) != set(self.weights()):
            raise ValueError('checkpoint trainable keys differ')
        self.load_state_dict(weights, strict=False)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []


def load_system(device, cfg):
    from transformers import AutoModelForCausalLM
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    # dtype is supported by Transformers 5; retain compatibility with repo's 4.x minimum.
    import transformers
    dtype_key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
        attn_implementation='sdpa', **{dtype_key: torch.bfloat16 if device.startswith('cuda') else torch.float32})
    return System(base.to(device), cfg)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def prompt(tok, text):
    ids = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True,
                                 add_generation_prompt=True, enable_thinking=False)
    return ids['input_ids'] if hasattr(ids, 'keys') else ids


def source_ids(tok, episode):
    # Strict whitelist: no operations, questions, answers, future events or state.
    return tok(f"Episode {episode['id']}: {episode['text']}", add_special_tokens=False)['input_ids']
