"""Stage A: oracle write addresses, learned values, content-aware full-memory reads.

No gold values, source text, questions or support addresses are stored in memory.
Each live fact has one hidden_size vector. IDs determine writes only.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
FORMAT = 'addressed-stage-a-1'
ANSWER_PROMPT = ('Answer from memory only. Return one JSON value: a string for a single '
                 'value, a sorted array of distinct names for a list, an integer for a count, '
                 'true/false for a comparison, or a sorted array of sorted name pairs. '
                 'Use null if the requested fact is unknown. Do not explain.\nQuestion: ')


@dataclass
class Config:
    heads: int = 8
    layers: tuple = (0, 1, 2, 3)
    reader_key: str = 'address'
    reader_value: str = 'sum'
    address_loss_weight: float = 0.0
    address_positions: str = 'prompt'
    address_head_reduction: str = 'mean_probability'


@dataclass(frozen=True)
class Memory:
    keys: tuple                 # integer (entity_id, relation_id) pairs, write routing only
    addresses: torch.Tensor     # [1, N, hidden_size], frozen encodings of address labels
    values: torch.Tensor        # [1, N, hidden_size], learned writer outputs

    def to(self, device):
        return Memory(self.keys, self.addresses.to(device), self.values.to(device))

    def detach(self):
        return Memory(self.keys, self.addresses.detach(), self.values.detach())

    def select(self, key):
        """Diagnostic oracle read: retain one existing record, without rewriting it."""
        index = self.keys.index(key)
        return Memory((key,), self.addresses[:, index:index+1], self.values[:, index:index+1])

    def replace(self, keys, addresses, values):
        if len(set(keys)) != len(keys):
            raise ValueError('duplicate write address in one message')
        if addresses.shape != values.shape or values.shape[1] != len(keys):
            raise ValueError('invalid write shapes')
        rows = list(self.keys)
        addr = list(self.addresses.unbind(1))
        vals = list(self.values.unbind(1))
        for i, key in enumerate(keys):
            if key in rows:
                at = rows.index(key)
                vals[at] = values[:, i]  # untouched rows remain exactly unchanged
            else:
                rows.append(key)
                addr.append(addresses[:, i])
                vals.append(values[:, i])
        return Memory(tuple(rows), torch.stack(addr, 1), torch.stack(vals, 1))

    def control(self, kind, seed=0):
        if kind == 'memory':
            return self
        if kind == 'null':
            return Memory(self.keys, self.addresses, torch.zeros_like(self.values))
        if kind == 'shuffled':
            # Permute values within each relation; addresses, count and value multiset stay fixed.
            perm = list(range(len(self.keys)))
            rng = random.Random(seed)
            for relation in sorted({r for _, r in self.keys}):
                indices = [i for i, (_, r) in enumerate(self.keys) if r == relation]
                rng.shuffle(indices)
                for i, j in zip(indices, indices[1:] + indices[:1]):
                    perm[i] = j
            return Memory(self.keys, self.addresses, self.values[:, perm])
        raise ValueError(kind)


class Writer(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.query = nn.Linear(hidden, hidden)
        self.attention = nn.MultiheadAttention(hidden, cfg.heads, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                    nn.GELU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))

    def forward(self, source, addresses):
        source = self.norm(source.float())
        query = self.query(self.norm(addresses.float()))
        value, _ = self.attention(query, source, source, need_weights=False)
        return self.output(value)


class Reader(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.reader_key = cfg.reader_key
        self.reader_value = cfg.reader_value
        self.address_head_reduction = cfg.address_head_reduction
        self.norm = nn.LayerNorm(hidden)
        self.key_address = nn.Linear(hidden, hidden, bias=False)
        self.key_content = nn.Linear(hidden, hidden, bias=False)
        # Keep initialization order identical between arms. The unused projection
        # is frozen and excluded from optimizer/checkpoint trainable weights.
        self.key_content.requires_grad_(cfg.reader_key == 'address_content')
        self.value_address = nn.Linear(hidden, hidden, bias=False)
        self.value_content = nn.Linear(hidden, hidden, bias=False)
        if cfg.reader_value == 'concat_mlp':
            self.value_address.requires_grad_(False)
            self.value_content.requires_grad_(False)
            self.value_mlp = nn.Sequential(nn.Linear(2*hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.attention = nn.MultiheadAttention(hidden, cfg.heads, batch_first=True)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, hidden, memory):
        if not memory.keys:
            return torch.zeros_like(hidden)
        a, v = self.norm(memory.addresses.float()), self.norm(memory.values.float())
        keys = self.key_address(a)
        if self.reader_key == 'address_content':
            keys = keys + self.key_content(v)
        # Include entity identity in the read payload for inverse/list questions.
        values = (self.value_mlp(torch.cat((a, v), dim=-1)) if self.reader_value == 'concat_mlp'
                  else self.value_address(a) + self.value_content(v))
        read, _ = self.attention(self.norm(hidden.float()), keys, values, need_weights=False)
        return (read * torch.sigmoid(self.gate)).to(hidden.dtype)


    def address_weights(self, hidden, memory):
        """Return [batch, head, query position, record] without averaging heads."""
        a = self.norm(memory.addresses.float())
        keys = self.key_address(a)
        if self.reader_key == 'address_content':
            keys = keys + self.key_content(self.norm(memory.values.float()))
        # Same Q/K and attention distribution as forward; values do not affect weights.
        _, weights = self.attention(self.norm(hidden.float()), keys, keys,
                                   need_weights=True, average_attn_weights=False)
        return weights

    def address_loss(self, hidden, memory, index):
        probabilities = self.address_weights(hidden, memory)[..., index]
        if self.address_head_reduction == 'mean_probability':
            probabilities = probabilities.mean(dim=1)
        return -probabilities.clamp_min(1e-8).log().mean()


class System(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        hidden = base.config.hidden_size
        if cfg.reader_value not in ('sum', 'concat_mlp') or not 0 <= cfg.address_loss_weight < float('inf'):
            raise ValueError('invalid reader value mode or address loss weight')
        if cfg.reader_key not in ('address', 'address_content'):
            raise ValueError('invalid reader key mode')
        if cfg.address_positions not in ('prompt', 'answer') or cfg.address_head_reduction not in ('mean_probability', 'per_head'):
            raise ValueError('invalid address supervision mode')
        if cfg.heads < 1 or hidden % cfg.heads:
            raise ValueError('heads must divide hidden_size')
        if not cfg.layers or len(set(cfg.layers)) != len(cfg.layers) or any(
                i < 0 or i >= len(base.model.layers) for i in cfg.layers):
            raise ValueError('invalid injection layers')
        self.base = base.requires_grad_(False).eval()
        self.cfg = cfg
        self.writer = Writer(hidden, cfg).to(self.device)
        self.readers = nn.ModuleDict({str(i): Reader(hidden, cfg) for i in cfg.layers}).to(self.device)
        self._active = None
        self._address_supervision = None
        self._diagnostics = None
        self._handles = [base.model.layers[i].register_forward_hook(self._hook(i)) for i in cfg.layers]

    @property
    def device(self):
        return self.base.get_input_embeddings().weight.device

    def train(self, mode=True):
        if not isinstance(mode, bool):
            raise ValueError('training mode is expected to be boolean')
        # nn.Module.train() recursively calls base.train(True) before base.eval().
        # Apart from being unnecessary for a frozen backbone, that transition can
        # trigger Transformers Hub-kernel downloads. Only change interface modes.
        self.training = mode
        self.writer.train(mode)
        self.readers.train(mode)
        if self.base.training:
            self.base.eval()
        return self

    def initial(self):
        empty = torch.empty(1, 0, self.base.config.hidden_size, device=self.device)
        return Memory((), empty, empty.clone())

    def _hook(self, index):
        def apply(module, inputs, output):
            if self._active is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            reader = self.readers[str(index)]
            if self._address_supervision is not None:
                positions, target, losses = self._address_supervision
                losses.append(reader.address_loss(hidden[:, positions], self._active, target))
            update = reader(hidden, self._active)
            if self._diagnostics is not None:
                positions, target, rows = self._diagnostics
                weights = reader.address_weights(hidden[:, positions], self._active)[0]
                before = hidden[:, positions].float().norm(dim=-1)
                delta = update[:, positions].float().norm(dim=-1)
                rows.append(dict(layer=index, gate=float(reader.gate.sigmoid()),
                    gold_mass=weights[..., target].cpu().tolist(),
                    top_record=weights.argmax(dim=-1).cpu().tolist(),
                    entropy=(-(weights * weights.clamp_min(1e-8).log()).sum(dim=-1)).cpu().tolist(),
                    residual_norm=before[0].cpu().tolist(), update_norm=delta[0].cpu().tolist(),
                    update_to_residual=(delta / before.clamp_min(1e-8))[0].cpu().tolist()))
            hidden = hidden + update
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        return apply

    @contextmanager
    def reading(self, memory):
        if self._active is not None:
            raise RuntimeError('nested memory scope')
        self._active = memory
        try:
            yield
        finally:
            self._active = None

    @torch.no_grad()
    def encode(self, ids):
        if self._active is not None:
            raise RuntimeError('source encoder must not read application memory')
        if not ids:
            raise ValueError('empty source/address')
        ids = torch.tensor([ids], device=self.device)
        return self.base.model(input_ids=ids, use_cache=False).last_hidden_state.float()

    def write(self, memory, input_ids, specifications):
        """specifications: [(integer_address, address_label_token_ids), ...]. No values."""
        if not specifications:
            return memory
        source = self.encode(input_ids)
        keys, address_vectors = [], []
        for key, ids in specifications:
            keys.append(key)
            if key in memory.keys:
                address_vectors.append(memory.addresses[:, memory.keys.index(key)])
            else:
                address_vectors.append(self.encode(ids)[:, -1])
        addresses = torch.stack(address_vectors, 1)
        values = self.writer(source, addresses)
        return memory.replace(keys, addresses, values)

    def loss(self, memory, prefix, target, address_key=None, return_parts=False):
        if not prefix or not target:
            raise ValueError('empty prefix/target')
        ids = torch.tensor([prefix+target], device=self.device)
        def application(values):
            active = Memory(memory.keys, memory.addresses, values)
            auxiliary = []
            if address_key is not None:
                # Causal shift: position p-1 predicts target[0]. Exclude EOS
                # supervision in answer mode; JSON punctuation is retained.
                stop = len(prefix) if self.cfg.address_positions == 'prompt' else len(prefix)+max(1, len(target)-1)-1
                self._address_supervision = (slice(len(prefix)-1, stop), active.keys.index(address_key), auxiliary)
            try:
                with self.reading(active):
                    hidden = self.base.model(input_ids=ids, use_cache=False).last_hidden_state
            finally:
                self._address_supervision = None
            address_ce = torch.stack(auxiliary).mean() if auxiliary else values.new_zeros(())
            return hidden[:, len(prefix)-1:-1], address_ce
        h, address_ce = checkpoint(application, memory.values, use_reentrant=False) if torch.is_grad_enabled() else application(memory.values)
        targets = ids[0, len(prefix):]
        def chunk_loss(states, labels):
            return F.cross_entropy(self.base.lm_head(states).float(), labels, reduction='sum')
        loss = h.new_zeros((), dtype=torch.float32)
        for start in range(0, len(targets), 64):
            args = (h[0, start:start+64], targets[start:start+64])
            loss = loss + (checkpoint(chunk_loss, *args, use_reentrant=False)
                           if torch.is_grad_enabled() else chunk_loss(*args))
        answer_ce = loss/len(targets)
        return (answer_ce, address_ce) if return_parts else answer_ce

    @torch.no_grad()
    def diagnose(self, memory, prefix, target, address_key):
        """Teacher-forced read diagnostics. Gold address is measurement only.

        Arrays are [head, answer-prediction position]; target includes final EOS.
        Forward reads are unchanged and never receive the gold address.
        """
        if not prefix or len(target) < 2 or self._diagnostics is not None:
            raise ValueError('invalid diagnostic scope/prefix/target')
        rows = []
        index = memory.keys.index(address_key)
        positions = slice(len(prefix)-1, len(prefix)+len(target)-2)
        self._diagnostics = (positions, index, rows)
        try:
            ce, ace = self.loss(memory, prefix, target, address_key=address_key, return_parts=True)
        finally:
            self._diagnostics = None
        return dict(answer_ce=float(ce), address_ce=float(ace),
                    weighted_address_ce=float(ace)*self.cfg.address_loss_weight,
                    target_record=index, records=len(memory.keys), chance_mass=1/len(memory.keys),
                    prediction_positions=list(range(positions.start, positions.stop)),
                    target_token_ids=target[:-1], readers=rows, teacher_forced=True)

    @torch.no_grad()
    def generate(self, memory, prefix, max_new_tokens, eos):
        ids = torch.tensor([prefix], device=self.device)
        with self.reading(memory) if memory is not None else nullcontext():
            result = self.base.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                       do_sample=False, max_new_tokens=max_new_tokens,
                                       eos_token_id=eos, pad_token_id=eos, use_cache=True)
        tokens = result[0, len(prefix):].tolist()
        return tokens, bool(tokens and tokens[-1] == eos)

    def weights(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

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
    # local_files_only covers model files, not necessarily optional Hub kernels.
    # Older Transformers versions do not accept this loader argument.
    kernel_options = {'use_kernels': False} if hasattr(transformers.PreTrainedModel, 'set_use_kernels') else {}
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
        attn_implementation='sdpa', **kernel_options,
        **{dtype_key: torch.bfloat16 if device.startswith('cuda') else torch.float32})
    return System(base.to(device), cfg)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def prompt(tok, text):
    ids = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True,
                                 add_generation_prompt=True, enable_thinking=False)
    return ids['input_ids'] if hasattr(ids, 'keys') else ids



def source_ids(tok, episode):
    return tok(episode['text'], add_special_tokens=False)['input_ids']


class AddressBook:
    """World-local stable IDs; only oracle subjects/relations cross the write boundary."""
    def __init__(self):
        self.entities = {}
        self.relations = {}

    def specifications(self, tok, episode):
        out = []
        for operation in episode['operations']:
            subject, relation = operation[:2]  # deliberately ignore the annotated value
            e = self.entities.setdefault(subject, len(self.entities))
            r = self.relations.setdefault(relation, len(self.relations))
            label = f'Entity: {subject}. Property: {relation.replace("_", " ")}. Address:'
            out.append(((e, r), tok(label, add_special_tokens=False)['input_ids']))
        return out
