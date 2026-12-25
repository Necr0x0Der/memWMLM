"""Block content writer from #26, with optional compact search representations."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from memwmlm.memory.embedding_memory import MemoryState
from memwmlm.models.memory_qwen import FrozenQwenWithMemory, MemoryQwenConfig
from memwmlm.models.qwen import QwenChatPromptFormatter
from memwmlm.training.reset_pair import causal_answer_loss


class Pool(nn.Module):
    def __init__(self, hidden, width, count, heads):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.queries = nn.Parameter(torch.randn(1, count, width) / math.sqrt(width))
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, states):
        encoded = self.input(states.float())
        output, _ = self.attention(self.queries, encoded, encoded, need_weights=False)
        return self.norm(output)[0]


class AddressMemory(FrozenQwenWithMemory):
    def __init__(self, qwen, config):
        super().__init__(qwen, MemoryQwenConfig(memory_width=config['content_width'],
            writer_heads=config['reader_heads'], reader_heads=config['reader_heads'],
            injection_indices=tuple(config['injection_indices']), gate_bias_init=config['gate_bias']))
        hidden = qwen.config.hidden_size
        self.writer = Pool(hidden, config['content_width'], config['content_vectors'], config['reader_heads']).to(self.device)
        self.address = (Pool(hidden, config['address_width'], 1, 1).to(self.device)
                        if config['key_mode'] == 'learned' else None)
        search_width = config['address_width'] if self.address is not None else config['content_width']
        self.question = Pool(hidden, search_width, 1, 1).to(self.device)
        self.readers.float()
        self.settings = config

    def train(self, mode=True):
        # Do not toggle the frozen backbone into train mode (optional Hub kernels).
        self.training = mode
        for module in (self.writer, self.address, self.question, self.readers):
            if module is not None:
                module.train(mode)
        return self

    def _make_injection_hook(self, layer_index):
        reader = self.readers[str(layer_index)]
        def inject(module, inputs, output):
            if self._active_memory is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            enhanced = hidden + reader(hidden.float(), self._active_memory).to(hidden.dtype)
            return (enhanced, *output[1:]) if isinstance(output, tuple) else enhanced
        return inject

    @torch.no_grad()
    def states(self, tokens):
        if not tokens:
            raise ValueError('Cannot encode empty input')
        if self._active_memory is not None:
            raise RuntimeError('Source/query encoding must not read memory')
        ids = torch.tensor([tokens], device=self.device)
        return self.qwen(input_ids=ids, use_cache=False, output_hidden_states=True,
                         return_dict=True).hidden_states[-1].detach()

    def write(self, tokenizer, paragraphs):
        contents, keys, owners, source_tokens = [], [], [], []
        for owner, text in enumerate(paragraphs):
            tokens = tokenizer.encode(text, add_special_tokens=False)
            for start in range(0, len(tokens), self.settings['block_tokens']):
                block = tokens[start:start + self.settings['block_tokens']]
                hidden = self.states(block)
                # Quantize the actual runtime store; cast remains differentiable.
                content = self.writer(hidden).to(torch.bfloat16)
                contents.append(content)
                key = self.address(hidden)[0] if self.address is not None else content.float().mean(0)
                keys.append(F.normalize(key, dim=-1).to(torch.bfloat16))
                owners.append(owner)
                source_tokens.append(block)
        if not contents:
            raise ValueError('Empty memory')
        return torch.stack(contents), torch.stack(keys), owners, source_tokens

    def query(self, tokenizer, question):
        # Only question tokens enter the pooling operation, with no answer suffix.
        hidden = self.states(tokenizer.encode(question, add_special_tokens=False))
        return F.normalize(self.question(hidden)[0], dim=-1)

    def scores(self, query, keys):
        similarity = F.normalize(keys.float(), dim=-1) @ query
        return similarity / self.settings['retrieval_temperature']

    def memory(self, contents, indices):
        selected = contents[indices].reshape(1, -1, contents.shape[-1]).to(self.device).float()
        # MemoryReader projects the shared content into its own per-head K and V.
        return MemoryState(selected, selected)


def retrieval_loss(scores, positive):
    return torch.logsumexp(scores, dim=0) - torch.logsumexp(scores[positive], dim=0)


def answer_prompt(tokenizer, question, source=None):
    text = 'Choose the correct option. Answer with exactly one letter: A, B, C, or D. Do not explain.'
    if source is not None:
        text += '\n\nContext:\n' + source
    text += '\n\nQuestion: ' + question + '\nAnswer:'
    return tokenizer.encode(QwenChatPromptFormatter(tokenizer)(text), add_special_tokens=False)


def answer_loss(model, tokenizer, question, answer, memory):
    prefix = answer_prompt(tokenizer, question)
    target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    ids = torch.tensor([prefix + target], device=model.device)
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    output = model(input_ids=ids, memory=memory, use_cache=False, return_dict=True)
    return causal_answer_loss(output.logits.float(), labels)


@torch.no_grad()
def generate(model, tokenizer, question, memory, source=None):
    tokens = answer_prompt(tokenizer, question, source)
    generated = []
    for _ in range(model.settings['max_new_tokens']):
        ids = torch.tensor([tokens], device=model.device)
        result = model(input_ids=ids, memory=memory, use_cache=False, return_dict=True)
        token = int(result.logits[0, -1].argmax())
        if token == tokenizer.eos_token_id:
            break
        generated.append(token)
        tokens.append(token)
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
