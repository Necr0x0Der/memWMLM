"""One contextual sentence per runtime record, with dense memory reading."""

import math

import torch
from torch import nn

from memwmlm.memory.embedding_memory import MemoryState
from memwmlm.models.memory_qwen import FrozenQwenWithMemory, MemoryQwenConfig
from memwmlm.models.qwen import QwenChatPromptFormatter
from memwmlm.training.reset_pair import causal_answer_loss


class SentenceWriter(nn.Module):
    def __init__(self, hidden_size, width, heads, vectors_per_sentence=1):
        super().__init__()
        if not isinstance(vectors_per_sentence, int) or vectors_per_sentence < 1:
            raise ValueError("vectors_per_sentence must be a positive integer")
        self.projection = nn.Linear(hidden_size, width)
        self.query = nn.Parameter(torch.randn(1, 1, width) / math.sqrt(width))
        self.pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        if vectors_per_sentence > 1:
            # Preserve the shared modules and RNG stream of the one-query model.
            with torch.random.fork_rng(devices=[]):
                extra = torch.randn(1, vectors_per_sentence - 1, width) / math.sqrt(width)
            self.query = nn.Parameter(torch.cat((self.query.detach(), extra), dim=1))

    def forward(self, states, position):
        encoded = self.projection(states.float())
        pooled, _ = self.pool(self.query, encoded, encoded, need_weights=False)
        content = self.norm(pooled)
        # A growing store needs order information for latest-location questions.
        # Sinusoids permit positions beyond the training record count.
        width = content.shape[-1]
        frequencies = torch.exp(torch.arange(0, width, 2, device=content.device) * (-math.log(10000) / width))
        order = torch.zeros_like(content)
        order[..., 0::2] = torch.sin(position * frequencies)
        order[..., 1::2] = torch.cos(position * frequencies)
        return MemoryState(self.key(content) + order, self.value(content) + order)


def append_record(memory, record):
    if memory is None:
        return record
    return MemoryState(
        torch.cat((memory.keys, record.keys), dim=1),
        torch.cat((memory.values, record.values), dim=1),
    )


def supporting_memory(memory, record_indices, vectors_per_sentence):
    """Oracle selection of existing pairs, without re-encoding or renumbering."""
    count = memory.keys.shape[1]
    if vectors_per_sentence < 1 or count % vectors_per_sentence:
        raise ValueError("Invalid sentence-memory shape")
    indices = sorted(set(record_indices))
    if not indices or any(i < 0 or i >= count // vectors_per_sentence for i in indices):
        raise ValueError("Supporting records must exist in the visible memory")
    positions = torch.tensor([i * vectors_per_sentence + j for i in indices
                              for j in range(vectors_per_sentence)], device=memory.keys.device)
    return MemoryState(memory.keys.index_select(1, positions),
                       memory.values.index_select(1, positions),
                       None if memory.mask is None else memory.mask.index_select(1, positions))


class SentenceMemoryQwen(FrozenQwenWithMemory):
    def __init__(self, qwen, width=1024, heads=8, injection_indices=(0, 1, 2, 3), gate_bias=-2.0,
                 vectors_per_sentence=1):
        super().__init__(qwen, MemoryQwenConfig(
            memory_width=width, writer_heads=heads, reader_heads=heads,
            injection_indices=tuple(injection_indices), gate_bias_init=gate_bias,
        ))
        self.vectors_per_sentence = vectors_per_sentence
        self.writer = SentenceWriter(qwen.config.hidden_size, width, heads, vectors_per_sentence).to(self.device)
        # Keep trainable modules and optimizer states in fp32 with a bf16 backbone.
        self.readers.float()

    def _make_injection_hook(self, layer_index):
        reader = self.readers[str(layer_index)]

        def inject(module, inputs, output):
            if self._active_memory is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            enhanced = hidden + reader(hidden.float(), self._active_memory).to(hidden.dtype)
            return (enhanced, *output[1:]) if isinstance(output, tuple) else enhanced

        return inject

    def write_sentence(self, tokenizer, text, history_tokens, memory, source_window):
        sentence = tokenizer.encode(text + "\n", add_special_tokens=False)
        if not sentence or len(sentence) > source_window:
            raise ValueError("Sentence must fit in the source window without truncation")
        tokens = (history_tokens + sentence)[-source_window:]
        ids = torch.tensor([tokens], device=self.device)
        with torch.no_grad():
            states = self.qwen(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                output_hidden_states=True, return_dict=True,
            ).hidden_states[-1][:, -len(sentence):].detach()
        position = 0 if memory is None else memory.keys.shape[1] // self.vectors_per_sentence
        record = self.writer(states, position)
        return tokens, append_record(memory, record)


def prompt_ids(tokenizer, question, story=None):
    text = "Answer the question with exactly one location word. Do not explain."
    if story is not None:
        text += "\n\nStory:\n" + "\n".join(story)
    text += "\n\nQuestion: " + question + "\nAnswer:"
    return tokenizer.encode(QwenChatPromptFormatter(tokenizer)(text), add_special_tokens=False)


def answer_loss(model, tokenizer, question, answer, memory):
    prefix = prompt_ids(tokenizer, question)
    target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    ids = torch.tensor([prefix + target], device=model.device)
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), memory=memory,
                   use_cache=False, return_dict=True)
    return causal_answer_loss(output.logits.float(), labels)


def episode_questions(model, tokenizer, episode, source_window):
    history, story, memory = [], [], None
    for event in episode["events"]:
        if event["type"] == "write":
            history, memory = model.write_sentence(tokenizer, event["text"], history, memory, source_window)
            story.append(event["text"])
        else:
            if memory is None or memory.keys.shape[1] != event["visible_record_count"] * model.vectors_per_sentence:
                raise ValueError("Invalid question prefix")
            yield event, memory, list(story)


@torch.no_grad()
def generate_answer(model, tokenizer, question, memory, max_new_tokens=16, story=None):
    tokens = prompt_ids(tokenizer, question, story)
    generated = []
    for _ in range(max_new_tokens):
        ids = torch.tensor([tokens], device=model.device)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), memory=memory,
                       use_cache=False, return_dict=True)
        token = int(output.logits[0, -1].argmax())
        if token == tokenizer.eos_token_id:
            break
        generated.append(token)
        tokens.append(token)
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
