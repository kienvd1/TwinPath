"""Loading, scoring and updating causal language models on one GPU.

All log probabilities come from an FP32 output layer. BF16 logits of magnitude 16 to 32 are rounded to steps of 0.125,
which is as large as many preference shifts between two checkpoints.
"""
import contextlib
import gc
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from .config import local
from .text import padded

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# What one more forward pass is taken to cost, in tokens of work. On an H200, training updates of 16 labelled pairs
# were fastest or within 2% of it at 1024, for all four models of the two pairs (512, 1024, 2048 and 4096 tried).
FORWARD_COST = 1024
# Compute a prompt once for all of its answers. False computes every sequence on its own, as before.
SHARE_PROMPTS = True


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def autocast(dev):
    # cache_enabled=False: with gradient checkpointing, cached BF16 copies of every weight would stay in memory.
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda", cache_enabled=False)


def frozen(name, dev, adapter=None):
    """A model for inference: BF16 weights, but the residual stream in FP32, as in mixed-precision training."""
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(local(name), dtype=dtype).to(dev)
    model.get_input_embeddings().float()
    model.get_output_embeddings().float()   # the same module in models with tied embeddings
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))   # adapter weights stay in FP32
    return model.eval().requires_grad_(False)


def checkpoint_layers(model):
    """Recompute every layer in the backward pass instead of keeping its activations: less memory, one more forward."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def trainable(name, dev, *, rank=0, checkpointing=False):
    """FP32 weights for full fine-tuning, or LoRA weights in FP32 on a frozen BF16 model.

    checkpointing is true, false or "auto". With "auto" the model starts without it and the Updater switches it on
    if the GPU memory turns out too small. The gradients are the same either way."""
    if rank:
        from peft import LoraConfig, get_peft_model
        model = frozen(name, dev)
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=targets,
                                                 task_type="CAUSAL_LM"))
    else:
        model = AutoModelForCausalLM.from_pretrained(local(name), dtype=torch.float32).to(dev)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    if not (isinstance(checkpointing, bool) or checkpointing == "auto"):   # 1 equals True and would switch nothing on
        raise ValueError(f"Unknown checkpointing setting {checkpointing!r}")
    if checkpointing is True:
        checkpoint_layers(model)
    return model.train()


def core(model):
    """The causal model itself, without a PEFT wrapper."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def head_weight(model):
    layer = core(model).get_output_embeddings()
    if getattr(layer, "bias", None) is not None:
        raise ValueError("Output layers with a bias are not supported")
    return layer.weight


def similar(lengths, cost):
    """Split sequences into groups of similar length: lists of indices, the longest sequences first.

    A group is padded to its longest member. Among all splits, this one has the fewest padded tokens plus cost for
    each group, so a batch is cut only where that saves more work than one more forward pass takes.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    sizes, count = np.array([lengths[i] for i in order], dtype=np.float64), len(order)
    best, start = np.zeros(count+1), [0]*(count+1)   # the least work for the first j sequences, and its last group
    for j in range(1, count+1):
        work = best[:j]+sizes[:j]*(j-np.arange(j))+cost
        start[j] = int(work.argmin())
        best[j] = work[start[j]]
    groups, j = [], count
    while j:
        groups.append(sorted(order[start[j]:j]))
        j = start[j]
    return groups[::-1]


def packed(sequences, trees, dev):
    """Model inputs for one forward pass over trees: (sequences that start with the same prompt, its length).

    A tree is one row: the prompt, then what follows it in each of its sequences. Each of these parts sees the prompt
    and itself, and counts its positions from the end of the prompt, as it would in a sequence of its own.
    """
    if all(len(members) == 1 for members, _ in trees):
        # No attention mask: padding sits to the right of every position that is read.
        return {"input_ids": padded([sequences[members[0]] for members, _ in trees], 0, dev)}
    ids, places, parts = [], [], []   # of every slot: token, position, and part (0 the prompt, -1 padding)
    for members, shared in trees:
        row, place, part = list(sequences[members[0]][:shared]), list(range(shared)), [0]*shared
        for k, i in enumerate(members):
            rest = sequences[i][shared:]
            row += rest
            place += range(shared, shared+len(rest))
            part += [k+1]*len(rest)
        ids.append(row)
        places.append(place)
        parts.append(part)
    ids, places, parts = padded(ids, 0, dev), padded(places, 0, dev), padded(parts, -1, dev)
    slot = torch.arange(ids.shape[1], device=dev)
    # sees[row, a, b]: slot a reads slot b. Padding reads itself, so that no slot is left without anything to read.
    sees = (slot[None, :] <= slot[:, None]) & ((parts[:, None, :] == 0) | (parts[:, None, :] == parts[:, :, None]))
    return {"input_ids": ids, "position_ids": places, "attention_mask": sees[:, None]}


def final_states(model, sequences, rows, columns, cost=None, stems=None):
    """Hidden states that enter the output layer, at the given positions of right-padded sequences.

    Sequences of similar length share a forward pass, so that a short one is not computed at the length of the
    longest. No position reads what follows it, so the split changes speed and memory, and no state.

    stems[i] is the length of the prompt that sequence i starts with. Sequences with the same prompt are then
    computed behind one copy of it (see packed), which gives the same states with fewer tokens.
    """
    dev = next(model.parameters()).device
    base = core(model)
    body = getattr(base, base.base_model_prefix)
    # Only PyTorch's scaled dot-product attention takes the mask of booleans that packed builds.
    share = stems is not None and SHARE_PROMPTS and getattr(base.config, "_attn_implementation", None) == "sdpa"
    found = {}
    for i, sequence in enumerate(sequences):
        found.setdefault((stems[i], tuple(sequence[:stems[i]])) if share else i, []).append(i)
    trees, lengths = [], []
    stem, start, line, batch = ([0]*len(sequences) for _ in range(4))   # of every sequence, see below
    for members in found.values():
        shared = stems[members[0]] if len(members) > 1 else len(sequences[members[0]])
        at = shared
        for i in members:
            stem[i], start[i] = shared, at   # the prompt's length, and where the rest of the sequence begins in its row
            at += len(sequences[i])-shared
        trees.append((members, shared))
        lengths.append(at)
    forwards = similar(lengths, FORWARD_COST if cost is None else cost)
    for g, group in enumerate(forwards):
        for k, t in enumerate(group):
            for i in trees[t][0]:
                batch[i], line[i] = g, k   # the forward pass that computes the sequence, and its row there
    rows, columns, stem, start, line, batch = (torch.as_tensor(x, device=dev) for x in (rows, columns, stem, start, line, batch))
    columns = torch.where(columns < stem[rows], columns, start[rows]+columns-stem[rows])
    parts, places = [], []
    for g, group in enumerate(forwards):
        with autocast(dev):
            states = body(**packed(sequences, [trees[t] for t in group], dev), use_cache=False).last_hidden_state
        mine = (batch[rows] == g).nonzero().flatten()
        parts.append(states[line[rows[mine]], columns[mine]])
        places.append(mine)
    if len(parts) == 1:
        return parts[0]
    back = torch.empty(len(rows), dtype=torch.long, device=dev)
    back[torch.cat(places)] = torch.arange(len(rows), device=dev)
    return torch.cat(parts)[back]


def _token_logps(states, weight, targets):
    return -F.cross_entropy(F.linear(states.float(), weight), targets, reduction="none")


def token_logps(model, items, chunk=2048):
    """Log probability of every answer token. items are (prompt IDs, answer IDs). Returns one flat tensor and the
    index of the item that owns each token."""
    sequences = [p+y for p, y in items]
    owner = [i for i, (_, y) in enumerate(items) for _ in y]
    columns = [len(p)-1+k for p, y in items for k in range(len(y))]
    states = final_states(model, sequences, owner, columns, stems=[len(p) for p, _ in items])
    dev = states.device
    targets = torch.tensor([t for _, y in items for t in y], device=dev)
    weight = head_weight(model).float()
    parts = []
    for a, b in zip(states.split(chunk), targets.split(chunk)):
        # Recomputing a chunk in the backward pass avoids keeping its vocabulary-wide logits.
        parts.append(checkpoint(_token_logps, a, weight, b, use_reentrant=False) if torch.is_grad_enabled()
                     else _token_logps(a, weight, b))
    return torch.cat(parts), torch.tensor(owner, device=dev)


def optimizer(params, settings):
    params = [p for p in params if p.requires_grad]
    if settings.optimizer == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=settings.lr, weight_decay=settings.weight_decay)
    if settings.optimizer != "adamw":
        raise ValueError(f"Unknown optimizer {settings.optimizer}")
    return torch.optim.AdamW(params, lr=settings.lr, weight_decay=settings.weight_decay,
                             fused=torch.cuda.is_available())


def schedule(step, total, warmup):
    """Linear warmup over the first fraction of all updates, then cosine decay to zero."""
    rise = int(total*warmup)
    if step < rise:
        return (step+1)/rise
    return .5*(1+math.cos(math.pi*(step-rise)/max(1, total-rise)))


class Updater:
    """One optimizer update from many micro-batches, with a token budget that shrinks if the GPU runs out of memory.

    loss(group) returns the summed loss of a micro-batch, already divided by the size of the update. The gradients do
    not depend on how an update is cut into micro-batches, so a smaller budget changes speed and memory only.

    With checkpointing "auto", the budget is halved twice at most. Small micro-batches cost little, while gradient
    checkpointing computes every forward pass twice. If a quarter of the budget does not fit either, checkpointing
    is switched on for the rest of the job and the full budget comes back.
    """

    def __init__(self, model, settings, total, offset=0, rewarm=0):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = optimizer(self.params, settings)
        self.settings, self.total, self.offset, self.rewarm = settings, total, offset, rewarm
        self.budget, self.step = settings.tokens, 0
        self.model, self.spare = model, getattr(settings, "checkpointing", False) == "auto"

    def update(self, group_of, loss):
        """group_of(budget) yields micro-batches. loss(group) returns (loss tensor, dict of floats)."""
        while True:
            try:
                return self._apply(self._backward(group_of(self.budget), loss))
            except torch.cuda.OutOfMemoryError:
                if self._applying or (self.budget <= 1024 and not self.spare):
                    raise
            # Outside the handler the failed graph has no references left, so its memory can be released.
            self.opt.zero_grad(set_to_none=True)
            free()
            if self.spare and self.budget//2 < max(1024, self.settings.tokens//4):
                checkpoint_layers(self.model)
                self.spare, self.budget = False, self.settings.tokens
                print(f"out of memory, switching gradient checkpointing on, with {self.budget} tokens per micro-batch",
                      flush=True)
            else:
                self.budget //= 2
                print(f"out of memory, retrying with {self.budget} tokens per micro-batch", flush=True)

    def _backward(self, groups, loss):
        self._applying = False
        self.opt.zero_grad(set_to_none=True)
        record = {}
        for group in groups:
            value, parts = loss(group)
            if not torch.isfinite(value).item():
                raise ValueError("Nonfinite training loss")
            value.backward()
            for key, x in (parts | {"loss": value.item()}).items():
                record[key] = record.get(key, 0.0)+x
        return record

    def _apply(self, record):
        self._applying = True   # an update is never repeated, so a failure here is not retried
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.settings.max_grad_norm, error_if_nonfinite=True)
        factor = schedule(self.offset+self.step, self.total, self.settings.warmup)
        if self.rewarm:   # a later round starts a fresh optimizer, so it warms up again
            factor *= min(1.0, (self.step+1)/self.rewarm)
        for part in self.opt.param_groups:
            part["lr"] = self.settings.lr*factor
        self.opt.step()
        self.step += 1
        return record | {"grad_norm": norm.item(), "lr": self.settings.lr*factor}


def save(model, tok, target, *, dtype=torch.bfloat16, record=None):
    """Write a checkpoint to a temporary folder first, so a finished folder is always complete."""
    from .config import write_json
    target = Path(target)
    temp = target.with_name(target.name+".tmp")
    shutil.rmtree(temp, ignore_errors=True)
    if hasattr(model, "peft_config"):   # the adapter alone
        model.save_pretrained(temp, safe_serialization=True)
    else:
        tied = model.config.tie_word_embeddings
        state = {k: v.detach().to(dtype).cpu() for k, v in model.state_dict().items() if not (tied and k == "lm_head.weight")}
        model.save_pretrained(temp, state_dict=state, safe_serialization=True)
        config = temp/"config.json"
        import json
        values = json.loads(config.read_text(encoding="utf-8"))
        values.pop("torch_dtype", None)
        values["dtype"] = str(dtype).removeprefix("torch.")
        config.write_text(json.dumps(values, indent=2), encoding="utf-8")
    tok.save_pretrained(temp)
    if record is not None:
        write_json(temp/"training.json", record)
    shutil.rmtree(target, ignore_errors=True)
    temp.rename(target)


@contextlib.contextmanager
def adapter_off(model):
    """The model without its adapter. PEFT marks the adapter as trainable when it is switched on again."""
    with model.disable_adapter():
        yield model
    model.requires_grad_(False)
