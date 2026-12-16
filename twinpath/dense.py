"""TwinPath: the student learns, on two paths, to move its next-token distribution the way DPO moved the teacher.

At a position h where both tokenizations start a token, the teacher before DPO (T0) and after DPO (T+) give the shift
d(w|h) = log T+(w|h) - log T0(w|h) of each stored event w (events.py). With P the frozen SFT student, the tilt is

    q(v|h) proportional to P(v|h) exp(alpha d(w(v)|h) + kd (log T0(w(v)|h) - log P(w(v)|h))).

alpha = 3 is the ratio of DPO betas in the CTPD settings (0.3 / 0.1). It is a candidate scale.
kd moves the target towards the teacher. With kd enabled, omitted events form one aggregate outcome.

Joint normalization can alter the stop probability even where both teachers agree about stopping. The default
computes stopping odds separately from the conditional distribution of continuing tokens. The optional stop_anchor
mixes the resulting probability with the SFT student's stop probability.

Two-path training averages local reverse KL on cached student answers and local forward KL on cached teacher
answers. This approximates the corresponding sequence objectives using fixed prefixes within a round. The matched
control uses the teacher before DPO for sampling and targets.

  paths       "student", "teacher" or "twin" (both)
  divergence  "forward" or "reverse" on the student's path; the teacher's path always uses the forward one
  nll         the likelihood of the taken tokens instead of a divergence, the control without any teacher probability
  pair        adds a preference between the two answers of one prompt, as strong as the target's own preference

The target approximates the teacher distribution using a probability floor and the sparse readings cached in read.py.
"""
import argparse
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import TWINPATH_ABLATIONS, dense_candidates, load, read_json, read_jsonl, write_json
from .lm import Updater, device, final_states, free, frozen, head_weight, save, trainable
from .read import event_map, readings
from .sample import parts, path_name
from .text import packs, prompt_ids, tokenizer


def kl(probs, log_q, log_p, legal):
    """KL divergence per row. Illegal tokens have probability zero and log probability minus infinity on both sides."""
    return (probs*(log_q-log_p).masked_fill(~legal, 0)).sum(-1)


def tilted(base, ids, p0, p1, event, stop, size, eos, *, alpha, kd, floor, joint, max_shift=None, stop_anchor=0.):
    """log q for positions with teacher readings. ids, p0 and p1 are the stored events with their probabilities."""
    own = base.exp()
    values = alpha*((p1+floor)/(p0+floor)).log()
    if kd:
        listed = own.new_zeros(len(own), size).index_add_(1, event, own).gather(1, ids)
        values = values+kd*((p0+floor).log()-(listed+floor).log())
        # Cache probabilities are FP16. Roundoff can make their sum slightly larger than one.
        ref, t0, t1 = ((1-p.sum(-1, keepdim=True)).clamp(0, 1)+floor for p in (listed, p0, p1))
        tail = alpha*(t1/t0).log()+kd*(t0/ref).log()
    else:
        tail = own.new_zeros(len(own), 1)
    if max_shift is not None:
        if max_shift <= 0:
            raise ValueError("max_shift must be positive")
        values = values.clamp(-max_shift, max_shift)
        tail = tail.clamp(-max_shift, max_shift)
    # One common tilt preserves the reference odds within the omitted events.
    tilt = tail.expand(-1, size).scatter(1, ids, values)
    logits = base+tilt[:, event]
    if joint:
        return logits.log_softmax(-1)
    at_stop = ids == eos
    if not bool((at_stop.sum(-1) == 1).all()):
        raise ValueError("Every reading must store the stop event once")
    t0, t1 = (p.masked_select(at_stop) for p in (p0, p1))
    stopping = own[:, stop].sum(-1).clamp(0, 1)
    move = alpha*(((t1+floor)/(t0+floor)).log()-((1-t1+floor)/(1-t0+floor)).log())
    if kd:
        move = move+kd*(((t0+floor)/(stopping+floor)).log()-((1-t0+floor)/(1-stopping+floor)).log())
    if max_shift is not None:
        move = move.clamp(-max_shift, max_shift)
    if not 0 <= stop_anchor <= 1:
        raise ValueError("stop_anchor must lie in [0, 1]")
    q_stop = torch.sigmoid(torch.logit(stopping, eps=1e-6)+move)
    # Mix the stop probability only. Keep both conditional token distributions intact.
    q_stop = torch.lerp(q_stop, stopping, stop_anchor).clamp(1e-6, 1-1e-6)
    go = logits.masked_fill(stop, -torch.inf).log_softmax(-1)+torch.log1p(-q_stop)[:, None]
    end = base.masked_fill(~stop, -torch.inf).log_softmax(-1)+q_stop.log()[:, None]
    return torch.where(stop, end, go)


def local_terms(states, reference, tokens, where, ids, p0, p1, reverse, head, ref_head, maps, options):
    """Per position: KL(q || student), KL(q || P), KL(P || student), the log probability of the taken token under the
    student, P and q, the taken event's shift and its mean under P if asked for, and last the divergence that training
    lowers, KL(student || q) where reverse is set and KL(q || student) elsewhere."""
    event, legal, stop, size, eos = maps
    with torch.no_grad():
        base = F.linear(reference.float(), ref_head).masked_fill(~legal, -torch.inf).log_softmax(-1)
        target = base
        shift = mean_shift = base.new_zeros(len(base))
        if len(where):
            p0, p1 = p0.float(), p1.float()
            target = base.clone()
            target[where] = tilted(base[where], ids, p0, p1, event, stop, size, eos,
                                   max_shift=options.get("max_shift"), stop_anchor=options.get("stop_anchor", 0.),
                                   **{k: options[k] for k in ("alpha", "kd", "floor", "joint")})
            if options.get("shifts"):
                d = ((p1+options["floor"])/(p0+options["floor"])).log()
                taken = event[tokens[where]][:, None] == ids
                own = base[where].exp()
                mass = own.new_zeros(len(where), size).index_add_(1, event, own).gather(1, ids)
                shift, mean_shift = shift.clone(), mean_shift.clone()
                shift[where] = (d*taken).sum(-1)
                mean_shift[where] = (mass*d).sum(-1)
        probs = target.exp()
        prior = kl(probs, target, base, legal)
    current = F.linear(states.float(), head).masked_fill(~legal, -torch.inf).log_softmax(-1)
    gap = kl(probs, target, current, legal)
    with torch.no_grad():
        drift = kl(base.exp(), base, current, legal)
    logp, before, goal = (x.gather(1, tokens[:, None])[:, 0] for x in (current, base, target))
    if options.get("nll"):
        loss = -logp
    else:
        loss = torch.where(reverse, kl(current.exp(), current, target, legal), gap) if bool(reverse.any()) else gap
    return gap, prior, drift, logp, before, goal, shift, mean_shift, loss


class Batch:
    """Reads the student, its reference and the stored teacher events for a group of paths."""

    def __init__(self, model, reference, data, starts, events, options, chunk):
        self.model, self.reference, self.data, self.starts = model, reference, data, starts
        self.options, self.chunk = options, chunk
        dev = next(model.parameters()).device
        event = events.student_event.to(dev)
        self.maps = event.clamp_min(0), event >= 0, event == events.eos, events.size, events.eos
        self.head, self.ref_head = head_weight(model), head_weight(reference).float()
        self.dev = dev

    def __call__(self, items):
        """items: (prompt IDs, path IDs, path number, whether the path is scored with the reverse divergence).
        Returns the terms of local_terms and each position's item."""
        sequences = [p+y for p, y, *_ in items]
        lengths = np.asarray([len(y) for _, y, *_ in items])
        offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        owner = np.repeat(np.arange(len(items)), lengths)
        columns = np.concatenate([np.arange(n)+len(p)-1 for (p, *_), n in zip(items, lengths)])
        stems = [len(p) for p, *_ in items]   # the two paths of a prompt are computed behind one copy of it
        own = final_states(self.model, sequences, owner, columns, stems=stems)
        with torch.no_grad():
            ref = final_states(self.reference, sequences, owner, columns, stems=stems)
        tokens = torch.as_tensor(np.concatenate([y for _, y, *_ in items]), device=self.dev, dtype=torch.long)
        reverse = torch.as_tensor(np.repeat([r for *_, r in items], lengths), device=self.dev, dtype=torch.bool)
        slices = [(self.starts[i], self.starts[i+1]) for _, _, i, _ in items]
        rows = np.concatenate([np.arange(a, b) for a, b in slices]).astype(np.int64)
        where = np.concatenate([offsets[k]+self.data["t"][a:b] for k, (a, b) in enumerate(slices)]).astype(np.int64)
        ids, p0, p1 = (torch.from_numpy(self.data[k][rows]).to(self.dev, non_blocking=True) for k in ("ids", "p0", "p1"))
        ids, where_all = ids.long(), torch.as_tensor(where, device=self.dev)
        out, total = [], len(tokens)
        for start in range(0, total, self.chunk):
            stop = min(start+self.chunk, total)
            a, b = np.searchsorted(where, (start, stop))   # where increases, because paths and positions do
            args = (own[start:stop], ref[start:stop], tokens[start:stop], where_all[a:b]-start, ids[a:b], p0[a:b],
                    p1[a:b], reverse[start:stop], self.head, self.ref_head, self.maps, self.options)
            # The vocabulary-wide tensors of a chunk are recomputed in the backward pass instead of kept.
            out.append(checkpoint(local_terms, *args, use_reentrant=False) if torch.is_grad_enabled()
                       else local_terms(*args))
        return [torch.cat(column) for column in zip(*out)], torch.as_tensor(owner, device=self.dev)


def pair_terms(terms, owner, items, beta):
    """DPO between the two answers of each prompt, with the target's own preference as a soft label.

    Both sides are log ratios to the reference over a whole answer. They agree when the student equals the target, so
    this loss has the same optimum as the divergences."""
    logp, base, goal = terms[3:6]
    sums = lambda x: x.new_zeros(len(items)).index_add(0, owner, x)
    delta, score = sums(logp-base), sums(goal-base).detach()
    by_prompt = {}
    for k, (prompt, *_) in enumerate(items):
        by_prompt.setdefault(tuple(prompt), []).append(k)
    pairs = [x for x in by_prompt.values() if len(x) == 2]   # an answer can be missing, see sample.py
    first, second = torch.tensor(pairs, device=delta.device, dtype=torch.long).reshape(-1, 2).T
    label = torch.sigmoid(beta*(score[first]-score[second]))
    margin = beta*(delta[first]-delta[second])
    return label*F.softplus(-margin)+(1-label)*F.softplus(margin)


@torch.no_grad()
def absorbed(batch, items, budget):
    """Share of the target that the student has learned on unseen paths: 1 - KL(q || student) / KL(q || P)."""
    was = batch.model.training
    batch.model.eval()
    sums, count = [0.0, 0.0, 0.0], 0
    for group in packs(items, lambda x: len(x[0])+len(x[1]), budget):
        terms, _ = batch(group)
        for k in range(3):
            sums[k] += terms[k].sum().item()
        count += len(terms[0])
    batch.model.train(was)
    gap, prior, drift = (s/max(1, count) for s in sums)
    return {"gap": gap, "prior": prior, "drift": drift, "absorbed": 1-gap/prior if prior else None, "positions": count}


@torch.no_grad()
def path_scores(batch, items, budget):
    """Sums over each path of the taken event's shift, raw and minus its mean under the reference, with the length.
    The raw sum is the score that the original TwinPath compared whole answers with."""
    raw, centred = np.zeros(len(items)), np.zeros(len(items))
    size = lambda i: len(items[i][0])+len(items[i][1])
    for group in packs(range(len(items)), size, budget):
        terms, owner = batch([items[i] for i in group])
        owner = owner.cpu().numpy()
        shift, mean = terms[6].double().cpu().numpy(), terms[7].double().cpu().numpy()
        for k, i in enumerate(group):
            raw[i], centred[i] = shift[owner == k].sum(), (shift-mean)[owner == k].sum()
    return {"length": [len(y) for _, y, *_ in items], "raw": raw.tolist(), "centred": centred.tolist()}


def sets_of(options, k):
    """The sets of paths of round k: (name, whether its divergence is reversed)."""
    paths, divergence = options.setdefault("paths", "student"), options.setdefault("divergence", "forward")
    if paths not in ("student", "teacher", "twin") or divergence not in ("forward", "reverse"):
        raise ValueError(f"Unknown paths {paths} or divergence {divergence}")
    return [(f"r{k}", divergence == "reverse")]*(paths != "teacher")+[(f"t{k}", False)]*(paths != "student")


def plan(cfg, job):
    """Sets of paths, starting model, options and schedule of one training job."""
    t = cfg.twinpath
    grid = vars(t.grid)
    if job in grid:
        options = {"joint": False, "pair": False} | vars(grid[job])
        return sets_of(options, 1), cfg.student_sft, options, 0, None
    chosen = read_json(cfg.out/"select.json")
    options = {"joint": False, "pair": False}
    options |= {k: chosen[k] for k in ("alpha", "kd", "lr", "max_shift", "stop_anchor", "divergence", "paths", "pair")
                if k in chosen}
    if job in TWINPATH_ABLATIONS:
        options |= {"tp_nll": {"paths": "teacher", "nll": True},
                    "tp_joint": {"joint": True}, "tp_pair": {"pair": True}, "tp_offpolicy": {}}[job]
        sets = {"tp_pair": [("pair", False)], "tp_offpolicy": [("chosen", False)]}.get(job) or sets_of(options, 1)
        return sets, cfg.student_sft, options, 0, None
    rounds = t.rounds
    branch = "tp_kd" if job == "tp_kd" or job.startswith("tp_kd_r") else "tp_main"
    k = rounds if job == branch else int(job.removeprefix(f"{branch}_r"))
    if not 1 <= k <= rounds:
        raise ValueError(f"Invalid round {job}")
    sets = sets_of(options, k)
    if branch == "tp_kd":
        options["alpha"] = 0.
        sets = [(f"k{k}" if name.startswith("r") else f"b{k}", reverse) for name, reverse in sets]
    sizes = [(b-a+t.batch-1)//t.batch for a, b in parts(cfg, read_jsonl(cfg.out/"data/train.jsonl"))]
    start = cfg.student_sft if k == 1 else cfg.out/"models"/f"{branch}_r{k-1}"
    return sets, start, options, sum(sizes[:k-1]), sum(sizes)


def load_sets(cfg, sets, tok, matched=False):
    """The paths of all sets grouped by prompt, as items of Batch, with the joined teacher readings."""
    groups, columns, starts, paths, rows = {}, [], [np.zeros(0, np.int64)], 0, 0
    for name, reverse in sets:
        lines = read_jsonl(cfg.out/"paths"/f"{path_name(name)}.jsonl")
        count = sum(len(r["paths"]) for r in lines)
        data, begins = readings(cfg, name, count)
        for r in lines:
            prompt = prompt_ids(tok, r["prompt"])
            for path in r["paths"]:
                groups.setdefault(r["id"], []).append((prompt, path, paths, reverse))
                paths += 1
        columns.append(data)
        starts.append(begins[:-1]+rows)
        rows += len(data["t"])
    if matched:
        # Round k compares the same prompt IDs and number of updates in the two branches.
        # A decoding failure on either branch excludes that prompt from both.
        k = sets[0][0][1:]
        for prefix in ("r", "t", "k", "b"):
            file = cfg.out/"paths"/f"{path_name(prefix+k)}.jsonl"
            available = {row["id"] for row in read_jsonl(file) if len(row["paths"]) == 1}
            groups = {key: value for key, value in groups.items() if key in available}
        if not groups or any(len(items) != 2 for items in groups.values()):
            raise ValueError(f"Round {k} has no valid matched cohort or duplicate prompt IDs")
        groups = dict(sorted(groups.items()))
    if not groups:
        raise ValueError(f"No usable answers in {sets}")
    joined = {key: np.concatenate([c[key] for c in columns]) for key in ("t", "ids", "p0")}
    if all(c["p0"] is c["p1"] for c in columns):
        joined["p1"] = joined["p0"]
    else:
        joined["p1"] = np.concatenate([c["p1"] for c in columns])
    return list(groups.values()), joined, np.concatenate([*starts, [rows]])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    t = cfg.twinpath
    sets, start, options, offset, total = plan(cfg, args.job)
    options.setdefault("lr", t.lr)
    t = SimpleNamespace(**(vars(t) | {"lr": options["lr"]}))
    options |= {"floor": t.floor, "beta": t.beta}
    torch.manual_seed(cfg.train_seed)
    rng = random.Random(cfg.train_seed)
    tok = tokenizer(cfg.student_sft)
    matched = total is not None and options["paths"] == "twin"
    prompts, data, starts = load_sets(cfg, sets, tok, matched=matched)
    held, held_data, held_starts = load_sets(cfg, [("cal", False)], tok)
    dev = device()
    events = event_map(cfg)
    model = trainable(str(start), dev, checkpointing=t.checkpointing)
    reference = frozen(cfg.student_sft, dev)
    batch = Batch(model, reference, data, starts, events, options, t.chunk)
    updates = -(-len(prompts)//t.batch)
    updater = Updater(model, t, total or updates, offset, rewarm=t.rewarm if offset else 0)
    draws = max(map(len, prompts))
    print(f"{args.job}: {options}, {len(prompts)} prompts x {draws}, {updates} updates from {offset}", flush=True)
    begin, records = time.time(), []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    order = list(range(len(prompts)))
    rng.shuffle(order)
    size = lambda i: max(len(p)+len(y) for p, y, *_ in prompts[i])
    for first in range(0, len(order), t.batch):
        update = order[first:first+t.batch]
        positions = sum(len(y) for i in update for _, y, *_ in prompts[i])

        def loss(group):
            items = [x for i in group for x in prompts[i]]
            terms, owner = batch(items)
            value = terms[-1].sum()/positions
            stats = {k: terms[n].detach().sum().item()/positions for n, k in ((0, "gap"), (1, "prior"), (2, "drift"))}
            if options["pair"]:
                pair = pair_terms(terms, owner, items, options["beta"]).sum()/len(update)
                stats["pair"] = pair.item()
                value = value+pair
            return value, stats

        records.append(updater.update(lambda budget: packs(update, size, budget, width=draws), loss))
        step = len(records)
        if step % 50 == 0 or step in (10, updates):
            recent = records[-50:]
            mean = {k: sum(r[k] for r in recent)/len(recent) for k in ("gap", "prior", "drift", "pair") if k in recent[0]}
            print(f"{args.job} {step}/{updates} " + " ".join(f"{k} {v:.4f}" for k, v in mean.items())
                  + f" {time.time()-begin:.0f}s", flush=True)
    held_batch = Batch(model, reference, held_data, held_starts, events, options, t.chunk)
    unseen = absorbed(held_batch, [x for group in held for x in group], t.tokens)
    print(f"{args.job} on unseen prompts: {unseen}", flush=True)
    if args.job == dense_candidates(cfg)[0]:
        scorer = Batch(model, reference, held_data, held_starts, events, options | {"shifts": True}, t.chunk)
        write_json(cfg.out/"logs"/"path_scores.json", path_scores(scorer, [x for g in held for x in g], t.tokens))
    summary = {"job": args.job, "sets": [name for name, _ in sets], "train_seed": cfg.train_seed, "start": str(start),
               "options": options, "prompts": len(prompts), "matched prompts": matched,
               "training tokens": sum(len(y) for group in prompts for _, y, *_ in group),
               "updates": len(records), "seconds": time.time()-begin, "unseen": unseen,
               "peak_gb": torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else None}
    # A later round starts from this checkpoint, so its weights keep full precision until then.
    middle = args.job.startswith(("tp_main_r", "tp_kd_r"))
    save(model, tok, cfg.out/"models"/args.job, dtype=torch.float32 if middle else torch.bfloat16,
         record=summary | {"records": records})
    write_json(cfg.out/"logs"/f"{args.job}.summary.json", summary)
    del model, reference, batch, held_batch, updater
    free()


if __name__ == "__main__":
    main()
