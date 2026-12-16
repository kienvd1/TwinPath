"""Span weights, preference losses, teacher readings, the TwinPath target and both trainers, on tiny models."""
import math
import random
import shutil
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from tests.helpers import CORPUS, checkpoints, config, rows, tiny, write_data
from twinpath import config as settings
from twinpath import analysis, dense, prefs, read, sample, score, weights
from twinpath.events import event_probs
from twinpath.lm import Updater, core, final_states, frozen, schedule, similar, trainable
from twinpath.spans import preference_weights
from twinpath.text import answer_ids, prompt_ids, stop_ids, tokenizer

CPU = torch.device("cpu")


def logps(path, prompt, answer):
    """Log probabilities of the answer tokens, computed directly."""
    model = frozen(path, CPU)
    ids = torch.tensor([prompt+answer])
    out = model(input_ids=ids).logits[0].float().log_softmax(-1)
    return torch.stack([out[len(prompt)-1+k, t] for k, t in enumerate(answer)]).double().numpy()


class TinyRun(unittest.TestCase):
    """A complete run on tiny models, without vLLM: every stage reads the files of the one before."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.cfg = config(cls.temp.name)
        cls.patched = settings.load
        for module in (score, prefs, weights, read, dense, sample):
            module.load = lambda pair, cfg=cls.cfg: cfg
        write_data(cls.cfg, train=rows(12, 1), cal=rows(2, 2), dev=rows(2, 3), test=rows(2, 4))
        for side in ("teacher", "student"):
            score.main(["--pair", "tiny", "--side", side, "--role", "sft"])
        for job in ("teacher_pos", "teacher_neg", "dpo", "dpo_neg"):
            prefs.main(["--pair", "tiny", "--job", job])
        for side, role in (("teacher", "pos"), ("teacher", "neg"), ("student", "pos"), ("student", "neg")):
            for shard in ("0/2", "1/2"):
                score.main(["--pair", "tiny", "--side", side, "--role", role, "--shard", shard])
        weights.main(["--pair", "tiny"])

    @classmethod
    def tearDownClass(cls):
        for module in (score, prefs, weights, read, dense, sample):
            module.load = cls.patched
        cls.temp.cleanup()

    def test_scores_match_a_direct_pass(self):
        cfg = self.cfg
        data = score.untied(cfg, "train")
        got = score.read_scores(cfg, "student", "pos", "train")
        tok = tokenizer(cfg.student_sft)
        for i in (0, 5):
            answer = answer_ids(tok, data[i]["rejected"])[:cfg.data.max_answer]
            want = logps(cfg.out/"models/dpo", prompt_ids(tok, data[i]["prompt"]), answer)
            np.testing.assert_allclose(got["rejected"][i], want, atol=1e-3)

    def test_test_odds_use_complete_untied_pairs_and_match_direct_scores(self):
        cfg = self.cfg
        test = settings.read_jsonl(cfg.out/"data/test.jsonl")
        pair = test[0] | {"chosen": "Good.", "rejected": "Bad."}
        try:
            write_data(cfg, test=[pair, pair | {"id": "tie", "tie": True},
                                  pair | {"id": "long", "chosen": "Hello world " * 100}])
            score.test_log_odds(cfg, ["sft", "dpo"])
            for name, path in (("sft", cfg.student_sft), ("dpo", cfg.out/"models/dpo")):
                got = settings.read_json(cfg.out/"judge/labels"/f"{name}.json")
                self.assertEqual(list(got), [pair["id"]])
                p, c, r = score.views(cfg, "student", [pair])[0]
                self.assertAlmostEqual(got[pair["id"]], logps(path, p, c).sum()-logps(path, p, r).sum(), places=4)
            self.assertEqual(analysis.label_agreement(cfg)[0][1], 1)
        finally:
            write_data(cfg, test=test)

    def test_weight_variants_match_a_direct_calculation(self):
        cfg, w = self.cfg, self.cfg.weights
        data = score.untied(cfg, "train")
        student, teacher = tokenizer(cfg.student_sft), tokenizer(cfg.teacher)
        events = weights.event_map(cfg)
        lengths = {side: events.byte_lengths(side) for side in ("student", "teacher")}
        lp = {(side, role): score.read_scores(cfg, side, role, "train") for side in ("teacher", "student")
              for role in ("sft", "pos", "neg")}
        pack = {v: np.load(cfg.out/"weights"/f"{v}.npz") for v in weights.VARIANTS}
        at = {v: {"chosen": 0, "rejected": 0} for v in weights.VARIANTS}
        for i, r in enumerate(data):
            for key, sign in (("chosen", 1), ("rejected", -1)):
                s, t = answer_ids(student, r[key]), answer_ids(teacher, r[key])
                # Spans from the definition: cut where both sides have consumed the same number of bytes.
                a, b, spans, used_s, used_t = 0, 0, [], [], []
                i_s = i_t = bytes_s = bytes_t = 0
                while i_s < len(s)-1 or i_t < len(t)-1:
                    if bytes_s <= bytes_t:
                        used_s.append(i_s); bytes_s += lengths["student"][s[i_s]]; i_s += 1
                    else:
                        used_t.append(i_t); bytes_t += lengths["teacher"][t[i_t]]; i_t += 1
                    if bytes_s == bytes_t:
                        spans.append((used_s, used_t)); used_s, used_t = [], []
                spans.append(([len(s)-1], [len(t)-1]))
                limit = cfg.data.max_answer
                kept = []
                for used_s, used_t in spans:
                    if used_s[-1] >= limit or used_t[-1] >= limit:
                        break
                    kept.append((used_s, used_t))
                T = lambda role, idx: sum(float(lp["teacher", role][key][i][k]) for k in idx)
                S = lambda role, idx: sum(float(lp["student", role][key][i][k]) for k in idx)
                clamp = lambda z: w.k*math.exp(sign*w.mu*min(max(z, w.low), w.high))
                span = {"origin": [clamp(T("pos", y)-T("neg", y)) for _, y in kept],
                        "student_est": [clamp(S("pos", x)-S("neg", x)) for x, _ in kept],
                        "teacher_student": [clamp(T("sft", y)-S("sft", x)) for x, y in kept]}
                span["average"] = [v/len(x) for v, (x, _) in zip(span["origin"], kept)]
                span["student_ref"] = span["origin"]
                token = [clamp(float(lp["student", "pos"][key][i][k])-float(lp["student", "neg"][key][i][k]))
                         for x, _ in kept for k in x]
                for v in weights.VARIANTS:
                    n = int(pack[v][f"{key}_n"][i])
                    got = pack[v][f"{key}_w"][at[v][key]:at[v][key]+n]
                    at[v][key] += n
                    ref = float(pack[v][f"{key}_ref"][i])
                    self.assertEqual(n, sum(len(x) for x, _ in kept))
                    if v == "random":
                        self.assertTrue((np.abs(got) < 1).all())
                        continue
                    want = token if v == "tisdpo" else [value for value, (x, _) in zip(span[v], kept) for _ in x]
                    np.testing.assert_allclose(got, want, rtol=1e-4)
                    if v == "tisdpo":
                        expected = sum(value*float(lp["student", "sft"][key][i][k]) for value, k in zip(want, [k for x, _ in kept for k in x]))
                    elif v == "student_ref":
                        expected = sum(value*S("sft", x) for value, (x, _) in zip(span[v], kept))
                    else:
                        expected = sum(value*T("sft", y) for value, (_, y) in zip(span[v], kept))
                    self.assertAlmostEqual(ref, expected, places=2)

    def test_dpo_starts_at_zero_margin_and_follows_the_dpo_gradient(self):
        cfg = self.cfg
        data, side = prefs.examples(cfg, "dpo")
        model = frozen(cfg.student_sft, CPU).requires_grad_(True)
        batch = [data[i] for i in (1, 4, 7)]
        margin, _ = prefs.margins(model, batch, .1)
        self.assertLess(margin.abs().max().item(), 1e-4)
        F.softplus(-margin).sum().backward()
        ours = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        total = 0.0
        for p, c, _, rc, r, _, rr in batch:
            for answer, reference, sign in ((c, rc, 1), (r, rr, -1)):
                out = model(input_ids=torch.tensor([p+answer])).logits[0].float().log_softmax(-1)
                total = total+sign*(sum(out[len(p)-1+k, t] for k, t in enumerate(answer))-reference)
        # At zero margin the DPO gradient is -beta/2 times the gradient of the summed log ratio differences.
        (-.05*total).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                torch.testing.assert_close(ours[n], p.grad, atol=1e-3, rtol=1e-2)
        self.assertEqual(side, "student")

    def test_light_weights_require_only_teacher_scores_and_match_full(self):
        path = self.cfg.out/"weights/origin.npz"
        with np.load(path) as archive:
            expected = dict(archive)
        with patch.object(weights, "read_scores", wraps=weights.read_scores) as read_scores:
            weights.main(["--pair", "tiny", "--origin-only"])
        self.assertEqual({call.args[1] for call in read_scores.call_args_list}, {"teacher"})
        with np.load(path) as archive:
            for key, values in expected.items():
                np.testing.assert_array_equal(archive[key], values)

    def test_reverse_swaps_the_answers(self):
        a, _ = prefs.examples(self.cfg, "dpo")
        b, _ = prefs.examples(self.cfg, "dpo_neg")
        self.assertEqual([x[1] for x in a], [x[4] for x in b])
        self.assertEqual([x[3] for x in a], [x[6] for x in b])

    def test_span_and_ctpd_controls_train_with_chosen_nll(self):
        cfg = self.cfg
        data, _ = prefs.examples(cfg, "tp_span")
        model = frozen(cfg.student_sft, CPU)
        m, nll = prefs.margins(model, data, cfg.student_pref.beta, nll=True)
        torch.testing.assert_close(m, torch.zeros_like(m), atol=2e-5, rtol=0)
        self.assertTrue(any(np.any(row[2] != 1) for row in data))
        ctpd, _ = prefs.examples(cfg, "ctpd_origin")
        control, _ = prefs.examples(cfg, "ctpd_nll")
        original, _ = prefs.margins(model, ctpd, cfg.student_pref.beta)
        baseline, same = prefs.margins(model, control, cfg.student_pref.beta, nll=True)
        torch.testing.assert_close(original, baseline, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(same, nll)
        for name in ("tp_span", "ctpd_nll", "ctpd_nll_lr2", "dpo_lr2"):
            prefs.main(["--pair", "tiny", "--job", name])
            record = settings.read_json(cfg.out/"logs"/f"{name}.summary.json")
            self.assertTrue(math.isfinite(record["final_loss"]))
            self.assertEqual(record["updates"], 6)
            if name.endswith("_lr2"):
                self.assertEqual(record["settings"]["lr"], cfg.control_lrs[1])

    def test_full_candidate_starts_from_the_dense_model_and_uses_it_as_reference(self):
        cfg = self.cfg
        main = cfg.out/"models/tp_main"
        if not main.exists():   # any trained student can stand in for the dense model
            shutil.copytree(cfg.out/"models/dpo", main)
        score.main(["--pair", "tiny", "--side", "student", "--role", "main"])
        full, side = prefs.examples(cfg, "tp_full")
        span, _ = prefs.examples(cfg, "tp_span")
        self.assertEqual(side, "student")
        for a, b in zip(full, span, strict=True):   # the same answers and weights, but another reference
            self.assertEqual((a[0], a[1], a[4]), (b[0], b[1], b[4]))
            np.testing.assert_array_equal(a[2], b[2])
            np.testing.assert_array_equal(a[5], b[5])
        self.assertTrue(any(a[3] != b[3] for a, b in zip(full, span)))
        margin, _ = prefs.margins(frozen(main, CPU), full, cfg.student_pref.beta)
        torch.testing.assert_close(margin, torch.zeros_like(margin), atol=2e-5, rtol=0)
        with patch.object(cfg.student_pref, "lr", 0.):   # without updates the result is the starting model
            prefs.main(["--pair", "tiny", "--job", "tp_full"])
        start, end = (frozen(cfg.out/"models"/name, CPU).state_dict() for name in ("tp_main", "tp_full"))
        for key in start:
            torch.testing.assert_close(end[key], start[key])

    def test_zero_teacher_weight_matches_dpo_nll_away_from_initialization(self):
        cfg = self.cfg
        with patch.object(cfg.span, "strength", 0.):
            span, _ = prefs.examples(cfg, "tp_span")
        control, _ = prefs.examples(cfg, "dpo_nll")
        model = frozen(cfg.out/"models/dpo", CPU)
        a = prefs.margins(model, span, cfg.student_pref.beta, nll=True)
        b = prefs.margins(model, control, cfg.student_pref.beta, nll=True)
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)

    def test_trained_models_prefer_the_chosen_answer_more(self):
        cfg = self.cfg
        for side, role, sign in (("teacher", "pos", 1), ("teacher", "neg", -1), ("student", "pos", 1), ("student", "neg", -1)):
            own, base = (score.read_scores(cfg, side, x, "train") for x in (role, "sft"))
            gain = np.mean([sign*((own["chosen"][i].sum()-base["chosen"][i].sum())
                                  -(own["rejected"][i].sum()-base["rejected"][i].sum())) for i in range(len(own["chosen"]))])
            self.assertGreater(gain, 0)

    def test_readings_and_dense_training_learn_the_target(self):
        cfg = self.cfg
        tok = tokenizer(cfg.student_sft)
        random.seed(0)
        train = settings.read_jsonl(cfg.out/"data/train.jsonl")
        order = list(range(len(train)))
        random.Random(cfg.seed).shuffle(order)
        texts = [CORPUS[k % len(CORPUS)] for k in range(40)]
        folder = cfg.out/"paths"
        size = -(-len(train)//(cfg.twinpath.rounds*cfg.twinpath.batch))*cfg.twinpath.batch
        ranges = [order[a:a+size] for a in range(0, len(order), size)]
        sets = {"r1": (ranges[0], 1, 0), "r2": (ranges[1], 1, 0), "pair": (ranges[0][:len(ranges[0])//2], 2, 0),
                "t1": (ranges[0], 1, 3), "t2": (ranges[1], 1, 3), "b1": (ranges[0], 1, 5),
                "b2": (ranges[1], 1, 5), "k2": (ranges[1], 1, 6)}
        for name, (index, draws, shift) in sets.items():
            lines = [{"id": train[i]["id"], "prompt": train[i]["prompt"],
                      "paths": [answer_ids(tok, texts[(i*draws+k+shift) % 40])[:cfg.twinpath.horizon]
                                for k in range(draws)]} for i in index]
            settings.write_jsonl(folder/f"{name}.jsonl", lines)
        settings.write_jsonl(folder/"cal.jsonl", [{"id": str(i), "prompt": f"Q{i}?", "paths": [answer_ids(tok, CORPUS[i])]}
                                                  for i in range(4)])
        states, graphs = read.final_states, []

        def observed(*args):
            out = states(*args)
            graphs.append(out.requires_grad)
            return out
        with patch.object(read, "final_states", observed):
            for name in (*sets, "k1", "cal"):
                for shard in ("0/2", "1/2"):
                    read.main(["--pair", "tiny", "--set", name, "--shard", shard])
        self.assertTrue(graphs and not any(graphs))   # a stored graph would fill the GPU with a real teacher
        self.check_reading(cfg, "r1")
        self.check_gradient(cfg)
        self.check_joined_sets(cfg, tok)
        for job in ("tp_a1", "tp_a3_kd", "tp_twin", "tp_twin_stop"):
            dense.main(["--pair", "tiny", "--job", job])
            learned = settings.read_json(cfg.out/"logs"/f"{job}.summary.json")["unseen"]
            self.assertTrue(math.isfinite(learned["gap"]) and learned["prior"] > 0, job)
        bounded = vars(cfg.twinpath.grid.tp_bounded)
        settings.write_json(cfg.out/"select.json", {"chosen": "tp_bounded", **bounded})
        for job in ("tp_joint", "tp_pair", "tp_main_r1", "tp_main"):
            dense.main(["--pair", "tiny", "--job", job])
        main = settings.read_json(cfg.out/"logs/tp_main.summary.json")
        for k in ("max_shift", "lr"):
            self.assertEqual(main["options"][k], bounded[k])
        records = settings.read_json(cfg.out/"models/tp_main/training.json")["records"]
        self.assertTrue(0 < max(r["lr"] for r in records) <= bounded["lr"])
        self.assertEqual((main["sets"], main["updates"]), (["r2"], len(ranges[1])))
        self.assertTrue((cfg.out/"models/tp_main/model.safetensors").exists())
        scores = settings.read_json(cfg.out/"logs/path_scores.json")
        self.assertEqual(len(scores["raw"]), 4)
        settings.write_json(cfg.out/"select.json", {"chosen": "tp_twin_stop", **vars(cfg.twinpath.grid.tp_twin_stop)})
        for job, used in (("tp_kd_r1", ["k1", "b1"]), ("tp_nll", ["t1"]), ("tp_main_r1", ["r1", "t1"]),
                          ("tp_main", ["r2", "t2"]), ("tp_kd", ["k2", "b2"])):
            dense.main(["--pair", "tiny", "--job", job])
            summary = settings.read_json(cfg.out/"logs"/f"{job}.summary.json")
            self.assertEqual((summary["sets"], summary["prompts"]), (used, len(ranges[used[0][1] == "2"])))
            self.assertEqual(summary["options"]["stop_anchor"], .5)
        main, control = [settings.read_json(cfg.out/f"models/{name}/training.json") for name in ("tp_main", "tp_kd")]
        self.assertEqual(control["start"], str(cfg.out/"models/tp_kd_r1"))
        self.assertEqual(control["options"], main["options"] | {"alpha": 0.})
        self.assertEqual([r["lr"] for r in control["records"]], [r["lr"] for r in main["records"]])
        for name in ("k1", "k2", "b1", "b2"):
            self.assertFalse(settings.read_json(cfg.out/f"reads/{name}.0of2.json")["adapted teacher"])
            data, _ = read.readings(cfg, name, len(ranges[0]))
            np.testing.assert_equal(data["p0"], data["p1"])
        before = settings.read_jsonl(folder/"b2.jsonl")
        settings.write_jsonl(folder/"b2.jsonl", before[:-1])
        subset, *_ = dense.load_sets(cfg, [("r2", True), ("t2", False)], tok, matched=True)
        self.assertEqual(len(subset), len(before)-1)
        settings.write_jsonl(folder/"b2.jsonl", before)

    def check_joined_sets(self, cfg, tok):
        """Sets joined by prompt keep every path with its own readings, and the direction of its divergence."""
        groups, data, starts = dense.load_sets(cfg, [("r1", True), ("t1", False)], tok)
        for name, at, reverse in (("r1", 0, True), ("t1", 1, False)):
            rows_ = settings.read_jsonl(cfg.out/"paths"/f"{name}.jsonl")
            own, begins = read.readings(cfg, name, len(rows_))
            for k, (row, group) in enumerate(zip(rows_, groups, strict=True)):
                prompt, path, number, flag = group[at]
                self.assertEqual((prompt, path, flag), (prompt_ids(tok, row["prompt"]), row["paths"][0], reverse))
                for key in ("t", "ids", "p0", "p1"):
                    np.testing.assert_array_equal(data[key][starts[number]:starts[number+1]], own[key][begins[k]:begins[k+1]])

    def test_teacher_answers_become_student_paths(self):
        cfg = self.cfg
        teacher, student = tokenizer(cfg.teacher), tokenizer(cfg.student_sft)
        first, last = sample.parts(cfg, sample.chosen_order(cfg))[0]
        count = last-first
        emoji = teacher.encode("One 🙂", add_special_tokens=False)
        special = [{"ids": teacher.encode("Cut here", add_special_tokens=False), "ended": False},
                   {"ids": emoji[:-1], "ended": False},                                    # half a character at the end
                   {"ids": [teacher.convert_tokens_to_ids("<u>"), *emoji, teacher.eos_token_id], "ended": True},
                   {"ids": [teacher.eos_token_id], "ended": True}]                          # nothing but the end
        found = [[special[i] if i < 4 else {"ids": answer_ids(teacher, CORPUS[i % len(CORPUS)]), "ended": True}]
                 for i in range(count)]
        given = []

        def fake(model, prompts, **options):
            given.append((model, len(prompts), options["adapter"]))
            return found
        with patch.object(sample, "generate", fake):
            for name in ("t1", "b1"):
                sample.main(["--pair", "tiny", "--set", name])
        self.assertEqual(given, [(cfg.teacher, count, cfg.out/"adapters/teacher_pos"), (cfg.teacher, count, None)])
        lines = settings.read_jsonl(cfg.out/"paths/t1.jsonl")
        self.assertEqual(len(lines), count-2)   # a control token and an empty answer cannot be carried over
        texts = [student.decode(r["paths"][0], clean_up_tokenization_spaces=False) for r in lines]
        self.assertEqual(texts[:3], ["Cut here", "One ", CORPUS[4]+"<eos>"])
        self.assertEqual(settings.read_json(cfg.out/"paths/t1.info.json")["unreadable"], 2)

    def check_gradient(self, cfg):
        """A small step along the gradient lowers the loss by the predicted amount, so training moves towards q."""
        reference, model = frozen(cfg.student_sft, CPU), frozen(cfg.student_sft, CPU).requires_grad_(True)
        for options in ({"alpha": 3.0, "kd": 0.0}, {"alpha": 1.0, "kd": 1.0},
                        {"alpha": 1.0, "kd": 1.0, "divergence": "reverse"},
                        {"alpha": 1.0, "kd": 1.0, "divergence": "reverse", "paths": "twin"},
                        {"alpha": 1.0, "kd": 1.0, "paths": "teacher", "nll": True}):
            options |= {"joint": False, "floor": 1e-4}
            prompts, data, starts = dense.load_sets(cfg, dense.sets_of(options, 1), tokenizer(cfg.student_sft))
            batch = dense.Batch(model, reference, data, starts, read.event_map(cfg), options, 64)
            items = [x for group in prompts[:4] for x in group]
            mean = lambda: batch(items)[0][-1].mean()
            model.zero_grad(set_to_none=True)
            loss = mean()
            self.assertGreater(loss.item(), 0)
            loss.backward()
            params = [p for p in model.parameters() if p.grad is not None]
            squared = sum(p.grad.square().sum() for p in params).item()
            step = .002*loss.item()/squared   # small enough that curvature does not matter
            with torch.no_grad():
                for p in params:
                    p -= step*p.grad
                lowered = loss.item()-mean().item()
                for p in params:
                    p += step*p.grad
            self.assertAlmostEqual(lowered/(.002*loss.item()), 1.0, delta=.2)

    def check_reading(self, cfg, name):
        """Stored teacher probabilities equal those of a direct pass, and the taken and stop events are always stored."""
        rows_ = settings.read_jsonl(cfg.out/"paths"/f"{name}.jsonl")
        data, starts = read.readings(cfg, name, len(rows_))
        events = read.event_map(cfg)
        teacher = tokenizer(cfg.teacher)
        sft, dpo = frozen(cfg.teacher, CPU), frozen(cfg.teacher, CPU, cfg.out/"adapters/teacher_pos")
        for k in (0, len(rows_)-1):
            a, b = starts[k], starts[k+1]
            answer, t, j = events.read(rows_[k]["paths"][0])
            self.assertEqual(data["t"][a:b].tolist(), t)
            prompt = prompt_ids(teacher, rows_[k]["prompt"])
            ids = torch.tensor([prompt+answer])
            with torch.no_grad():
                p0, p1 = (event_probs(m(input_ids=ids).logits[0, [len(prompt)-1+x for x in j]], events.teacher_event,
                                      events.size) for m in (sft, dpo))
            stored = torch.from_numpy(data["ids"][a:b].astype(np.int64))
            for want, got in ((p0, data["p0"][a:b]), (p1, data["p1"][a:b])):
                np.testing.assert_allclose(want.gather(1, stored).numpy(), got.astype(np.float32), atol=2e-3)
            taken = events.student_event[torch.tensor(rows_[k]["paths"][0])[t]]
            self.assertTrue(bool((stored == taken[:, None]).any(1).all() and (stored == events.eos).any(1).all()))
            top = torch.maximum(p0, p1).topk(8, -1).indices
            self.assertTrue(all(set(x.tolist()) <= set(y.tolist()) for x, y in zip(top, stored)))


class TargetTest(unittest.TestCase):
    def test_bounded_evidence_preserves_shared_prefix_stop_and_unaligned_tail(self):
        # Two student tokens form each teacher span. The common prefix ends inside the first one.
        student, teacher = [1,1,1,1,1,1,0], [2,2,2,0]
        sizes = np.array([0,1,2])
        def weights(sign, limit, change):
            return preference_weights(student, teacher, sizes, sizes, np.zeros(4), change, sign=sign,
                                      prefix=1, limit=limit, strength=.25, scale=.3)
        change = np.array([10., 3., -3., 5.])
        w = weights(1, 7, change)
        self.assertTrue(np.all(w[:2] == 1) and w[-1] == 1)
        self.assertTrue(np.all(w[2:4] > 1) and np.all(w[4:6] < 1))
        self.assertTrue(np.all((w >= .5) & (w <= 1.5)))
        self.assertAlmostEqual(w.sum(), 7.)
        np.testing.assert_allclose(w + weights(-1, 7, change), 2.)
        np.testing.assert_allclose(weights(1, 7, np.zeros(4)), 1.)
        np.testing.assert_allclose(weights(1, 5, change), 1.)

    def setUp(self):
        torch.manual_seed(0)
        self.size, self.eos = 12, 11
        self.event = torch.tensor([*range(11), 11, 11, 3])   # token 13 shares event 3, tokens 11 and 12 both stop
        self.stop = self.event == self.eos

    def stored(self, p0, p1):
        ids = torch.arange(self.size).expand(len(p0), -1)
        return ids, p0, p1

    def tilt(self, base, p0, p1, **options):
        ids, p0, p1 = self.stored(p0, p1)
        return dense.tilted(base, ids, p0, p1, self.event, self.stop, self.size, self.eos, **options)

    def random(self, n=50):
        base = torch.randn(n, 14).log_softmax(-1)
        p0, p1 = torch.randn(n, 12).mul(1.5).softmax(-1), torch.randn(n, 12).mul(1.5).softmax(-1)
        return base, p0, p1

    def test_joint_target_is_the_normalized_tilt(self):
        base, p0, p1 = self.random()
        for kd in (0.0, 0.7):
            got = self.tilt(base, p0, p1, alpha=2.0, kd=kd, floor=1e-4, joint=True)
            mass = torch.zeros(len(base), 12).index_add_(1, self.event, base.exp())
            tilt = 2*((p1+1e-4)/(p0+1e-4)).log()+kd*((p0+1e-4).log()-(mass+1e-4).log())
            torch.testing.assert_close(got, (base+tilt[:, self.event]).log_softmax(-1), atol=1e-4, rtol=1e-4)

    def test_split_target_keeps_the_teachers_stopping_decision(self):
        base, p0, p1 = self.random()
        got = self.tilt(base, p0, p1, alpha=2.0, kd=0.0, floor=1e-4, joint=False)
        torch.testing.assert_close(got.exp().sum(-1), torch.ones(len(base)), atol=1e-5, rtol=0)
        own, go = base.exp(), ~self.stop
        stop = own[:, self.stop].sum(-1)
        move = 2*(((p1[:, 11]+1e-4)/(p0[:, 11]+1e-4)).log()-((1-p1[:, 11]+1e-4)/(1-p0[:, 11]+1e-4)).log())
        want = torch.sigmoid(torch.logit(stop)+move)
        torch.testing.assert_close(got.exp()[:, self.stop].sum(-1), want, atol=1e-4, rtol=1e-3)
        joint = self.tilt(base, p0, p1, alpha=2.0, kd=0.0, floor=1e-4, joint=True)
        torch.testing.assert_close((got[:, go]-got[:, go].logsumexp(-1, keepdim=True)),
                                   (joint[:, go]-joint[:, go].logsumexp(-1, keepdim=True)), atol=1e-3, rtol=1e-3)

    def test_equal_stopping_is_preserved_where_joint_normalization_shrinks_it(self):
        """The counterexample of the method's review: both teachers stop with probability 0.1."""
        self.event, self.stop = torch.tensor([0, 1, 2]), torch.tensor([True, False, False])
        self.size, self.eos = 3, 0
        base = torch.tensor([[.1, .45, .45]]).log()
        p0, p1 = torch.tensor([[.1, .45, .45]]), torch.tensor([[.1, .81, .09]])
        split = self.tilt(base, p0, p1, alpha=3.0, kd=0.0, floor=1e-9, joint=False).exp()
        joint = self.tilt(base, p0, p1, alpha=3.0, kd=0.0, floor=1e-9, joint=True).exp()
        self.assertAlmostEqual(split[0, 0].item(), .1, places=4)
        self.assertAlmostEqual(joint[0, 0].item(), .1/(.1+.45*1.8**3+.45*.2**3), places=4)
        torch.testing.assert_close(split[0, 1:]/split[0, 1:].sum(), joint[0, 1:]/joint[0, 1:].sum())

    def test_stop_anchor_preserves_conditional_distribution(self):
        base, p0, p1 = self.random(12)
        options = dict(alpha=1., kd=1., floor=1e-4, joint=False)
        plain = self.tilt(base, p0, p1, **options).exp()
        mixed = self.tilt(base, p0, p1, stop_anchor=.5, **options).exp()
        torch.testing.assert_close(mixed.sum(1), torch.ones(len(base)))
        torch.testing.assert_close(mixed[:, self.stop].sum(1), .5*(plain+base.exp())[:, self.stop].sum(1))
        for mask in (self.stop, ~self.stop):
            normalize = lambda v: v[:, mask]/v[:, mask].sum(1, keepdim=True)
            torch.testing.assert_close(normalize(mixed), normalize(plain))

    def test_unlisted_events_count_as_unchanged(self):
        base, p0, p1 = self.random(4)
        ids = torch.stack([torch.tensor([11, 0, 1]) for _ in range(4)])
        got = dense.tilted(base, ids, p0.gather(1, ids), p1.gather(1, ids), self.event, self.stop, self.size, self.eos,
                           alpha=1.0, kd=0.0, floor=1e-4, joint=True)
        d = ((p1+1e-4)/(p0+1e-4)).log()
        d[:, 2:11] = 0
        torch.testing.assert_close(got, (base+d[:, self.event]).log_softmax(-1), atol=1e-4, rtol=1e-4)

    def test_kd_preserves_reference_odds_in_the_unlisted_mass(self):
        event = torch.arange(4)
        base = torch.tensor([[.1, .2, .3, .4]]).log()
        for joint in (False, True):
            got = dense.tilted(base, torch.tensor([[0, 3]]), torch.tensor([[.1, .6]]), torch.tensor([[.2, .2]]),
                               event, event == 3, 4, 3, alpha=1., kd=1., floor=1e-9, joint=joint)
            torch.testing.assert_close(got.exp(), torch.tensor([[.2, .24, .36, .2]]))

    def test_bounded_tilt_limits_both_stop_and_continuation(self):
        base = torch.full((1, 3), 1/3).log()
        event = torch.arange(3)
        got = dense.tilted(base, event[None], torch.tensor([[.001, .998, .001]]), torch.tensor([[.5, .001, .499]]),
                           event, event == 2, 3, 2, alpha=1., kd=0., floor=1e-4, joint=False, max_shift=1.5)
        self.assertAlmostEqual((got[0, 0]-got[0, 1]).item(), 3., places=5)
        self.assertAlmostEqual((torch.logit(got[0, 2].exp())-torch.logit(base[0, 2].exp())).item(), 1.5, places=5)

    def test_pair_loss_is_stationary_at_the_scaled_score(self):
        goal, base = torch.tensor([1.0, -.5, .3, .8, 2.0]), torch.tensor([.1, .2, -.3, 0., 1.])
        items = [([1], None), ([1], None), ([2], None), ([3], None), ([3], None)]   # the second prompt has one answer
        zero = torch.zeros(5)
        for logp, still in ((goal.clone(), True), (base.clone(), False)):
            logp.requires_grad_(True)
            loss = dense.pair_terms((zero, zero, zero, logp, base, goal), torch.arange(5), items, .1)
            self.assertEqual(len(loss), 2)
            loss.sum().backward()
            self.assertEqual(logp.grad.abs().max().item() < 1e-7, still)
            self.assertEqual(logp.grad[2].item(), 0)
            if not still:   # the preferred answer of a prompt becomes more likely
                self.assertTrue(logp.grad[0] < 0 < logp.grad[1] and logp.grad[3] > 0 > logp.grad[4])


def exact(model):
    """The model in double precision throughout, where two ways to compute the same gradient agree to many digits on
    any machine. Llama's norm computes in single precision whatever its input, and a gradient that is summed before
    the norm (a shared prompt) then rounds differently from one that is summed after it (one copy per answer)."""
    def forward(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight*(hidden_states*torch.rsqrt(variance+self.variance_epsilon))
    for module in model.modules():
        if type(module).__name__.endswith("RMSNorm"):
            module.forward = types.MethodType(forward, module)
    return model.double()


class ForwardTest(unittest.TestCase):
    def test_sequences_of_similar_length_share_a_forward_pass(self):
        lengths = [600, 40, 580, 50, 45, 610]
        self.assertEqual(similar(lengths, 100), [[0, 2, 5], [1, 3, 4]])
        self.assertEqual(similar(lengths, 10**6), [[0, 1, 2, 3, 4, 5]])   # a split must save more than it costs
        self.assertEqual(similar([7, 7, 7], 1), [[0, 1, 2]])
        self.assertEqual(similar([9], 1), [[0]])
        rng = random.Random(0)
        for _ in range(50):   # never worse than one forward pass, and every sequence exactly once
            lengths = [rng.randrange(1, 700) for _ in range(rng.randrange(1, 40))]
            cost = rng.choice([1, 64, 2048])
            groups = similar(lengths, cost)
            self.assertEqual(sorted(i for g in groups for i in g), list(range(len(lengths))))
            padded = sum(max(lengths[i] for i in g)*len(g)+cost for g in groups)
            self.assertLessEqual(padded, max(lengths)*len(lengths)+cost)

    def test_states_and_gradients_do_not_depend_on_the_split(self):
        rng = random.Random(0)
        sequences = [[rng.randrange(60) for _ in range(n)] for n in (30, 4, 28, 5, 6, 31, 17)]
        rows = [i for i, s in enumerate(sequences) for _ in s][::-1]   # positions in any order
        columns = [k for s in sequences for k in range(len(s))][::-1]
        self.assertGreater(len(similar([len(s) for s in sequences], 1)), 2)
        found = []
        for cost in (10**9, 1):
            # The order of the additions depends on the shape of a pass and on the machine.
            model = exact(tiny(60, 16, 3, 1).train())
            states = final_states(model, sequences, rows, columns, cost)
            (states*torch.linspace(-1, 1, states.numel(), dtype=states.dtype).reshape(states.shape)).sum().backward()
            # The output layer comes after these states, so it has no gradient here.
            found.append((states.detach(), torch.cat([p.grad.flatten() for p in model.model.parameters()])))
        self.assertEqual(found[0][0].shape, (len(rows), 16))
        torch.testing.assert_close(found[1][0], found[0][0], rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(found[1][1], found[0][1], rtol=1e-9, atol=1e-9)
        self.assertGreater(found[0][1].abs().max().item(), 1e-3)


class SharedPromptTest(unittest.TestCase):
    """The answers of one prompt are computed behind a single copy of the prompt."""

    def setUp(self):
        rng = random.Random(1)
        draw = lambda n: [rng.randrange(60) for _ in range(n)]
        prompts = [draw(9), draw(4), draw(13), draw(6)]
        self.items = [(prompts[0], draw(7)), (prompts[0], draw(3)), (prompts[1], draw(11)), (prompts[2], draw(2)),
                      (prompts[2], draw(9)), (prompts[2], draw(5)), (list(prompts[0]), draw(4)), (prompts[3], draw(1))]
        self.sequences = [p+y for p, y in self.items]
        self.stems = [len(p) for p, _ in self.items]
        # Every position from the last prompt token on, as the trainers read them, in a mixed order.
        places = [(i, k) for i, (p, y) in enumerate(self.items) for k in range(len(p)-1, len(p)+len(y))]
        random.Random(2).shuffle(places)
        self.rows, self.columns = [i for i, _ in places], [k for _, k in places]

    def run_once(self, stems, cost, attention=None):
        model, computed = exact(tiny(60, 16, 3, 1).train()), []
        if attention:
            model.config._attn_implementation = attention
        model.model.embed_tokens.register_forward_hook(lambda module, inputs, output: computed.append(inputs[0].numel()))
        states = final_states(model, self.sequences, self.rows, self.columns, cost, stems)
        (states*torch.linspace(-1, 1, states.numel(), dtype=states.dtype).reshape(states.shape)).sum().backward()
        return states.detach(), torch.cat([p.grad.flatten() for p in model.model.parameters()]), sum(computed)

    def test_states_and_gradients_equal_those_of_separate_sequences(self):
        apart = self.run_once(None, 10**9)
        for cost in (10**9, 1):
            shared = self.run_once(self.stems, cost)
            torch.testing.assert_close(shared[0], apart[0], rtol=1e-9, atol=1e-9)
            torch.testing.assert_close(shared[1], apart[1], rtol=1e-9, atol=1e-9)
        self.assertGreater(apart[1].abs().max().item(), 1e-3)

    def test_attention_that_cannot_read_the_mask_computes_every_sequence_apart(self):
        # Only PyTorch's scaled dot-product attention takes a mask of booleans. The others add the mask to the scores.
        apart, shared = self.run_once(None, 10**9, "eager"), self.run_once(self.stems, 10**9, "eager")
        torch.testing.assert_close(shared[0], apart[0], rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(shared[1], apart[1], rtol=1e-9, atol=1e-9)
        self.assertEqual(shared[2], apart[2])

    def test_a_shared_prompt_is_computed_once(self):
        longest = max(map(len, self.sequences))
        self.assertEqual(self.run_once(None, 10**9)[2], longest*len(self.sequences))
        # Four prompts are left, the one repeated as a copy included. With every length in a pass of its own, no padding:
        real = sum(len(p) for p in {tuple(p) for p, _ in self.items})+sum(len(y) for _, y in self.items)
        self.assertEqual(self.run_once(self.stems, 0)[2], real)

    def test_answer_log_probabilities_match_a_direct_pass(self):
        from twinpath.lm import token_logps
        model = tiny(60, 16, 3, 1)
        with torch.no_grad():
            found, owner = token_logps(model, self.items)
            for i, (prompt, answer) in enumerate(self.items):
                out = model(input_ids=torch.tensor([prompt+answer])).logits[0].float().log_softmax(-1)
                direct = torch.stack([out[len(prompt)-1+k, t] for k, t in enumerate(answer)])
                torch.testing.assert_close(found[owner == i], direct, rtol=1e-4, atol=1e-5)


class UpdaterTest(unittest.TestCase):
    def test_schedule(self):
        self.assertAlmostEqual(schedule(0, 100, .05), .2)
        self.assertAlmostEqual(schedule(4, 100, .05), 1.0)
        self.assertAlmostEqual(schedule(99, 100, .05), .5*(1+math.cos(math.pi*94/95)))

    def test_a_smaller_budget_gives_the_same_update(self):
        values = torch.nn.Linear(3, 1, bias=False)
        from types import SimpleNamespace
        options = SimpleNamespace(optimizer="adamw", lr=.1, weight_decay=0.0, tokens=4096, warmup=0.0, max_grad_norm=1.0)
        data = torch.randn(8, 3)
        results = []
        for fail in (False, True):
            model = torch.nn.Linear(3, 1, bias=False)
            model.load_state_dict(values.state_dict())
            updater = Updater(model, options, 10)
            calls = []

            def loss(group):
                calls.append(len(group))
                if fail and len(group) > 3:   # the full batch does not fit
                    raise torch.cuda.OutOfMemoryError("test")
                return model(data[group]).square().sum()/8, {}
            updater.update(lambda budget: torch.arange(8).split(8 if budget == 4096 else 3), loss)
            results.append(model.weight.detach().clone())
            if fail:
                self.assertEqual(updater.budget, 2048)
        torch.testing.assert_close(*results)

    def test_automatic_checkpointing_is_off_until_memory_runs_short(self):
        with tempfile.TemporaryDirectory() as root:
            student, _ = checkpoints(root)
            self.assertFalse(trainable(student, CPU, checkpointing=False).is_gradient_checkpointing)
            self.assertFalse(trainable(student, CPU, checkpointing="auto").is_gradient_checkpointing)
            self.assertTrue(trainable(student, CPU, checkpointing=True).is_gradient_checkpointing)
            for other in (1, 0, "true", None):   # 1 equals True, and would switch nothing on
                with self.assertRaises(ValueError):
                    trainable(student, CPU, checkpointing=other)

    def test_automatic_checkpointing_starts_when_a_quarter_of_the_budget_does_not_fit(self):
        from types import SimpleNamespace
        options = SimpleNamespace(optimizer="adamw", lr=.1, weight_decay=0.0, tokens=4096, warmup=0.0, max_grad_norm=1.0,
                                  checkpointing="auto")
        ids = torch.randint(0, 50, (8, 6), generator=torch.Generator().manual_seed(0))
        found = {}
        for fits in (4096, 1024, 0):   # the largest budget that fits while every activation is kept
            model = exact(tiny(50, 16, 0, 1).train())   # the micro-batches differ
            updater = Updater(model, options, 10)

            def loss(group):
                if not model.is_gradient_checkpointing and updater.budget > fits:
                    raise torch.cuda.OutOfMemoryError("test")
                return model(input_ids=ids[group]).logits.logsumexp(-1).sum()/8, {}
            updater.update(lambda budget: torch.arange(8).split(8 if budget == 4096 else 3), loss)
            found[fits] = (model.is_gradient_checkpointing, updater.budget)
            gradient = torch.cat([p.grad.flatten() for p in model.parameters()])
            torch.testing.assert_close(gradient, found.setdefault("gradient", gradient), rtol=1e-9, atol=1e-9)
            self.assertGreater(gradient.abs().max().item(), 1e-3)
        # Two halvings are cheaper than recomputing every layer. After that, checkpointing brings the full budget back.
        self.assertEqual((found[4096], found[1024], found[0]), ((False, 4096), (False, 1024), (True, 4096)))

    def test_checkpointing_switched_on_late_keeps_the_gradient_of_an_adapter(self):
        from types import SimpleNamespace
        options = SimpleNamespace(optimizer="adamw", lr=.1, weight_decay=0.0, tokens=4096, warmup=0.0, max_grad_norm=1.0,
                                  checkpointing="auto")
        ids = torch.randint(0, 50, (4, 6), generator=torch.Generator().manual_seed(0))
        with tempfile.TemporaryDirectory() as root:
            _, teacher = checkpoints(root)
            gradients = []
            for fits in (True, False):
                torch.manual_seed(0)   # the same random adapter both times
                model = trainable(teacher, CPU, rank=4, checkpointing="auto")
                updater = Updater(model, options, 10)

                def loss(group):
                    if not fits and not core(model).is_gradient_checkpointing:
                        raise torch.cuda.OutOfMemoryError("test")
                    return model(input_ids=ids[group]).logits.float().logsumexp(-1).sum()/4, {}
                updater.update(lambda budget: [torch.arange(4)], loss)
                self.assertEqual(core(model).is_gradient_checkpointing, not fits)
                gradients.append(torch.cat([p.grad.flatten() for p in updater.params]))
            torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-4, atol=1e-6)
            self.assertGreater(gradients[0].abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
