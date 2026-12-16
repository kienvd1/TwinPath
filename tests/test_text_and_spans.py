"""Shared events, aligned spans, data cleaning and answer conventions."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests.helpers import CORPUS, byte_bpe, config, QWEN_SPLIT
from twinpath import data, text
from twinpath.events import BYTE_OF, EventMap, event_probs
from twinpath.spans import align, totals


class EventsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.student, cls.teacher = byte_bpe(310), byte_bpe(360, QWEN_SPLIT)
        cls.stop = cls.student.convert_tokens_to_ids("<stop>")
        cls.events = EventMap(cls.student, cls.teacher, student_size=len(cls.student)+5, teacher_size=len(cls.teacher)+5,
                              student_stops=[cls.student.eos_token_id, cls.stop], teacher_stops=[cls.teacher.eos_token_id])

    def ids(self, words, ended=True):
        return self.student.encode(words, add_special_tokens=False)+([self.student.eos_token_id] if ended else [])

    def test_events_partition_both_vocabularies(self):
        e = self.events
        for tokens, table in ((e.student_tokens, e.student_event), (e.teacher_tokens, e.teacher_event)):
            for i, s in tokens.items():
                self.assertTrue(s.startswith(e.strings[table[i]]))
        self.assertEqual({int(e.student_event[i]) for i in (self.student.eos_token_id, self.stop)}, {e.eos})
        self.assertEqual(int(e.student_event[-1]), -1)   # rows beyond the tokenizer have no event
        self.assertEqual(int(e.student_event[self.student.convert_tokens_to_ids("<u>")]), -1)

    def test_event_probabilities_sum_to_one(self):
        e = self.events
        p = event_probs(torch.randn(3, len(e.teacher_event)), e.teacher_event, e.size)
        self.assertTrue(torch.allclose(p.sum(-1), torch.ones(3), atol=1e-5))

    def test_reading_aligns_at_equal_bytes(self):
        e = self.events
        for words in CORPUS:
            path = self.ids(words)
            answer, t, j = e.read(path)
            self.assertEqual(self.teacher.decode(answer[:-1], clean_up_tokenization_spaces=False), words)
            for a, b in zip(t, j):   # the same text has been read by both models
                self.assertEqual(e.raw(e.student_tokens, path[:a]), e.raw(e.teacher_tokens, answer[:b]))
            self.assertEqual((t[-1], j[-1]), (len(path)-1, len(answer)-1))   # both predict the end
            self.assertEqual(answer[-1], self.teacher.eos_token_id)

    def test_every_stop_token_ends_a_path_and_control_tokens_are_refused(self):
        path = self.ids("Hello world", ended=False)
        answer, _, _ = self.events.read(path+[self.stop])
        self.assertEqual(answer[-1], self.teacher.eos_token_id)
        answer, t, _ = self.events.read(path)   # cut at the horizon: no end, and no reading at the end of the text
        self.assertNotEqual(answer[-1], self.teacher.eos_token_id)
        self.assertLess(t[-1], len(path))
        self.assertIsNone(self.events.read(path+[self.student.convert_tokens_to_ids("<u>"), self.student.eos_token_id]))

    def test_incomplete_characters_end_the_comparison(self):
        path = self.ids("Café")[:-1]
        lengths = self.events.byte_lengths("student")
        cut = path[:-1]+[i for i in range(len(lengths)) if self.events.student_tokens.get(i) == chr(0xC3)][:1]
        found = self.events.read(cut)
        self.assertTrue(found is None or max(found[1]) < len(cut))

    def test_byte_lengths(self):
        lengths = self.events.byte_lengths("teacher")
        self.assertEqual(sum(lengths[i] for i in self.teacher.encode("Café 😀", add_special_tokens=False)), len("Café 😀".encode()))
        self.assertEqual(len(BYTE_OF), 256)


class SpansTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.student, cls.teacher = byte_bpe(310), byte_bpe(360, QWEN_SPLIT)
        cls.events = EventMap(cls.student, cls.teacher, student_size=len(cls.student), teacher_size=len(cls.teacher),
                              student_stops=[cls.student.eos_token_id], teacher_stops=[cls.teacher.eos_token_id])
        cls.sb, cls.tb = cls.events.byte_lengths("student"), cls.events.byte_lengths("teacher")

    def both(self, words):
        return text.answer_ids(self.student, words), text.answer_ids(self.teacher, words)

    def test_spans_cover_the_same_bytes(self):
        for words in CORPUS:
            s, t = self.both(words)
            ss, ts, count = align(s, t, self.sb, self.tb, 10**6)
            self.assertEqual((len(ss), len(ts)), (len(s), len(t)))
            for k in range(count-1):
                a = sum(self.sb[i] for i, x in zip(s, ss) if x == k)
                b = sum(self.tb[i] for i, x in zip(t, ts) if x == k)
                self.assertEqual(a, b)
            self.assertEqual((int(ss[-1]), int(ts[-1])), (count-1, count-1))
            self.assertEqual(int((ss == count-1).sum()), 1)   # the end tokens alone
            values = np.random.default_rng(0).normal(size=len(s))
            self.assertAlmostEqual(totals(values, ss, count).sum(), values.sum())
            self.assertAlmostEqual(totals(values, ss, count)[0], values[ss == 0].sum())

    def test_limit_keeps_whole_spans_and_drops_the_end(self):
        s, t = self.both("The answer is 42, because 6 times 7 is 42.")
        full = align(s, t, self.sb, self.tb, 10**6)
        for limit in range(1, max(len(s), len(t))+2):
            ss, ts, count = align(s, t, self.sb, self.tb, limit)
            self.assertLessEqual(max(len(ss), len(ts)), limit)
            self.assertTrue(np.array_equal(ss, full[0][:len(ss)]) and np.array_equal(ts, full[1][:len(ts)]))
            if limit < max(len(s), len(t)):
                self.assertLess(count, full[2])
        self.assertEqual(align(s, t, self.sb, self.tb, max(len(s), len(t)))[2], full[2])

    def test_different_bytes_are_an_error(self):
        s, t = self.both("Hello")
        with self.assertRaises(ValueError):
            align(s, text.answer_ids(self.teacher, "Hello!"), self.sb, self.tb, 100)
        align(s, t, self.sb, self.tb, 100)


def row(i, prompt="Why?", chosen="Because.", rejected="No idea.", scores=(5, 2), roles=("user", "assistant")):
    return {"prompt_id": str(i), "prompt": prompt, "score_chosen": scores[0], "score_rejected": scores[1],
            "chosen": [{"role": r, "content": c} for r, c in zip(roles, (prompt, chosen))],
            "rejected": [{"role": r, "content": c} for r, c in zip(roles, (prompt, rejected))]}


class DataTest(unittest.TestCase):
    def test_entry_point_prepares_the_requested_pair(self):
        with patch.object(data, "load") as load, patch.object(data, "prepare") as prepare:
            data.main(["--pair", "14b8b"])
            load.assert_called_once_with("14b8b")
            prepare.assert_called_once_with(load.return_value)

    def test_cleaning_rules(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = config(root)
            records = [row(0), row(1), row(2, "Benchmark?"), row(3, "Held out?"), row(4, "Empty?", chosen=" "),
                       row(5, "Same?", chosen="a", rejected="a"), row(6, "Control <eos>?"), row(7, "Long "*80),
                       row(8, "Tied?", scores=(3, 3)), row(9, "Accents: Café?"),
                       row(10, "Two turns?", roles=("assistant", "user"))]
            kept, why = data.clean(records, cfg, skip_ids={"2"}, skip_prompts={"Held out?"})
            self.assertEqual([r["id"] for r in kept], ["0", "8", "9"])
            self.assertEqual([r["tie"] for r in kept], [False, True, False])
            self.assertEqual(kept[2]["prompt"], "Accents: Café?")   # NFC
            self.assertEqual(sum(why.values()), len(records)-len(kept))
            self.assertEqual(why["repeated prompt"], 1)
            self.assertEqual(why["prompt too long"], 1)
            self.assertEqual(why["control token in text"], 1)

    def test_added_tokens_without_the_special_flag_are_control_tokens_too(self):
        """Qwen's <tool_call> is such a token. It has no bytes, so an answer that spells it cannot be aligned."""
        with tempfile.TemporaryDirectory() as root:
            cfg = config(root)
            student, teacher = text.tokenizer(cfg.student_sft), text.tokenizer(cfg.teacher)
            teacher.add_tokens(["<tool>"])
            self.assertNotIn(teacher.convert_tokens_to_ids("<tool>"), teacher.all_special_ids)
            self.assertTrue(text.spells_control(teacher, "Call <tool> now"))
            self.assertFalse(text.spells_control(student, "Call <tool> now"))
            self.assertFalse(text.spells_control(teacher, "Call a tool now"))
            records = [row(0), row(1, "Call <tool> now?"), row(2, "And then?", chosen="Use <tool>.")]
            kept, why = data.clean(records, cfg, skip_ids=set(), skip_prompts=set())
            self.assertEqual([r["id"] for r in kept], ["0"])
            self.assertEqual(why, {"control token in text": 2})

    def test_prompts_and_stops(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = config(root)
            tok = text.tokenizer(cfg.student_sft)
            ids = text.prompt_ids(tok, "Hi")
            self.assertEqual(tok.decode(ids), "<u>Hi<a>")
            self.assertEqual(set(text.stop_ids(cfg.student_sft)), {tok.eos_token_id, tok.convert_tokens_to_ids("<stop>")})
            self.assertTrue(text.spells_control(tok, "a <stop> b"))
            self.assertEqual(text.cut([1, 2, 3], 2), [1, 2])

    def test_packs_stay_in_the_budget(self):
        sizes = [5, 50, 7, 30, 30, 8, 1, 99]
        groups = list(text.packs(range(len(sizes)), sizes.__getitem__, 120, width=2))
        self.assertEqual(sorted(i for g in groups for i in g), list(range(len(sizes))))
        for g in groups:
            self.assertTrue(len(g) == 1 or max(sizes[i] for i in g)*2*len(g) <= 120)


if __name__ == "__main__":
    unittest.main()
