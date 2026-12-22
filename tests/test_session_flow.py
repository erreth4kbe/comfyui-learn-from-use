"""Session / queue behaviour without ComfyUI, a GPU or a model (ComfyUI modules and the trainer are stubbed).

Run with ComfyUI's Python from the repository root:  python -m unittest discover -s tests
"""

import json
import logging
import os
import shutil
import sys
import tempfile
import types
import unittest

import torch
from safetensors.torch import save_file

WORK = tempfile.mkdtemp(prefix="lfu_test_")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_paths = types.ModuleType("folder_paths")
_paths.get_user_directory = lambda: WORK
_paths.get_temp_directory = lambda: WORK
_paths.get_save_image_path = lambda prefix, out, w, h: (WORK, prefix, 0, "", prefix)
sys.modules["folder_paths"] = _paths

_comfy_nodes = types.ModuleType("nodes")
_comfy_nodes.common_ksampler = lambda *a, **k: ({"samples": a[8]["samples"].clone()},)
sys.modules["nodes"] = _comfy_nodes

import lfu  # noqa: E402

trainer = types.ModuleType("lfu.trainer")
trainer.strip_lfu_lora = lambda m: m
trainer.build_base_model = lambda m: m
trainer.build_inference_model = lambda m, *a: m
sys.modules["lfu.trainer"] = trainer
lfu.trainer = trainer

from lfu import nodes as N  # noqa: E402
from lfu import session as S  # noqa: E402


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)
    shutil.rmtree(WORK, ignore_errors=True)


class _VAE:
    def decode(self, x):
        return torch.zeros(1, 16, 16, 3)


COND = [[torch.zeros(1, 2, 2), {}]]
MASK = torch.ones(16, 16)


def feedback_run(name, tag=None, images=True):
    """One execution of the feedback node; images=False = the panel's refine run (its links are dropped)."""
    kw = {}
    if images:
        kw = {"images": torch.zeros(1, 16, 16, 3), "latent": {"samples": torch.zeros(1, 4, 2, 2)}, "positive": COND}
    png = {"workflow": {}} if tag is None else {"workflow": {}, N.REFINE_TAG: tag}
    return N.LearnFromUseFeedback().register(session={"session": name, "lora_version": 0}, model=object(), vae=_VAE(),
                                             refine_settings="manual", extra_pnginfo=png, **kw)["ui"]


def pending(sess, *ids):
    sess.register_pending([S.PendingSample(i, torch.zeros(1, 4, 2, 2), COND, 0, 0, (16, 16), 0.0) for i in ids])


def main_run(name, train):
    """One execution of the main node with `train(session)` in place of the trainer."""
    trainer.train = lambda model, sess, **kw: train(sess)
    N.LearnFromUse().run(object(), name, True, 1.0, 10, 3e-4, 16, "sft", 5.0, 4)


def changed(**kw):
    return N.LearnFromUse.IS_CHANGED(**kw)


class RefineRequests(unittest.TestCase):
    def test_generation_in_between_keeps_its_images(self):
        first = feedback_run("refine")["lfu_samples"][0]["sample_id"]
        sess = S.get_session("refine")
        tag = sess.set_refine_request(first, MASK, 1, tagged=True)
        self.assertIn("lfu_samples", feedback_run("refine"))
        self.assertNotIn(first, sess.pending)

        second = next(iter(sess.pending))
        a = sess.set_refine_request(second, MASK, 1, tagged=True)
        b = sess.set_refine_request(second, MASK, 2, tagged=True)
        for version in (a, b):      # two queued corrections: each run gets its own
            self.assertEqual(feedback_run("refine", version, images=False)["lfu_refine"][0]["sample_id"], second)
        # the first sample is gone by now, and a request can only be taken once: a message, not an empty panel
        for version in (tag, a):
            self.assertIn("lfu_refine_message", feedback_run("refine", version, images=False))

    def test_untagged_request_is_taken_by_the_next_run(self):
        sid = feedback_run("script")["lfu_samples"][0]["sample_id"]
        S.get_session("script").set_refine_request(sid, MASK, 1)
        self.assertIn("lfu_refine", feedback_run("script"))
        self.assertIn("lfu_samples", feedback_run("script"))


class SessionNames(unittest.TestCase):
    def test_names(self):
        self.assertIsNot(S.get_session("고양이"), S.get_session("강아지"))
        self.assertEqual(S.sanitize_name("my-session_1.2"), "my-session_1.2")
        self.assertEqual(S.sanitize_name("../a b/c:d"), "_a_b_c_d")
        self.assertEqual(S.sanitize_name(None), "default")
        self.assertEqual(S.sanitize_name("\u1100\u1161"), "\uac00")     # decomposed and composed Hangul are one name


class CacheKey(unittest.TestCase):
    def test_linked_inputs_notice_feedback(self):
        sess = S.get_session("linked")
        pending(sess, "a", "b")
        for i, kw in (("a", {"session": None}), ("b", {"session": "linked", "storage_dir": None})):
            before = changed(**kw)
            self.assertEqual(before, changed(**kw))
            sess.rate(i, "like", "", None)
            self.assertNotEqual(before, changed(**kw))

    def test_cancel_before_a_run_keeps_the_cache(self):
        sess = S.get_session("cancel")
        pending(sess, "a")
        before = changed(session="cancel")
        sess.rate("a", "like", "", None)
        sess.unrate("a")
        self.assertEqual(before, changed(session="cancel"))

    def test_rating_after_a_late_cancel_is_noticed(self):
        for kw in ({"session": "late"}, {"session": None}):
            sess = S.get_session("late")
            pending(sess, "a", "b")
            sess.rate("a", "like", "", None)
            ran = changed(**kw)
            sess.unrate("a")            # e.g. the run failed or was interrupted: still untrained
            sess.rate("b", "like", "", None)
            self.assertNotEqual(ran, changed(**kw))
            sess.unrate("b")


class DuringTraining(unittest.TestCase):
    def test_samples_in_training_are_locked(self):
        sess = S.get_session("busy")
        pending(sess, "a", "b")
        sess.rate("a", "like", "", None)
        calls = []

        def train(s):
            calls.append(s.begin_training())
            for change in (lambda: sess.unrate("a"), lambda: sess.set_mask("a", MASK)):
                with self.assertRaises(ValueError):
                    change()
            sess.rate("b", "like", "", None)     # not part of this run: still free
            sess.unrate("b")
            raise RuntimeError("interrupted")

        with self.assertRaises(RuntimeError):
            main_run("busy", train)
        self.assertEqual(calls, [["a"]])
        sess.unrate("a")                         # the failed run released it

    def test_dislike_view_shares_the_lock(self):
        sess = S.get_session("busy2")
        pending(sess, "d")
        sess.rate("d", "dislike", "", None)
        sess.dislike.begin_training()
        self.assertEqual(sess.training_ids, {"d"})
        sess.end_training()
        self.assertEqual(sess.dislike.training_ids, set())


class Restore(unittest.TestCase):
    def make(self, name, good, broken, state=None):
        d = os.path.join(S.default_root_dir(), name)
        os.makedirs(os.path.join(d, "lora"))
        for v in good:
            save_file({"m.lora_up.weight": torch.full((1,), float(v))}, os.path.join(d, "lora", f"lfu_{v:04d}.safetensors"))
        for v in broken:
            with open(os.path.join(d, "lora", f"lfu_{v:04d}.safetensors"), "wb") as f:
                f.write(b"broken")
        if state is not None:
            torch.save({"lora_version": state, "optimizer": {"x": 1}, "rank": 16}, os.path.join(d, "state.pt"))
        with open(os.path.join(d, "index.json"), "w", encoding="utf-8") as f:
            json.dump({"feedback_version": 3, "items": {}}, f)
        return S.get_session(name)

    def test_newest_readable_snapshot_is_used(self):
        s = self.make("r1", good=(3, 4), broken=(5, 6), state=6)
        self.assertEqual(s.lora_sd["m.lora_up.weight"].item(), 4.0)
        self.assertEqual(s.lora_version, 6)
        self.assertIsNone(s.opt_state)           # belongs to the unreadable v6

        # the next save must survive pruning and win on the next start
        s.keep_snapshots, s.lora_version = 1, s.lora_version + 1
        s.params = {"m.lora_up.weight": torch.full((1,), 7.0)}
        s.save_snapshot()
        self.assertEqual(S.Session("r1", s.root).lora_sd["m.lora_up.weight"].item(), 7.0)

    def test_nothing_readable_keeps_counting(self):
        s = self.make("r2", good=(), broken=(5,))
        self.assertIsNone(s.lora_sd)
        self.assertEqual(s.lora_version, 5)

    def test_intact_session_restores_as_before(self):
        s = self.make("r3", good=(1, 2), broken=(), state=2)
        self.assertEqual((s.lora_version, s.opt_state, s.rank, s.feedback_version), (2, {"x": 1}, 16, 3))


if __name__ == "__main__":
    unittest.main()
