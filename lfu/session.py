"""Session registry + on-disk storage (DESIGN section 5).

Threading model:
  * routes (aiohttp thread) call `Session.rate()` / `Session.status()`
  * nodes + trainer (prompt worker thread) call everything else
Every mutation of shared bookkeeping (pending / index / versions) takes `Session.lock`.
Trainable state (adapters, optimizer) is only touched from the worker thread.

Layout (<user dir>/learn_from_use/<session>/):
    lora/<prefix>_{N:04d}.safetensors  LoRA snapshots (prefix / rolling count set on the main node;
                                legacy lfu_v{N}.safetensors still recognised)
    state.pt                    optimizer state, versions, KTO EMA
    lora_dislike/, state_dislike.pt   the same for the dislike LoRA (DislikeLoraView, sft mode)
    samples/<id>.pt             rated samples (latent, cond, mask, label, reason ...)
    index.json                  id -> metadata (label, trained flag, ts ...) + feedback_version
                                (small addition to the design: avoids loading big .pt files for counts)
    feedback.jsonl              append-only event log
"""

import json
import logging
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass

import torch

import folder_paths

MAX_SAMPLES = 500
LOG_ROTATE_BYTES = 5 * 1024 * 1024   # feedback.jsonl -> feedback.1.jsonl beyond this size
KEEP_SNAPSHOTS = 5          # default rolling count (main node input keep_snapshots; 0 = keep all)
DEFAULT_LORA_PREFIX = "lfu"
_SNAP_RE = re.compile(r"(?:lfu_v(\d+)|.+_(\d{4,}))\.safetensors")


def to_standard_lora_keys(sd):
    """Internal adapter keys "<module>.weight.<param>" (bypass-manager key + LoraDiff param name) ->
    ComfyUI standard LoRA keys "<module>.<param>", e.g. diffusion_model.X.lora_up.weight / .lora_down.weight /
    .alpha - the format TrainLoraNode/SaveLoRA write and LoraLoader(ModelOnly) reads. Already-standard keys
    pass through unchanged."""
    out = {}
    for k, v in sd.items():
        for tail in (".weight.lora_up.weight", ".weight.lora_down.weight", ".weight.lora_mid.weight", ".weight.alpha"):
            if k.endswith(tail):
                k = k[: -len(tail)] + tail[len(".weight"):]
                break
        out[k] = v
    return out


def snapshot_files(lora_dir):
    """[(version, filename)] of LoRA snapshots in lora_dir, sorted by version (any prefix + legacy names)."""
    out = []
    if os.path.isdir(lora_dir):
        for fn in os.listdir(lora_dir):
            m = _SNAP_RE.fullmatch(fn)
            if m:
                out.append((int(m.group(1) or m.group(2)), fn))
    out.sort()
    return out
MAX_REFINE_CANDIDATES = 8

_REGISTRY: dict = {}
_REGISTRY_LOCK = threading.Lock()


def sanitize_name(name) -> str:
    """Folder-safe name. Letters of any script are kept: replacing them all by "_" made different names (e.g. two
    Korean ones of the same length) share one session."""
    name = re.sub(r"[^\w.-]", "_", unicodedata.normalize("NFC", str(name or "").strip()))
    name = name.strip(".")
    return name or "default"


def _warn_legacy_dir(name, root):
    """Until 2026-12-22 non-ASCII letters became "_": point to such a folder instead of silently starting over.
    It is not adopted automatically, because several names may have been mixed in it."""
    old = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    if old != name and not os.path.isdir(os.path.join(root, name)) and os.path.isdir(os.path.join(root, old)):
        logging.warning("[LFU] session %s starts empty. Earlier versions stored it as %s in %s; to continue it, "
                        "close ComfyUI and rename that folder to %s", name, old, root, name)


def default_root_dir() -> str:
    return os.path.join(folder_paths.get_user_directory(), "learn_from_use")


def resolve_root(storage_dir=None) -> str:
    """'' / None -> <user dir>/learn_from_use ; otherwise the given absolute folder."""
    s = str(storage_dir or "").strip().strip('"')
    if not s:
        return default_root_dir()
    s = os.path.abspath(os.path.expanduser(s))
    return s


def global_refine_version() -> int:
    """Sum of refine_request_version over all live sessions (IS_CHANGED of the Refine node: its linked
    `lfu_session` input is not always resolvable there, so it cannot name the session)."""
    with _REGISTRY_LOCK:
        sessions = list(_REGISTRY.values())
    return sum(s.refine_request_version for s in sessions)


def seen_feedback_version(session=None) -> int:
    """Feedback version for the main node's IS_CHANGED, remembered as seen (see Session.unrate).
    session None = sum over all live sessions: a linked `session` / `storage_dir` input arrives as None there,
    so the session cannot be named."""
    if session is None:
        with _REGISTRY_LOCK:
            sessions = list(_REGISTRY.values())
    else:
        sessions = [session]
    total = 0
    for s in sessions:
        with s.lock:
            s.seen_version = s.feedback_version
            total += s.feedback_version
    return total


def get_session(name, storage_dir=None) -> "Session":
    """`storage_dir` None = keep whatever root the session already has (routes / feedback node).
    A different explicit root re-creates the session from that folder (in-memory state dropped)."""
    name = sanitize_name(name)
    with _REGISTRY_LOCK:
        s = _REGISTRY.get(name)
        if storage_dir is not None:
            root = resolve_root(storage_dir)
            if s is not None and os.path.normcase(s.root) != os.path.normcase(root):
                logging.info("[LFU] session %s storage changed: %s -> %s", name, s.root, root)
                s = None
        else:
            root = s.root if s is not None else default_root_dir()
        if s is None:
            _warn_legacy_dir(name, root)
            s = Session(name, root)
            _REGISTRY[name] = s
        return s


def list_session_dirs():
    """name -> session folder, for the report page: live sessions (their own root, maybe a custom
    storage_dir) plus folders under the default root that hold a log or an index."""
    out = {}
    root = default_root_dir()
    try:
        for n in sorted(os.listdir(root)):
            d = os.path.join(root, n)
            if os.path.isdir(d) and any(os.path.exists(os.path.join(d, f))
                                        for f in ("feedback.jsonl", "index.json")):
                out[n] = d
    except OSError:
        pass
    with _REGISTRY_LOCK:
        for n, s in _REGISTRY.items():
            out[n] = s.dir
    return out


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def to_cpu_tree(obj):
    """Recursively detach tensors and move them to CPU (copy). Other objects are kept as is."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu_tree(v) for v in obj)
    return obj


def _replace(src, dst):
    """os.replace that waits out a short lock: on Windows a virus scanner or indexer may hold the target for a moment."""
    for wait in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        try:
            return os.replace(src, dst)
        except PermissionError:
            time.sleep(wait)
    os.replace(src, dst)


def _atomic_write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    _replace(tmp, path)


@dataclass
class PendingSample:
    sample_id: str
    latent: torch.Tensor      # [1, ...] CPU, raw KSampler LATENT["samples"] slice
    cond: list                # positive conditioning list, tensors on CPU
    lora_version: int
    index: int                # index inside the generated batch
    image_hw: tuple           # (H, W) of the preview image
    created: float
    image_path: str = ""      # temp preview PNG; copied to samples/<id>.png when rated


class Session:
    def __init__(self, name: str, root: str):
        self.name = name
        self.root = root
        self.dir = os.path.join(root, name)
        self.lock = threading.RLock()

        self.lora_version = 0
        self.feedback_version = 0
        self.seen_version = 0     # feedback_version last reported to ComfyUI's cache (IS_CHANGED)
        self.training_ids = set() # samples of the training run in progress: cannot be cancelled or re-masked
        self.kto_ema = None       # float | None
        self.rank = None
        self.lora_prefix = DEFAULT_LORA_PREFIX   # set by the main node (lora_name)
        self.keep_snapshots = KEEP_SNAPSHOTS     # set by the main node (keep_snapshots)

        # restored-from-disk LoRA tensors (name -> tensor); used once to build adapters
        self.lora_sd = None
        # live trainable state (built lazily by trainer.ensure_adapters)
        self.adapters = None      # module_key -> adapter (LoraDiff)
        self.params = None        # "<module_key>.<param>" -> Parameter (sorted)
        self.optimizer = None
        self.opt_state = None     # pending optimizer state_dict from disk

        self.pending: dict = {}   # sample_id -> PendingSample
        self.recent_rated: dict = {}   # sample_id -> PendingSample rated from the current cards (for unrate)
        self.index: dict = {}     # sample_id -> metadata dict

        # D4 inpaint-correction pairs (in memory only)
        self.refine_requests: dict = {}     # request version -> {"sample_id", "mask", "seed", "prompt", ...}
        self.refine_request_version = 0
        self.refine_candidates: dict = {}   # candidate_id -> dict (insertion ordered, max MAX_REFINE_CANDIDATES)

        self._restore()
        # second LoRA (trained on dislikes, subtracted at generation); shares this session's index and folder
        self.dislike = DislikeLoraView(self)

    # per-sample bookkeeping keys in the index are prefixed for the dislike LoRA ("dislike_trained" ...)
    # so that it never collides with the main LoRA's; "" = the main session (keys unchanged)
    stat_prefix = ""
    train_labels = None      # None = every label; the dislike view trains only ("dislike", "pair")

    def _k(self, name):
        return self.stat_prefix + name

    # ------------------------------------------------------------------ paths
    @property
    def lora_dir(self):
        return os.path.join(self.dir, "lora")

    @property
    def state_path(self):
        return os.path.join(self.dir, "state.pt")

    @property
    def samples_dir(self):
        return os.path.join(self.dir, "samples")

    def _sample_path(self, sample_id):
        return os.path.join(self.samples_dir, f"{sample_id}.pt")

    # ---------------------------------------------------------------- restore
    def _restore(self):
        if not os.path.isdir(self.dir):
            return
        self._restore_index()
        self._restore_lora()

    def _restore_index(self):
        try:
            idx_path = os.path.join(self.dir, "index.json")
            if os.path.isfile(idx_path):
                with open(idx_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.index = data.get("items", {})
                self.feedback_version = int(data.get("feedback_version", 0))
        except Exception:
            logging.exception("[LFU] failed to read index.json for session %s", self.name)

    def _restore_lora(self):
        snaps = snapshot_files(self.lora_dir)
        loaded_ver = None
        for ver, fn in reversed(snaps):          # newest first; an unreadable file falls back to the one before
            path = os.path.join(self.lora_dir, fn)
            try:
                import safetensors.torch
                self.lora_sd = safetensors.torch.load_file(path, device="cpu")
                loaded_ver = ver
                break
            except Exception:
                logging.exception("[LFU] failed to load snapshot %s", path)
        if snaps:
            # keep counting from the newest number even if that file was unreadable: a lower number would be
            # pruned as the oldest snapshot and lose to the broken file on the next start
            self.lora_version = snaps[-1][0]
            if loaded_ver != self.lora_version:
                logging.warning("[LFU] session %s: newest LoRA v%d is unreadable, continuing from %s", self.name,
                                self.lora_version, "scratch" if loaded_ver is None else f"v{loaded_ver}")

        state_path = self.state_path
        if os.path.isfile(state_path):
            try:
                st = torch.load(state_path, map_location="cpu", weights_only=False)
                # only trust optimizer state if it belongs to the snapshot we loaded
                if loaded_ver is not None and int(st.get("lora_version", -1)) == loaded_ver:
                    self.opt_state = st.get("optimizer")
                self.kto_ema = st.get("kto_ema")
                self.rank = st.get("rank")
            except Exception:
                logging.exception("[LFU] failed to read %s for session %s", os.path.basename(state_path), self.name)

        if self.lora_sd is not None:
            logging.info("[LFU] session %s restored: lora v%d, %d feedback items",
                         self.name, self.lora_version, len(self.index))

    # ---------------------------------------------------------------- pending
    def register_pending(self, samples):
        """Replace all unrated pending samples with `samples` (design 4.2: older ones are dropped)."""
        with self.lock:
            self.pending = {s.sample_id: s for s in samples}
            self.recent_rated = {}   # old cards are gone from the panel -> no cancel for them any more
            if samples:
                # report page: dislike rate per LoRA version = rated / generated with that version
                self.append_log({"event": "generated", "ts": time.time(), "n": len(samples),
                                 "lora_version": int(samples[0].lora_version)})

    @staticmethod
    def new_sample_id():
        return uuid.uuid4().hex[:16]

    # ------------------------------------------------------------------ rating
    def rate(self, sample_id, label, reason, mask):
        """Move a pending sample to persisted feedback. `mask` is a float [H,W] tensor or None.
        Raises KeyError if the sample is unknown/expired/already rated."""
        with self.lock:
            p = self.pending.pop(sample_id, None)
            if p is None:
                raise KeyError(sample_id)
            self.recent_rated[sample_id] = p     # kept so the rating can be cancelled before training
            item = {
                "latent": p.latent,
                "cond": p.cond,
                "mask": None if mask is None else mask.to(torch.float16),
                "label": label,
                "reason": reason,
                "lora_version": p.lora_version,
                "ts": time.time(),
            }
            os.makedirs(self.samples_dir, exist_ok=True)
            path = self._sample_path(sample_id)
            tmp = path + ".tmp"
            torch.save(item, tmp)
            _replace(tmp, path)
            image_file = None
            if p.image_path and os.path.isfile(p.image_path):
                image_file = f"{sample_id}.png"
                try:
                    shutil.copyfile(p.image_path, os.path.join(self.samples_dir, image_file))
                except OSError:
                    logging.exception("[LFU] could not copy preview image for %s", sample_id)
                    image_file = None

            self.index[sample_id] = {
                "image": image_file,
                "label": label,
                "reason": reason,
                "has_mask": mask is not None,
                "lora_version": p.lora_version,
                "ts": item["ts"],
                "trained": False,
            }
            self.feedback_version += 1
            self._enforce_cap()
            self._write_index()
            self.append_log({
                "event": "feedback", "ts": item["ts"], "sample_id": sample_id, "label": label,
                "reason": reason, "has_mask": mask is not None, "lora_version": p.lora_version,
            })
            return dict(self.index[sample_id])

    def unrate(self, sample_id):
        """Cancel a rating from the current cards while it is still untrained: the persisted item is deleted and
        the sample becomes pending (rateable) again. Raises KeyError if it cannot be cancelled (unknown, from an
        older generation, or a D4 pair), ValueError if it was already used for training."""
        with self.lock:
            p = self.recent_rated.get(sample_id)
            meta = self.index.get(sample_id)
            if p is None or meta is None or meta.get("kind") == "pair":
                raise KeyError(sample_id)
            if meta.get("trained") or sample_id in self.training_ids:
                raise ValueError("already trained")
            self.index.pop(sample_id)
            for path in (self._sample_path(sample_id), os.path.join(self.samples_dir, f"{sample_id}.png")):
                try:
                    os.remove(path)
                except OSError:
                    pass
            self.recent_rated.pop(sample_id, None)
            self.pending[sample_id] = p
            # undo the submit's bump: if nothing ran in between, the main node stays cached (no regeneration).
            # Never below the version of the last run: the next rating would bring that number back and ComfyUI
            # would take the node from its cache, leaving the new rating untrained
            if self.feedback_version > self.seen_version:
                self.feedback_version -= 1
            self._write_index()
            self.append_log({"event": "feedback_cancel", "ts": time.time(), "sample_id": sample_id,
                             "label": meta.get("label")})

    def set_mask(self, sample_id, mask):
        """Replace the mask of a submitted, still untrained sample from the current cards (label unchanged).
        `mask`: float [H,W] tensor or None (= whole image). Same exceptions as unrate()."""
        with self.lock:
            meta = self.index.get(sample_id)
            if sample_id not in self.recent_rated or meta is None or meta.get("kind") == "pair":
                raise KeyError(sample_id)
            if meta.get("trained") or sample_id in self.training_ids:
                raise ValueError("already trained")
            path = self._sample_path(sample_id)
            item = torch.load(path, map_location="cpu", weights_only=False)
            item["mask"] = None if mask is None else mask.to(torch.float16)
            tmp = path + ".tmp"
            torch.save(item, tmp)
            _replace(tmp, path)
            meta["has_mask"] = mask is not None
            self._write_index()
            self.append_log({"event": "feedback_mask", "ts": time.time(), "sample_id": sample_id,
                             "has_mask": mask is not None})

    # ------------------------------------------------------------ D4 refine (inpaint correction pairs)
    def get_sample_source(self, sample_id):
        """Original latent/cond of a sample: pending (unrated) or persisted single item.
        Returns {"latent", "cond", "lora_version"}; KeyError if unknown or a pair item."""
        with self.lock:
            p = self.pending.get(sample_id)
            if p is not None:
                return {"latent": p.latent, "cond": p.cond, "lora_version": p.lora_version}
            meta = self.index.get(sample_id)
            if meta is None or meta.get("kind") == "pair":
                raise KeyError(sample_id)
        try:
            item = self.load_item(sample_id)
        except (OSError, FileNotFoundError):
            raise KeyError(sample_id)
        if item.get("kind") == "pair":
            raise KeyError(sample_id)
        return {"latent": item["latent"], "cond": item["cond"], "lora_version": int(item.get("lora_version", 0))}

    def set_refine_request(self, sample_id, mask, seed, prompt="", trace_from=None, tagged=False):
        """`prompt` = optional inpaint-only text (sampling only; the pair still trains on the original cond).
        `trace_from` = node id of the sampler-side link the feedback node's latent came from (the panel drops
        that link from the refine run so upstream samplers are not re-executed).
        `tagged`: the caller sends the returned version along with its refine run, and only that run may take the
        request. Untagged (scripts): the next run of the feedback node takes it, whatever that run is."""
        with self.lock:
            if not tagged:      # one untagged request at a time: the newest replaces the older one
                self.refine_requests = {v: q for v, q in self.refine_requests.items() if q["tagged"]}
            self.refine_request_version += 1
            self.refine_requests[self.refine_request_version] = {
                "sample_id": sample_id, "mask": mask, "seed": int(seed), "prompt": prompt or "",
                "trace_from": trace_from, "tagged": bool(tagged)}
            while len(self.refine_requests) > MAX_REFINE_CANDIDATES:    # runs that never arrived
                self.refine_requests.pop(next(iter(self.refine_requests)))
            return self.refine_request_version

    def take_refine_request(self, version=None):
        """The request of the refine run tagged `version`; None = a run without a tag (untagged requests only)."""
        with self.lock:
            if version is None:
                version = next((v for v, q in self.refine_requests.items() if not q["tagged"]), None)
            return self.refine_requests.pop(version, None)

    def add_refine_candidate(self, sample_id, latent, mask, cond, seed, image_path, lora_version,
                             latent_lose=None):
        """Keep an inpainted candidate in memory (FIFO, MAX_REFINE_CANDIDATES). `mask` = grown pixel mask [H,W]
        actually used; `latent_lose` = the original latent (fallback: looked up again on confirm)."""
        cid = uuid.uuid4().hex[:16]
        with self.lock:
            self.refine_candidates[cid] = {
                "sample_id": sample_id, "latent": latent, "latent_lose": latent_lose, "mask": mask,
                "cond": cond, "seed": int(seed), "image_path": image_path, "lora_version": int(lora_version),
            }
            while len(self.refine_candidates) > MAX_REFINE_CANDIDATES:
                self.refine_candidates.pop(next(iter(self.refine_candidates)))
        return cid

    def confirm_refine(self, candidate_id):
        """Persist a candidate as a training pair (winner = candidate, loser = original). Returns pair_id."""
        with self.lock:
            c = self.refine_candidates.get(candidate_id)
            if c is None:
                raise KeyError(candidate_id)
            lose = c.get("latent_lose")
            src = self.get_sample_source(c["sample_id"])
            if lose is None:
                lose = src["latent"]
            pair_id = self.new_sample_id()
            ts = time.time()
            item = {
                "kind": "pair",
                "latent": c["latent"],
                "latent_lose": lose,
                "cond": c["cond"],
                "mask": c["mask"].to(torch.float16),
                "label": "pair",
                "src": c["sample_id"],
                "seed": c["seed"],
                "lora_version": c["lora_version"],
                "ts": ts,
            }
            os.makedirs(self.samples_dir, exist_ok=True)
            path = self._sample_path(pair_id)
            tmp = path + ".tmp"
            torch.save(item, tmp)
            _replace(tmp, path)
            image_file = None
            if c["image_path"] and os.path.isfile(c["image_path"]):
                image_file = f"{pair_id}.png"
                try:
                    shutil.copyfile(c["image_path"], os.path.join(self.samples_dir, image_file))
                except OSError:
                    logging.exception("[LFU] could not copy preview image for pair %s", pair_id)
                    image_file = None
            self.index[pair_id] = {
                "kind": "pair",
                "src": c["sample_id"],
                "image": image_file,
                "label": "pair",
                "has_mask": True,
                "lora_version": c["lora_version"],
                "ts": ts,
                "trained": False,
            }
            self.refine_candidates.pop(candidate_id, None)
            self.feedback_version += 1
            self._enforce_cap()
            self._write_index()
            self.append_log({"event": "pair", "ts": ts, "pair_id": pair_id, "src": c["sample_id"],
                             "seed": c["seed"], "lora_version": c["lora_version"]})
            return pair_id

    def _enforce_cap(self):
        while len(self.index) > MAX_SAMPLES:
            trained = [(m["ts"], i) for i, m in self.index.items() if m.get("trained")]
            pool = trained if trained else [(m["ts"], i) for i, m in self.index.items()]
            _, victim = min(pool)
            self.index.pop(victim, None)
            for path in (self._sample_path(victim), os.path.join(self.samples_dir, f"{victim}.png")):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _write_index(self):
        os.makedirs(self.dir, exist_ok=True)
        _atomic_write_text(
            os.path.join(self.dir, "index.json"),
            json.dumps({"feedback_version": self.feedback_version, "items": self.index}, ensure_ascii=False),
        )

    def append_log(self, record: dict):
        os.makedirs(self.dir, exist_ok=True)
        path = os.path.join(self.dir, "feedback.jsonl")
        try:
            if os.path.getsize(path) > LOG_ROTATE_BYTES:
                os.replace(path, os.path.join(self.dir, "feedback.1.jsonl"))   # keeps one previous file
        except OSError:
            pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ training set
    def untrained_ids(self):
        with self.lock:
            items = [(m["ts"], i) for i, m in self.index.items()
                     if not m.get(self._k("trained")) and self._trains(m)]
        return [i for _, i in sorted(items)]

    def begin_training(self):
        """untrained_ids(), locked against cancelling / re-masking until end_training()."""
        with self.lock:
            ids = self.untrained_ids()
            self.training_ids.update(ids)
            return ids

    def end_training(self):
        with self.lock:
            self.training_ids.clear()

    def _trains(self, meta):
        return self.train_labels is None or meta["label"] in self.train_labels

    def trained_ids(self, labels=None):
        with self.lock:
            return [i for i, m in self.index.items()
                    if m.get(self._k("trained")) and self._trains(m) and (labels is None or m["label"] in labels)]

    def newest_first(self, ids):
        """`ids` sorted by rating time, newest first."""
        with self.lock:
            return sorted(ids, key=lambda i: self.index[i].get("ts", 0.0), reverse=True)

    def label_of(self, sample_id):
        with self.lock:
            return self.index[sample_id]["label"]

    def load_item(self, sample_id):
        # files are written by this package only -> weights_only=False is acceptable (conditioning
        # may contain arbitrary python containers).
        return torch.load(self._sample_path(sample_id), map_location="cpu", weights_only=False)

    # ------------------------------------------------------------ ref-error cache
    # index[id]["ref_cache"] = [[sigma, noise_seed, e_ref], ...]  (DESIGN D2: LoRA-OFF error per (sigma, noise))
    # index[id]["ref_cache_res"] = training resolution the entries were computed at (0 = original);
    # entries for another resolution are ignored (noise/latent shape differ) and overwritten on store.
    def get_ref_cache(self, ids, res_key=0):
        with self.lock:
            out = {}
            for i in ids:
                m = self.index.get(i, {})
                ok = m.get(self._k("ref_cache_res"), 0) == res_key
                out[i] = [list(e) for e in m.get(self._k("ref_cache"), [])] if ok else []
            return out

    def store_ref_cache(self, caches, invalidate_all=False, res_key=0):
        """Write back per-sample caches. invalidate_all: the reference model changed -> drop every other cache."""
        with self.lock:
            if invalidate_all:
                for m in self.index.values():
                    m.pop(self._k("ref_cache"), None)
                    m.pop(self._k("ref_cache_res"), None)
            for i, entries in caches.items():
                if i in self.index:
                    self.index[i][self._k("ref_cache")] = [list(e) for e in entries]
                    self.index[i][self._k("ref_cache_res")] = res_key
            self._write_index()

    # index[id]["margin"] = signed reward margin, smoothed over the sample's training runs (trainer._smooth_margin)
    # (positive = label already satisfied; kto like: r, dislike: -r, pair: DPO margin). Used to pick replay.
    def get_margins(self, ids):
        with self.lock:
            return {i: self.index.get(i, {}).get(self._k("margin")) for i in ids}

    def store_margins(self, margins):
        with self.lock:
            for i, m in margins.items():
                if i in self.index:
                    self.index[i][self._k("margin")] = float(m)
            self._write_index()

    # index[id]["n_trained"] = number of runs that actually trained the sample (absent: rated before this existed)
    def get_train_counts(self, ids):
        with self.lock:
            return {i: self.index.get(i, {}).get(self._k("n_trained")) for i in ids}

    def add_train_counts(self, new_ids, trained_ids):
        """Start counting `new_ids` at 0, then add one run to every counted sample in `trained_ids`."""
        with self.lock:
            key = self._k("n_trained")
            for i in new_ids:
                if i in self.index:
                    self.index[i].setdefault(key, 0)
            for i in trained_ids:
                if key in self.index.get(i, {}):
                    self.index[i][key] += 1
            self._write_index()

    # index[id]["n_draws"] = how often the sample was drawn into a training batch, over all runs (trainer.DRAW_CAP)
    def get_draws(self, ids):
        with self.lock:
            return {i: int(self.index.get(i, {}).get(self._k("n_draws"), 0)) for i in ids}

    def add_draws(self, draws):
        with self.lock:
            for i, n in draws.items():
                if i in self.index:
                    key = self._k("n_draws")
                    self.index[i][key] = int(self.index[i].get(key, 0)) + int(n)
            self._write_index()

    def mark_trained(self, ids, extra=None):
        with self.lock:
            for i in ids:
                if i in self.index:
                    self.index[i][self._k("trained")] = True
            self._write_index()
            rec = {"event": "trained", "ts": time.time(), "ids": list(ids), "lora_version": self.lora_version}
            if extra:
                rec.update(extra)
            self.append_log(rec)

    # --------------------------------------------------------------- snapshots
    def save_snapshot(self, optimizer=None):
        """Write lora/<prefix>_{version:04d}.safetensors + state.pt, keep the newest `keep_snapshots`
        (any prefix counts: renaming the prefix continues the same lineage; 0 = keep all)."""
        import safetensors.torch
        with self.lock:
            os.makedirs(self.lora_dir, exist_ok=True)
            # standard ComfyUI LoRA keys -> the file loads in LoraLoaderModelOnly as-is (and restores here)
            sd = to_standard_lora_keys(
                {n: p.detach().to("cpu").contiguous().clone() for n, p in self.params.items()})
            path = os.path.join(self.lora_dir, f"{self.lora_prefix}_{self.lora_version:04d}.safetensors")
            tmp = path + ".tmp"
            safetensors.torch.save_file(
                sd, tmp, metadata={"lfu_version": str(self.lora_version), "rank": str(self.rank),
                                   "lfu_format": "comfy_lora"}
            )
            _replace(tmp, path)
            self.lora_sd = sd

            opt_sd = None
            if optimizer is not None:
                opt_sd = _tree_to_cpu(optimizer.state_dict())
            state = {
                "lora_version": self.lora_version,
                "feedback_version": self.feedback_version,
                "kto_ema": self.kto_ema,
                "rank": self.rank,
                "optimizer": opt_sd,
            }
            tmp = self.state_path + ".tmp"
            torch.save(state, tmp)
            _replace(tmp, self.state_path)

            keep = int(self.keep_snapshots)
            snaps = snapshot_files(self.lora_dir)
            for _, fn in (snaps[:-keep] if keep > 0 else []):
                try:
                    os.remove(os.path.join(self.lora_dir, fn))
                except OSError:
                    pass

    # ------------------------------------------------------------------ status
    def status(self):
        with self.lock:
            untrained = sum(1 for m in self.index.values() if not m.get("trained"))
            return {
                "session": self.name,
                "dir": self.dir,
                "lora_version": self.lora_version,
                "feedback_version": self.feedback_version,
                "pending": len(self.pending),
                "feedback_total": len(self.index),
                "dislike_lora_version": self.dislike.lora_version,
                "feedback_untrained": untrained,
                "likes": sum(1 for m in self.index.values() if m["label"] == "like"),
                "dislikes": sum(1 for m in self.index.values() if m["label"] == "dislike"),
                "pairs": sum(1 for m in self.index.values() if m["label"] == "pair"),
            }


class DislikeLoraView(Session):
    """The session's second LoRA: trained with the plain sft loss on the disliked images and SUBTRACTED at
    generation (main + (-w) * this). Usable wherever trainer.train / ensure_adapters take a session.
    Shares the parent's index, folder, lock, log and settings; owns its LoRA state (version, adapters, optimizer,
    snapshots in lora_dislike/, state_dislike.pt) and its own per-sample keys ("dislike_trained" ...).
    Its samples: dislikes, and the ORIGINAL image of every correction pair (the winner goes to the main LoRA)."""
    stat_prefix = "dislike_"
    train_labels = ("dislike", "pair")   # a pair item contributes its original (the loser)

    def __init__(self, parent):       # deliberately not Session.__init__: nothing is shared by copying
        self.parent = parent
        self.lora_version = 0
        self.kto_ema = None
        self.rank = None
        self.lora_sd = None
        self.adapters = None
        self.params = None
        self.optimizer = None
        self.opt_state = None
        self._restore_lora()

    # shared with the parent (read live: the main node sets some of them on the parent each run)
    name = property(lambda self: self.parent.name + "/dislike")
    root = property(lambda self: self.parent.root)
    dir = property(lambda self: self.parent.dir)
    lock = property(lambda self: self.parent.lock)
    index = property(lambda self: self.parent.index)
    training_ids = property(lambda self: self.parent.training_ids)
    feedback_version = property(lambda self: self.parent.feedback_version)
    lora_prefix = property(lambda self: self.parent.lora_prefix)
    keep_snapshots = property(lambda self: self.parent.keep_snapshots)

    @property
    def lora_dir(self):
        return os.path.join(self.dir, "lora_dislike")

    @property
    def state_path(self):
        return os.path.join(self.dir, "state_dislike.pt")

    def _write_index(self):
        self.parent._write_index()

    def append_log(self, record: dict):
        self.parent.append_log({**record, "lora": "dislike"})


def _tree_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu")
    if isinstance(obj, dict):
        return {k: _tree_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_tree_to_cpu(v) for v in obj)
    return obj
