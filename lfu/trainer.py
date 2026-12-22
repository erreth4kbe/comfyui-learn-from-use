"""Training core (DESIGN sections 6 and 7).

Key rules:
  * never deep-copy the model: `model.clone()` + bypass injection hooks
  * everything mutated on the shared underlying model is restored in `finally`
  * adapters/optimizer live in the Session and persist across queue executions
"""

import json
import logging
import math
import os
import random
import re
import time
import zlib

import torch
import torch.utils.checkpoint
import torch.nn.functional as F

import comfy.model_management
import comfy_extras.nodes_custom_sampler
import comfy.patcher_extension
from comfy.weight_adapter.bypass import BypassForwardHook, BypassInjectionManager
from comfy_extras.nodes_train import (
    TrainGuider,
    TrainSampler,
    _create_optimizer,
    _run_training_loop,
    _setup_lora_adapters_bypass,
    find_modules_at_depth,
    make_batch_extra_option_dict,
)

from . import session as S

LORA_DTYPE = torch.bfloat16

# Experiment switches, read from <session dir>/experiment.json (absent = these defaults, the settings chosen by
# the 2026-12 experiments). Not a node input on purpose: they exist to compare variants one difference at a time.
EXPERIMENT_DEFAULTS = {
    "fp32": True,              # keep LoRA weights + optimizer state in fp32 (bf16 rounds small updates away)
    "standard_init": True,     # down random / up zero, instead of ComfyUI's up random / down zero
    "layer_filter": r"blocks\.\d+\.(attn|mlp|ff)",   # regex on the module key; only matching modules get a LoRA
    "sigma": "logit_normal_shift",  # how training noise levels are drawn:
                               # "logit_normal_shift" = sigmoid(N(0, 1)) through the model's own shifted schedule
                               # (SD3/Flux; Krea2 in ComfyUI: shift 1.15 = x3.16). Default since 2026-12-19: in a
                               # like-only loop on its own images it kept texture and did not lift the blacks.
                               # "percent" = uniform over the model's schedule, "logit_normal" = sigmoid(N(0, 1)),
                               # "uniform" = evenly over [sigma_min, sigma_max], "decay" = see _decay_weight
    "decay_start": 0.5,        # "decay": generation progress (0 = pure noise, 1 = finished) where training fades out
    "decay_end": 0.85,         # ... and where it has reached zero: beyond it only texture is left to learn
    "high_noise_weight": 0.5,  # ... and how often the very noisiest level is drawn, relative to the middle
    "sigma_min": 0.0,          # never train below this noise level: low noise teaches texture, high noise shape/colour
    "sigma_max": 1.0,          # "uniform" only: upper end of the range
    "loss_space": "velocity",  # sft only: "x0" or "velocity" (= x0 error / sigma^2)
    "use_mask": True,          # False: loss over the whole image, masks ignored
    "diff_mask": 1.0,          # pairs: weight the mask by (|winner - loser| / its 95th percentile) ^ this (0 = off)
    "batch_size": 2,           # 0 = automatic
    "grid_shift": True,        # sft: every run, drop 2 latent rows/cols and start at a random offset 0 or 1, so the
                               # model's 16 px patch-grid texture reaches training at varying phase. Without it a
                               # like-loop on its own images grew a 16 px mesh (2026-12-19: fold rms 8.5 -> 2.8)
    "new_per_run": 0,          # take only the oldest N new items per run (0 = all): feedback arriving one by one;
                               # only forced runs train then, so that test renders in between do not
}


# switches of earlier experiments, removed 2026-12-15 (pair push-away terms, stop ratio, probes, gradient balance,
# last-block / area rules, sft anchor, unmasked loss): older experiment.json files may still name them
REMOVED_EXPERIMENT_KEYS = {"last_block_sigma", "grad_balance", "area_shift", "unmasked_weight", "unmasked_prob",
                           "mask_norm", "sft_anchor", "sft_anchor_relative", "pair_loss", "pair_weight", "win_weight",
                           "pair_margin", "probe", "stop_ratio", "progress", "pair_sigma_floor",
                           "dislike_weight", "dislike_stop"}


# node input timestep_sampling -> experiment "sigma" (experiment.json still wins when it names "sigma")
TIMESTEP_SAMPLING = {"shift": "logit_normal_shift", "decay": "decay"}


def load_experiment(session, overrides=None):
    cfg = dict(EXPERIMENT_DEFAULTS)
    cfg.update(overrides or {})
    path = os.path.join(session.dir, "experiment.json")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            user = json.load(f)
        old = set(user) & REMOVED_EXPERIMENT_KEYS
        if old:
            logging.warning("[LFU] experiment.json: ignoring removed keys %s", sorted(old))
        unknown = set(user) - set(cfg) - REMOVED_EXPERIMENT_KEYS
        if unknown:
            raise ValueError(f"[LFU] unknown keys in experiment.json: {sorted(unknown)}")
        cfg.update({k: v for k, v in user.items() if k in cfg})
    return cfg


# ----------------------------------------------------------------------------
# LoRA hooks that never touch module.forward
# ----------------------------------------------------------------------------
# ComfyUI's BypassForwardHook replaces module.forward and assumes LIFO inject/eject across patchers. With a
# model swap between two patchers of the same diffusion model (turbo LoRA after/beside this node, dynamic VRAM)
# ejects come out of order: first "'NoneType' object is not callable" (a dangling original_forward), then, with
# a passthrough work-around, a RecursionError (a stale stock hook re-installed a forward already in the chain ->
# loop) (both 2026-12-09). Replacing forward cannot be made safe while other patchers do it in any order.
# So the LFU LoRA is a torch *forward hook* instead: output = g(out + h(x, out)), exactly the bypass math, but
# registered with a removable handle - independent of whatever module.forward currently is (stock bypass LoRAs
# such as a turbo bypass loader keep working underneath), removable in any order, nothing to chain.
#   * one active LFU hook per module (a new one retires any other first: no double LoRA, e.g. stale inference
#     hooks during training)
#   * comfy_force_forward=True while active, so quantized/fp16 fast paths call the module (ops.py
#     linear_input_act) and the hook runs - the same flag ComfyUI's bypass sets
#   * each hook set re-activates itself lazily from an apply_model wrapper in case another set took over while
#     its patcher still counts as injected

_ACTIVE_SET = {"set": None}

# ---- gradient checkpointing patch that cannot resurrect a stale forward ----
# nodes_train.patch()/unpatch() save m.forward and blindly put it back. If another node's stock bypass hook was
# the saved forward and got ejected during training (its patcher unloaded), unpatch re-installed the dead hook;
# the next inject then captured it as its own original -> self-recursion / "'NoneType' object is not callable"
# (both seen 2026-12-09, on top-level Linears `first` / `tproj`). Here unpatch only restores when the module
# still has *our* wrapper; if anything replaced forward meanwhile, that newer state is left alone.
_LEAF_TYPES = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)


def _ckpt_patch(m):
    org = m.forward
    had_instance_forward = "forward" in m.__dict__

    def fwd(args, kwargs):
        return org(*args, **kwargs)

    def checkpointing_fwd(*args, **kwargs):
        return torch.utils.checkpoint.checkpoint(fwd, args, kwargs, use_reentrant=False)

    m._lfu_ckpt = (checkpointing_fwd, org, had_instance_forward)
    m.forward = checkpointing_fwd


def _ckpt_unpatch(m):
    state = m.__dict__.pop("_lfu_ckpt", None)
    if state is None:
        return
    wrapper, org, had_instance_forward = state
    if m.__dict__.get("forward") is not wrapper:
        return                       # replaced meanwhile (e.g. a bypass hook ejected/injected): keep that
    if had_instance_forward:
        m.forward = org
    else:
        del m.forward                # back to the class forward


class _LFUBypassHook(BypassForwardHook):
    """Reuses BypassForwardHook.__init__ (adapter shape info) and its weight-move helper; inject/eject use a
    forward hook handle. original_forward is never set.
    `extras`: more _LFUBypassHook objects on the same module (never injected themselves) whose adapters are
    added in the same forward hook - the dislike LoRA with a negative multiplier next to the main LoRA."""
    handle = None
    active = False
    extras = ()

    def _move_to_device(self):
        dtype = getattr(getattr(self.module, "weight", None), "dtype", None)
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            dtype = None
        p = next((q for q in self.adapter.parameters() if q.ndim > 0), None)
        if p is not None and p.dtype == torch.float32:
            dtype = None             # fp32 experiment: never round the training weights down
        self._move_adapter_weights_to_device(comfy.model_management.get_torch_device(), dtype)

    def inject(self):
        cur = getattr(self.module, "_lfu_hook", None)
        if cur is not None and cur is not self:
            cur.eject()                                  # never two LFU LoRAs on one module
        if self.handle is None:
            self._move_to_device()
            for ex in self.extras:
                ex._move_to_device()
            self.handle = self.module.register_forward_hook(self._lora_hook, with_kwargs=True)
        if not getattr(self.module, "_lfu_forced", False):
            self.module._lfu_prev_force = getattr(self.module, "comfy_force_forward", False)
            self.module.comfy_force_forward = True
            self.module._lfu_forced = True
        self.adapter.multiplier = self.multiplier       # adapters are shared between sets (training 1.0 / strength)
        for ex in self.extras:
            ex.adapter.multiplier = ex.multiplier
        self.active = True
        self.module._lfu_hook = self

    def eject(self):
        if getattr(self.module, "_lfu_hook", None) is self:
            self.module._lfu_hook = None
        self.active = False
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        if getattr(self.module, "_lfu_hook", None) is None and getattr(self.module, "_lfu_forced", False):
            # a stock bypass hook still wrapping forward needs the flag too; else restore what we found
            if "forward" not in self.module.__dict__:
                self.module.comfy_force_forward = getattr(self.module, "_lfu_prev_force", False)
            self.module._lfu_forced = False

    def _lora_hook(self, module, args, kwargs, out):
        if not self.active:
            return None
        x = args[0] if args else next(iter(kwargs.values()))
        y = self._apply(x, out, out)
        for ex in self.extras:
            y = ex._apply(x, out, y)     # out + h_main(x) + h_extra(x): each adapter sees the original output
        return y

    def _apply(self, x, out, y):
        w = self.adapter.lora_down.weight if hasattr(self.adapter, "lora_down") else None
        if w is not None and w.dtype == torch.float32 and x.dtype != torch.float32:
            return self.adapter.g(y + self.adapter.h(x.float(), out).to(out.dtype))
        return self.adapter.g(y + self.adapter.h(x, out))


class _LFUHookSet:
    def __init__(self, hooks):
        self.hooks = hooks

    def activate(self, *_):
        for h in self.hooks:
            h.inject()
        _ACTIVE_SET["set"] = self

    def deactivate(self, *_):
        for h in self.hooks:
            h.eject()
        if _ACTIVE_SET["set"] is self:
            _ACTIVE_SET["set"] = None

    def ensure_active(self):
        if _ACTIVE_SET["set"] is not self:
            self.activate()


def _make_hook_set(model_module, adapters, strength, extra=None):
    """adapters: {weight key ('...weight' or module key): adapter} -> _LFUHookSet (not injected yet).
    Mirrors BypassInjectionManager.create_injections, with the stack-safe hook class.
    extra: [(adapters, multiplier), ...] - further LoRAs applied in the same hook per module (the dislike LoRA,
    multiplier negative). adapters may be None when only the extras apply."""
    finder = BypassInjectionManager()
    layers = {}      # module key -> [(adapter, multiplier)] (main first)
    for ads, mult in [(adapters, strength)] + list(extra or []):
        for key, ad in (ads or {}).items():
            layers.setdefault(key[:-7] if key.endswith(".weight") else key, []).append((ad, mult))
    hooks = []
    for mkey, parts in layers.items():
        module = finder._get_module_by_key(model_module, mkey)
        if module is None or not hasattr(module, "weight"):
            logging.warning("[LFU] adapter target not found: %s", mkey)
            continue
        hook = _LFUBypassHook(module, parts[0][0], multiplier=parts[0][1])   # sets adapter.multiplier
        hook.extras = [_LFUBypassHook(module, ad, multiplier=m) for ad, m in parts[1:]]
        hooks.append(hook)
    return _LFUHookSet(hooks)
TRAIN_DTYPE = torch.bfloat16
# find_modules_at_depth counts the diffusion model itself as depth 1 (nodes_train.py:461-466), so
# depth 1 checkpoints the WHOLE model as one unit (no memory saving). Depth 2 = Krea2 SingleStreamBlocks.
CHECKPOINT_DEPTH = 2
MAX_BATCH_SIZE = 4         # per optimizer step (memory guard)
KTO_EMA_DECAY = 0.9
# D2: cache of LoRA-OFF errors per sample. Up to REF_CACHE_SIZE (sigma, noise seed, e_ref) entries per sample;
# a cached entry is reused with probability min(len(cache)/REF_CACHE_SIZE, REF_REUSE_MAX), otherwise a fresh draw
# is computed and added (dropping the oldest entry when full, so noise instances keep rotating). Once per training run one cached entry is recomputed; if it differs by more than REF_VERIFY_RTOL the
# reference model changed (other LoRAs / checkpoint) and every cache of the session is dropped.
REF_CACHE_SIZE = 8
REF_REUSE_MAX = 0.5    # cap on the reuse probability: never train on a fixed set of (sigma, noise) pairs
REF_VERIFY_RTOL = 0.02
REF_CACHE_FORMAT = 2   # bump to orphan old caches (v2: per-sample conditioning fix)
PROFILE_STEP = os.environ.get("LFU_PROFILE", "") == "1"   # torch.profiler on the 3rd step of force_train runs


# ----------------------------------------------------------------------------
# adapters
# ----------------------------------------------------------------------------

def ensure_adapters(session, model_patcher, rank):
    """Create (or restore from the last snapshot) the session's LoRA adapters once."""
    if session.adapters is not None:
        return
    exp = load_experiment(session)
    lora_dtype = torch.float32 if exp["fp32"] else LORA_DTYPE
    with torch.inference_mode(False), torch.enable_grad():
        # `_setup_lora_adapters_bypass` also registers BiasDiff *weight wrappers* on the patcher it is
        # given. Give it a throwaway clone (weight_wrapper_patches is copied on clone,
        # model_patcher.py:457) and keep only the bypass-able weight adapters.
        scratch = model_patcher.clone()
        # Snapshot tensors may have been loaded inside ComfyUI's inference_mode (session restore runs from a
        # node) -> they are "inference tensors" and can never get requires_grad. Clone them out here.
        existing = {k: v.detach().clone() for k, v in (session.lora_sd or {}).items()}
        # LoRAAdapter.load looks for "<module>.lora_up.weight" (standard keys); snapshots written before
        # 2026-12-09 used "<module>.weight.lora_up.weight" and were silently NOT restored -> normalise both.
        existing = S.to_standard_lora_keys(existing)
        # _create_weight_adapter reads alpha from "<module>.weight.alpha" (nodes_train.py:719), not "<module>.alpha"
        for k in [k for k in existing if k.endswith(".alpha")]:
            existing.setdefault(k[: -len(".alpha")] + ".weight.alpha", existing[k])
        n_existing = sum(1 for k in existing if k.endswith(".lora_up.weight"))
        lora_sd, _all, manager = _setup_lora_adapters_bypass(scratch, existing, "LoRA", lora_dtype, int(rank))
        del scratch, _all, lora_sd
        adapters = {k: manager.adapters[k][0] for k in sorted(manager.adapters)}
        if exp["layer_filter"]:
            # Excluded modules keep their (zero-effect) hook and are only frozen: a module without the hook runs
            # on weights that generation left as inference tensors, which autograd refuses to save.
            session.frozen_adapters = {k for k in adapters if not re.search(exp["layer_filter"], k)}
            logging.info("[LFU] layer_filter trains %d of %d adapters",
                         len(adapters) - len(session.frozen_adapters), len(adapters))
        if exp["standard_init"] and not n_existing:
            for ad in adapters.values():
                torch.nn.init.kaiming_uniform_(ad.lora_down.weight, a=5 ** 0.5)
                torch.nn.init.zeros_(ad.lora_up.weight)
        params = {}
        for mkey, ad in adapters.items():
            for pname, p in ad.named_parameters():
                params[f"{mkey}.{pname}"] = p
        session.adapters = adapters
        session.params = params
        if adapters:
            first = next(iter(adapters.values()))
            session.rank = int(first.rank)
        session.lora_sd = None  # tensors were copied into the adapters
        logging.info("[LFU] session %s: %d LoRA adapters (rank %s), restored from snapshot: %d",
                     session.name, len(adapters), session.rank, n_existing)
        if n_existing and n_existing != len(adapters):
            logging.warning("[LFU] snapshot covers %d of %d adapters (different model or rank?)",
                            n_existing, len(adapters))


def _revive_inference_params(session):
    """Adapters injected for generation are moved to the GPU by ComfyUI *inside* inference_mode (bypass inject ->
    module.to()), which turns their parameters into inference tensors that can never require grad. Replace such
    parameters with normal copies (call outside inference_mode) and re-point session.params and the optimizer.
    Returns the number of replaced parameters."""
    remap = {}
    for ad in session.adapters.values():
        for mod in ad.modules():
            for pname, p in list(mod._parameters.items()):
                if p is not None and p.is_inference():
                    # alpha (0-dim) stays frozen like in LoraDiff; up/down must be trainable again, otherwise a
                    # freshly created optimizer (after a restart) finds no params (2026-12-09)
                    newp = torch.nn.Parameter(p.detach().clone(), requires_grad=p.ndim > 0)
                    mod._parameters[pname] = newp
                    remap[id(p)] = newp
    if not remap:
        return 0
    params = {}
    for mkey, ad in session.adapters.items():
        for pname, p in ad.named_parameters():
            params[f"{mkey}.{pname}"] = p
    session.params = params
    opt = session.optimizer
    if opt is not None:
        for g in opt.param_groups:
            g["params"] = [remap.get(id(p), p) for p in g["params"]]
        new_state = {remap.get(id(p), p): st for p, st in opt.state.items()}
        opt.state.clear()
        opt.state.update(new_state)
    logging.info("[LFU] %d adapter parameters were inference tensors (moved during generation); revived", len(remap))
    return len(remap)


def build_base_model(model):
    """A/B comparison: `model` (the generation base, no LFU LoRA) as a clone that actively switches any LFU
    LoRA off at each apply_model. Needed because the LFU forward hooks live on the shared modules: if the
    LoRA patcher is not unloaded before this one runs (dynamic VRAM), a plain clone would still get the LoRA."""
    m = model.clone()

    def _lfu_off(executor, *args, **kwargs):
        s = _ACTIVE_SET["set"]
        if s is not None:
            s.deactivate()      # the LoRA model's own wrapper re-activates it on its next step
        return executor(*args, **kwargs)

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "learn_from_use_off", _lfu_off)
    return m


def strip_lfu_lora(model):
    """The generation model given to the feedback node, with the LFU LoRA taken off: drops the injection and the
    re-activating wrapper that build_inference_model added (clones made after it, e.g. by a turbo LoRA loader,
    carry both), then switches any active LFU set off at each step like build_base_model.
    Used to draw inpaint corrections: a correction drawn with the LoRA feeds the LoRA's own look back in as a
    training target, which in closed-loop tests (2026-12-18) built up wrinkled, embossed textures over 25-35
    cycles; drawn without it the texture stayed close to the original while corrections were learned as well."""
    m = model.clone()
    if hasattr(m, "remove_injections"):
        m.remove_injections("learn_from_use")
    else:
        getattr(m, "injections", {}).pop("learn_from_use", None)
    apply_model = comfy.patcher_extension.WrappersMP.APPLY_MODEL
    if hasattr(m, "remove_wrappers_with_key"):
        m.remove_wrappers_with_key(apply_model, "learn_from_use")
    else:
        getattr(m, "wrappers", {}).get(apply_model, {}).pop("learn_from_use", None)
    return build_base_model(m)


def _set_multiplier(session, value):
    for ad in session.adapters.values():
        ad.multiplier = value


def _inference_adapters(model, session, strength):
    """The session's adapters ready for generation, or None (strength 0, nothing learned yet)."""
    if strength == 0:
        return None
    if session.adapters is None:
        if session.lora_sd is None:
            return None  # nothing learned yet
        ensure_adapters(session, model, session.rank or 8)
    return session.adapters or None


def build_inference_model(model, session, strength, dislike_strength=0.0):
    """model.clone() with the session's adapters injected in bypass mode (no grad needed).
    dislike_strength > 0: the dislike LoRA (session.dislike) is subtracted with that weight, in the same hook:
    out + strength * h_main(x) - dislike_strength * h_dislike(x)."""
    main = _inference_adapters(model, session, strength)
    neg = _inference_adapters(model, session.dislike, dislike_strength)
    if main is None and neg is None:
        return model
    m = model.clone()
    hs = _make_hook_set(m.model, main, strength,
                        extra=[(neg, -float(dislike_strength))] if neg is not None else None)
    m.set_injections("learn_from_use", [comfy.patcher_extension.PatcherInjection(
        inject=hs.activate, eject=hs.deactivate)])

    def _ensure_lfu_hooks(executor, *args, **kwargs):
        # cheap (one identity check per step): re-take the modules if another LFU set (training, an older
        # generation's patcher) became active while this patcher still counts as injected
        hs.ensure_active()
        return executor(*args, **kwargs)

    # clones (e.g. a turbo LoRA loader after this node) copy model_options -> the wrapper follows the model
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "learn_from_use", _ensure_lfu_hooks)
    return m


# ----------------------------------------------------------------------------
# sampler with LoRA-ON vs LoRA-OFF loss
# ----------------------------------------------------------------------------

class LFUTrainSampler(TrainSampler):
    """TrainSampler with per-sample label/mask aware loss (sft / kto)."""

    def __init__(self, *, session, mode, beta, labels, masks, ids, must_idx, ref_cache, profile=False,
                 kinds=None, lose_latents=None, w_like=1.0, w_dislike=1.0, anchor_weight=1.0,
                 start_params=None, exp=None, **kwargs):
        super().__init__(None, **kwargs)
        # kinds: per dataset index "like" / "dislike" / "pair"; lose_latents: dataset index -> loser latent
        # (already through process_latent_in, same shape as the winner) for "pair" items.
        self.kinds = kinds if kinds is not None else ["like" if l > 0 else "dislike" for l in labels]
        self.lose_latents = lose_latents or {}
        self.exp = exp or dict(EXPERIMENT_DEFAULTS)
        self.draw_log = []        # (sample id, sigma) of every draw, for the experiment log
        self.profile = profile    # profile the 3rd step with torch.profiler (benchmark runs only)
        self.profile_path = None
        self.session = session
        self.mode = mode
        self.beta = float(beta)
        self.labels = labels      # +1 like / -1 dislike, indexed by dataset index
        self.masks = masks        # [H,W] float tensor or None
        self.ids = ids
        self.must_idx = must_idx  # dataset indices of not-yet-trained items (always preferred)
        self.w_like = float(w_like)          # KTO class weights (majority class down-weighted)
        self.w_dislike = float(w_dislike)
        self.anchor_weight = float(anchor_weight)   # outside-mask prior preservation (masked kto items)
        self.stats = {}           # id -> [(e_theta, e_ref|None), ...]
        self.r_log = {}           # id -> [r, ...] (kto singles: reward; pairs: DPO margin)
        self.anchor_log = {}      # id -> [anchor, ...] (masked kto items)
        self.anchor_vals = []
        self.sat_n = 0            # single kto loss terms with |r - z| > 5 / all single kto loss terms
        self.sat_total = 0
        # Anchor base = the LoRA as it was when this training run started (not LoRA OFF: an OFF base keeps
        # pulling already-learned fixes back). start_params: name -> tensor (train()'s backup).
        self.start_params = start_params
        self._start_dev = None    # start_params moved to the adapters' device (lazily, once)
        self._base_preds = {}     # batch position (singles) -> detached start-of-run prediction [C,(T,),H,W]
        self._params_moved = False   # False until the first optimizer step of this run
        self.z_log = []
        self.ref_cache = ref_cache  # id -> [[sigma, seed, e_ref], ...]
        self.ref_verified = False
        self.ref_invalidated = False
        self.ref_live = 0         # reference forwards actually run (per sample)
        self.ref_cached = 0       # reference forwards skipped thanks to the cache
        self._cur_draws = None    # per batch item: (sigma, seed, cached_e_ref | None)
        self.timing = {"ref": 0.0, "fwd": 0.0, "bwd": 0.0, "steps": 0, "step_total": 0.0}
        self._t_step = None

    @staticmethod
    def _now():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    # -- (sigma, noise) draws, possibly from the ref cache ----------------------
    def _draw(self, model_wrap, idx):
        # TODO: pair items (Diffusion-DPO) have no ref cache yet (needs e_refw/e_refl per (sigma, noise)).
        is_pair = self.kinds[idx] == "pair"
        entries = [] if is_pair else self.ref_cache.setdefault(self.ids[idx], [])
        reuse_p = min(len(entries) / REF_CACHE_SIZE, REF_REUSE_MAX)
        if self.mode == "kto" and entries and random.random() < reuse_p:
            sigma, seed, e_ref = random.choice(entries)
            return float(sigma), int(seed), float(e_ref)
        lo = min(max(float(self.exp["sigma_min"]), 1e-3), 0.95)
        while True:
            if self.exp["sigma"] == "logit_normal":
                sigma = min(1.0 / (1.0 + math.exp(-random.gauss(0.0, 1.0))), 1.0)
            elif self.exp["sigma"] == "logit_normal_shift":
                # SD3/Flux style: t ~ logit-normal, then through the model's own (shifted) schedule
                u = min(max(1.0 / (1.0 + math.exp(-random.gauss(0.0, 1.0))), 1e-3), 1.0 - 1e-3)
                sigma = float(model_wrap.inner_model.model_sampling.percent_to_sigma(1.0 - u))
            elif self.exp["sigma"] == "uniform":
                sigma = random.uniform(lo, float(self.exp["sigma_max"]))
            elif self.exp["sigma"] == "decay":
                sigma = random.uniform(1e-3, 1.0)
                start, end, high = (float(self.exp[k]) for k in ("decay_start", "decay_end", "high_noise_weight"))
                if random.random() > _decay_weight(1.0 - sigma, start, end, high):
                    continue
            else:
                sigma = float(model_wrap.inner_model.model_sampling.percent_to_sigma(torch.rand((1,)).item()))
            if sigma >= lo or self.exp["sigma_min"] <= 0:
                break
        if self.exp["sigma"] == "logit_normal":
            sigma = max(sigma, 1e-3)
        self.draw_log.append((self.ids[idx], sigma))
        return sigma, random.getrandbits(31), None

    def _anchor_on(self, idx):
        return self.mode == "kto" and self.anchor_weight > 0 and self.masks[idx] is not None

    @staticmethod
    def _cache_add(entries, item):
        if len(entries) >= REF_CACHE_SIZE:
            entries.pop(0)
        entries.append(item)

    @staticmethod
    def _noise(shape, seed, like):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        return torch.randn(tuple(shape), generator=g, dtype=torch.float32).to(device=like.device, dtype=like.dtype)

    def _ref_errors(self, model_wrap, xt, sigmas, x0, cond, indicies, extra_args, dataset_size, subset,
                    return_pred=False):
        """LoRA-OFF masked error for batch positions `subset` -> list of floats
        (return_pred: (list, detached prediction tensor [len(subset), ...]))."""
        sub_idx = [indicies[b] for b in subset]
        _set_multiplier(self.session, 0.0)
        try:
            with torch.no_grad():
                pred = self._predict(model_wrap, xt[subset].detach(), sigmas[subset].detach(), cond, sub_idx,
                                     extra_args, dataset_size)
                e = self._reduce((pred - x0[subset]) ** 2, sub_idx)
        finally:
            _set_multiplier(self.session, 1.0)   # must be 1.0 again before backward recompute
        self.ref_live += len(subset)
        vals = [v.item() for v in e]
        return (vals, pred.detach()) if return_pred else vals

    def _pair_ref(self, model_wrap, p, cond, extra_args, dataset_size):
        """LoRA-OFF masked errors (winner, loser) for one pair at the pair's shared (sigma, eps)."""
        idx = p["idx"]
        _set_multiplier(self.session, 0.0)
        try:
            with torch.no_grad():
                pw = self._predict(model_wrap, p["xt_w"].detach(), p["sig"], cond, [idx], extra_args, dataset_size)
                pl = self._predict(model_wrap, p["xt_l"].detach(), p["sig"], cond, [idx], extra_args, dataset_size)
                ew = self._reduce((pw - p["x0_w"]) ** 2, [idx])
                el = self._reduce((pl - p["x0_l"]) ** 2, [idx])
        finally:
            _set_multiplier(self.session, 1.0)   # must be 1.0 again before backward recompute
        self.ref_live += 2
        return ew, el

    def _kto_ref(self, model_wrap, xt, sigmas, x0, cond, indicies, extra_args, dataset_size):
        """e_ref for the batch: cached values where available, live forwards otherwise (+ one verification)."""
        draws = self._cur_draws
        cached = [d[2] for d in draws]
        vals = list(cached)
        need = [b for b, c in enumerate(cached) if c is None]
        verify_b = None
        if not self.ref_verified:
            verify_b = next((b for b, c in enumerate(cached) if c is not None), None)
            if verify_b is not None:
                need.append(verify_b)
                self.ref_verified = True
        if need:
            need_vals = self._ref_errors(model_wrap, xt, sigmas, x0, cond, indicies, extra_args, dataset_size, need)
            for b, v in zip(need, need_vals):
                if b == verify_b:
                    c = cached[b]
                    if abs(v - c) > REF_VERIFY_RTOL * max(abs(c), 1e-8):
                        logging.warning("[LFU] reference model changed (cached e_ref %.6f vs %.6f); "
                                        "dropping the session's ref cache", c, v)
                        self.ref_invalidated = True
                        for k in self.ref_cache:
                            self.ref_cache[k] = []
                vals[b] = v
                if cached[b] is None:
                    sid = self.ids[indicies[b]]
                    entries = self.ref_cache.setdefault(sid, [])
                    self._cache_add(entries, [draws[b][0], draws[b][1], v])
        stale = []
        if self.ref_invalidated:
            # cached values in this same batch are stale too -> recompute them (and the verify one) and
            # put the fresh values back into the now-empty cache
            stale = [b for b, c in enumerate(cached) if c is not None and b not in need]
            if stale:
                for b, v in zip(stale, self._ref_errors(model_wrap, xt, sigmas, x0, cond, indicies,
                                                        extra_args, dataset_size, stale)):
                    vals[b] = v
            for b in stale + ([verify_b] if verify_b is not None else []):
                entries = self.ref_cache.setdefault(self.ids[indicies[b]], [])
                self._cache_add(entries, [draws[b][0], draws[b][1], vals[b]])
        self.ref_cached += sum(1 for b, c in enumerate(cached) if c is not None and b not in need and b not in stale)
        return torch.tensor(vals, device=xt.device, dtype=torch.float32)

    # -- index selection: new feedback first, then random fill ------------------
    def _pick(self, dataset_size, k):
        k = min(k, dataset_size)
        must = list(self.must_idx)
        random.shuffle(must)
        chosen = must[:k]
        if len(chosen) < k:
            rest = [i for i in range(dataset_size) if i not in set(chosen)]
            chosen += random.sample(rest, k - len(chosen))
        return chosen

    # -- per-sample masked error ---------------------------------------------------
    def _reduce(self, err, indicies):
        """err: [B, C, (T,) H, W] -> [B] (mask weighted mean over each sample)."""
        h, w = err.shape[-2:]
        out = []
        for b, idx in enumerate(indicies):
            e = err[b]
            m = self.masks[idx]
            if m is None:
                out.append(e.mean())
                continue
            mm = F.interpolate(m.to(err.device, torch.float32)[None, None], size=(h, w), mode="area")
            mm = mm.reshape((1,) * (e.ndim - 2) + (h, w))
            denom = mm.expand_as(e).sum()
            if denom.item() < 1e-6:
                out.append(e.mean())
            else:
                out.append((mm * e).sum() / denom)
        return torch.stack(out)

    def _sft_loss(self, err, sigmas, indicies):
        """Per-sample sft loss [B] from the squared x0 error (mask-weighted mean; "velocity" = / sigma^2)."""
        e = self._reduce(err, indicies)
        return e / sigmas.detach().float().reshape(-1) ** 2 if self.exp["loss_space"] == "velocity" else e

    def _outside_mask(self, e, idx):
        """1 - mask at latent resolution, broadcast to e ([C,(T,),H,W]); None if (almost) nothing is outside."""
        h, w = e.shape[-2:]
        mm = F.interpolate(self.masks[idx].to(e.device, torch.float32)[None, None], size=(h, w), mode="area")
        o = (1.0 - mm).reshape((1,) * (e.ndim - 2) + (h, w)).expand_as(e)
        return None if o.sum().item() < 1e-6 else o

    def _anchor(self, pred_theta, pred_base, x0, idx):
        """Outside-mask drift of the LoRA from the start-of-run LoRA, relative to that base's own error there
        (all [C,(T,),H,W])."""
        o = self._outside_mask(pred_theta, idx)
        if o is None:
            return pred_theta.new_zeros(())
        num = (o * (pred_theta - pred_base) ** 2).sum()
        den = (o * (pred_base - x0) ** 2).sum().clamp_min(1e-8)
        return num / den

    def _anchor_bases(self, model_wrap, xt, sigmas, cond, s_idx, extra_args, dataset_size):
        """Detached predictions of the start-of-run LoRA for the anchored items -> {position in s_idx: pred}.
        Empty on the first step of a run: the LoRA still equals its start, so the anchor and its gradient are 0."""
        pos = [k for k, idx in enumerate(s_idx) if self._anchor_on(idx)]
        if not pos or not self._params_moved or not self.start_params:
            return {}
        params = self.session.params
        if self._start_dev is None:
            self._start_dev = {n: self.start_params[n].to(p.device) for n, p in params.items()
                               if n in self.start_params}
        cur = {}
        try:
            with torch.no_grad():
                for n, t in self._start_dev.items():
                    cur[n] = params[n].detach().clone()
                    params[n].copy_(t)
                pred = self._predict(model_wrap, xt[pos].detach(), sigmas[pos].detach(), cond,
                                     [s_idx[k] for k in pos], extra_args, dataset_size)
        finally:
            # current weights back before the LoRA-ON forward (and its checkpoint recompute in backward)
            with torch.no_grad():
                for n, t in cur.items():
                    params[n].copy_(t)
        return {k: pred[j].detach() for j, k in enumerate(pos)}

    def _predict(self, model_wrap, xt, sigmas, cond, idx_list, extra_args, dataset_size):
        """One forward per sample with ITS OWN conditioning.
        ComfyUI's _calc_cond_batch applies every entry of conds["positive"] to the WHOLE batch and averages
        the results, so passing [cond[i] for i in batch] (as upstream TrainSampler does) runs B x B samples
        and trains each sample on the mean prediction of all B prompts. Per-sample calls avoid both."""
        outs = []
        with torch.autocast(xt.device.type, dtype=self.training_dtype):
            for b, i in enumerate(idx_list):
                model_wrap.conds["positive"] = [cond[i]]
                extra = make_batch_extra_option_dict(extra_args, [i], full_size=dataset_size)
                outs.append(model_wrap(xt[b:b + 1], sigmas[b:b + 1], **extra).float())
        return torch.cat(outs, dim=0)

    def fwd_bwd(self, model_wrap, batch_sigmas, batch_noise, batch_latent, cond, indicies,
                extra_args, dataset_size, bwd=True):
        if not (self.profile and self.timing["steps"] == 2 and self.profile_path is None):
            return self._fwd_bwd(model_wrap, batch_sigmas, batch_noise, batch_latent, cond, indicies,
                                 extra_args, dataset_size, bwd)
        from torch.profiler import profile, ProfilerActivity
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        with profile(activities=acts, record_shapes=True) as prof:
            loss = self._fwd_bwd(model_wrap, batch_sigmas, batch_noise, batch_latent, cond, indicies,
                                 extra_args, dataset_size, bwd)
            self._now()
        ka = prof.key_averages()
        cond_shapes = []
        try:
            for i in indicies:
                c = cond[i]
                mc = c.get("model_conds", {}) if isinstance(c, dict) else {}
                cond_shapes.append({k: tuple(getattr(v, "cond", v).shape) for k, v in mc.items()
                                    if hasattr(getattr(v, "cond", v), "shape")})
        except Exception:
            cond_shapes = ["?"]
        sort_dev = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
        parts = [
            f"# LFU profile (one step, incl. ref forward), latent {tuple(batch_latent.shape)}, "
            f"compute dtype {self.training_dtype}, in_training={comfy.model_management.in_training}",
            f"conds: {cond_shapes}",
            "\n## by device time\n", ka.table(sort_by=sort_dev, row_limit=30),
            "\n## by self CPU time\n", ka.table(sort_by="self_cpu_time_total", row_limit=15),
            "\n## matmul/attention by input shape (device time)\n",
            prof.key_averages(group_by_input_shape=True).table(sort_by=sort_dev, row_limit=25),
        ]
        self.profile_path = os.path.join(self.session.dir, f"profile_v{self.session.lora_version + 1}.txt")
        try:
            with open(self.profile_path, "w", encoding="utf-8") as f:
                f.write("\n".join(parts))
            logging.info("[LFU] profile written: %s (this step's timing includes profiler overhead)",
                         self.profile_path)
        except OSError:
            logging.exception("[LFU] could not write profile")
        return loss

    def _fwd_bwd(self, model_wrap, batch_sigmas, batch_noise, batch_latent, cond, indicies,
                 extra_args, dataset_size, bwd=True):
        ms = model_wrap.inner_model.model_sampling
        n = len(indicies)
        kto = self.mode == "kto"
        pair_pos = [b for b, i in enumerate(indicies) if self.kinds[i] == "pair"]
        pair_set = set(pair_pos)
        single_pos = [b for b in range(n) if b not in pair_set]

        def sub(t, pos):   # identical tensor when the batch holds only singles (unchanged behaviour)
            return t if len(pos) == n else t[pos]

        # --- pair items: (sigma, eps) shared by the winner and loser noisy inputs (Diffusion-DPO) ---
        pairs = []
        for b in pair_pos:
            idx = indicies[b]
            sig = batch_sigmas[b:b + 1].detach().clone()
            eps = batch_noise[b:b + 1]
            x_w = batch_latent[b:b + 1]
            p = {"b": b, "idx": idx, "sig": sig, "x0_w": x_w.float(),
                 "xt_w": ms.noise_scaling(sig, eps.clone(), x_w, False)}
            if kto:
                x_l = self.lose_latents[idx].to(device=batch_latent.device, dtype=batch_latent.dtype)
                if x_l.shape != x_w.shape:
                    raise RuntimeError(f"[LFU] pair latent shape mismatch: winner {tuple(x_w.shape)} "
                                       f"vs loser {tuple(x_l.shape)}")
                p["x0_l"] = x_l.float()
                p["xt_l"] = ms.noise_scaling(sig, eps.clone(), x_l, False)
            pairs.append(p)

        # --- single items (like / dislike) ---
        s_idx = [indicies[b] for b in single_pos]
        if single_pos:
            s_sig = sub(batch_sigmas, single_pos)
            xt = ms.noise_scaling(s_sig, sub(batch_noise, single_pos), sub(batch_latent, single_pos), False)
            x0 = ms.noise_scaling(torch.zeros_like(s_sig), torch.zeros_like(sub(batch_noise, single_pos)),
                                  sub(batch_latent, single_pos), False).float()

        # --- reference errors: LoRA OFF, same (sigma, noise); cached where possible (D2) ---
        t0 = self._now()
        e_ref = None
        if single_pos and kto:
            saved_draws = self._cur_draws
            if len(single_pos) != n:
                self._cur_draws = [saved_draws[b] for b in single_pos]
            try:
                e_ref = self._kto_ref(model_wrap, xt, s_sig, x0, cond, s_idx, extra_args, dataset_size)
            finally:
                self._cur_draws = saved_draws
        if kto:
            for p in pairs:
                p["ew_ref"], p["el_ref"] = self._pair_ref(model_wrap, p, cond, extra_args, dataset_size)
        self._base_preds = {}
        if single_pos and kto:
            self._base_preds = self._anchor_bases(model_wrap, xt, s_sig, cond, s_idx, extra_args, dataset_size)
        pair_bases = {}   # position in `pairs` -> start-of-run prediction on the winner's noisy input
        if pairs and kto:
            # winner only: outside the mask the winner and the loser are the same image
            pair_bases = self._anchor_bases(model_wrap, torch.cat([p["xt_w"] for p in pairs]),
                                            torch.cat([p["sig"] for p in pairs]), cond,
                                            [p["idx"] for p in pairs], extra_args, dataset_size)
        t1 = self._now()
        self.timing["ref"] += t1 - t0

        # --- LoRA ON forward (with grad) ---
        parts = []
        if single_pos:
            pred = self._predict(model_wrap, xt.requires_grad_(True), s_sig.requires_grad_(True), cond,
                                 s_idx, extra_args, dataset_size)
            e_theta = self._reduce((pred - x0) ** 2, s_idx)
            if not kto:
                term = self._sft_loss((pred - x0) ** 2, s_sig, s_idx)
                parts.append(term)
            else:
                r = self.beta * (torch.log(e_ref.clamp_min(1e-8)) - torch.log(e_theta.clamp_min(1e-8)))
                with torch.no_grad():
                    bm = r.mean().item()
                    ema = self.session.kto_ema
                    ema = bm if ema is None else KTO_EMA_DECAY * ema + (1.0 - KTO_EMA_DECAY) * bm
                    self.session.kto_ema = ema
                    z = max(ema, 0.0)
                    self.z_log.append(z)
                    self.sat_n += int(((r - z).abs() > 5).sum().item())
                    self.sat_total += r.numel()
                lab = torch.tensor([self.labels[i] for i in s_idx], device=r.device, dtype=r.dtype)
                loss_like = 1.0 - torch.sigmoid(r - z)
                loss_dislike = 1.0 - torch.sigmoid(z - r)
                term = torch.where(lab > 0, self.w_like * loss_like, self.w_dislike * loss_dislike)
                if self._base_preds:
                    anc = [self._anchor(pred[k], self._base_preds[k], x0[k], s_idx[k]) if k in self._base_preds
                           else r.new_zeros(()) for k in range(len(s_idx))]
                    term = term + self.anchor_weight * torch.stack(anc)
                    for k in self._base_preds:
                        self.anchor_log.setdefault(self.ids[s_idx[k]], []).append(anc[k].item())
                        self.anchor_vals.append(anc[k].item())
                parts.append(term)
                for k, idx in enumerate(s_idx):
                    self.r_log.setdefault(self.ids[idx], []).append(r[k].item())
            for k, idx in enumerate(s_idx):
                self.stats.setdefault(self.ids[idx], []).append(
                    (e_theta[k].item(), None if e_ref is None else float(e_ref[k]))
                )

        for j, p in enumerate(pairs):
            idx = p["idx"]
            sig = p["sig"].clone().requires_grad_(True)
            pw = self._predict(model_wrap, p["xt_w"].requires_grad_(True), sig, cond, [idx], extra_args, dataset_size)
            ew = self._reduce((pw - p["x0_w"]) ** 2, [idx])
            if not kto:
                # sft: the corrected image only (the loser is used only by diff_mask, to weight the mask)
                parts.append(self._sft_loss((pw - p["x0_w"]) ** 2, p["sig"], [idx]))
                self.stats.setdefault(self.ids[idx], []).append((ew.item(), None))
                continue
            pl = self._predict(model_wrap, p["xt_l"].requires_grad_(True), sig, cond, [idx], extra_args, dataset_size)
            el = self._reduce((pl - p["x0_l"]) ** 2, [idx])
            r_pair = self.beta * ((torch.log(p["ew_ref"].clamp_min(1e-8)) - torch.log(ew.clamp_min(1e-8)))
                                  - (torch.log(p["el_ref"].clamp_min(1e-8)) - torch.log(el.clamp_min(1e-8))))
            term = -F.logsigmoid(r_pair)
            if j in pair_bases:
                # the DPO term only sees the masked region -> hold the rest of the image in place
                anc = self._anchor(pw[0], pair_bases[j], p["x0_w"][0], idx)
                term = term + self.anchor_weight * anc
                self.anchor_log.setdefault(self.ids[idx], []).append(anc.item())
                self.anchor_vals.append(anc.item())
            parts.append(term)
            self.r_log.setdefault(self.ids[idx], []).append(r_pair.item())
            self.stats.setdefault(self.ids[idx], []).append(
                ((ew - el).item(), (p["ew_ref"] - p["el_ref"]).item())
            )
        loss = torch.cat(parts).mean()
        t2 = self._now()
        self.timing["fwd"] += t2 - t1

        if bwd:
            (torch.cat(parts).sum() / (sum(q.numel() for q in parts) * self.grad_acc)).backward()
            self.timing["bwd"] += self._now() - t2
        return loss

    def _step_mark(self):
        """Called at the start of every step: interval between two marks = one full step incl. optimizer.step."""
        t = self._now()
        if self._t_step is not None:
            self.timing["step_total"] += t - self._t_step
            self.timing["steps"] += 1
            self._params_moved = True     # an optimizer step has run since the start of this training run
        self._t_step = t

    # -- step functions: same as TrainSampler but with _pick() --------------------
    def _train_step_standard_mode(self, model_wrap, cond, extra_args, noisegen, latent_image, dataset_size, pbar):
        self._step_mark()
        indicies = self._pick(dataset_size, self.batch_size)
        batch_latent = torch.stack([latent_image[i] for i in indicies])
        # (sigma, noise seed) per sample, possibly from the ref cache; noise is regenerated from the seed
        self._cur_draws = [self._draw(model_wrap, i) for i in indicies]
        batch_noise = torch.stack([self._noise(latent_image[i].shape, d[1], batch_latent)
                                   for i, d in zip(indicies, self._cur_draws)])
        batch_sigmas = torch.tensor([d[0] for d in self._cur_draws]).to(batch_latent.device)
        loss = self.fwd_bwd(model_wrap, batch_sigmas, batch_noise, batch_latent, cond, indicies,
                            extra_args, dataset_size, bwd=True)
        if self.loss_callback:
            self.loss_callback(loss.item())
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    def _train_step_multires_mode(self, model_wrap, cond, extra_args, noisegen, latent_image, dataset_size, pbar):
        self._step_mark()
        # batch_size == 1 in this mode - and it must stay so: _anchor_bases() swaps the LoRA weights in place,
        # which would corrupt an earlier sample's not-yet-backpropagated graph within the same step
        indicies = self._pick(dataset_size, self.batch_size)
        total_loss = 0
        for index in indicies:
            single_latent = self.real_dataset[index].to(latent_image)
            self._cur_draws = [self._draw(model_wrap, index)]
            sigma, seed, _ = self._cur_draws[0]
            batch_noise = self._noise(single_latent.shape, seed, single_latent)
            batch_sigmas = torch.tensor([sigma]).to(single_latent.device)
            loss = self.fwd_bwd(model_wrap, batch_sigmas, batch_noise, single_latent, cond, [index],
                                extra_args, dataset_size, bwd=False)
            total_loss = total_loss + loss
        total_loss = total_loss / self.grad_acc / len(indicies)
        tb = self._now()
        total_loss.backward()
        self.timing["bwd"] += self._now() - tb
        if self.loss_callback:
            self.loss_callback(total_loss.item())
        pbar.set_postfix({"loss": f"{total_loss.item():.4f}"})


# ----------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------

def _materialize(obj):
    """Deep-copy tensors so they are normal (non-inference) tensors. Call inside inference_mode(False)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _materialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_materialize(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_materialize(v) for v in obj)
    return obj


def _align_optimizer_state(optimizer):
    """Move optimizer state onto each param's device/dtype.
    State restored from state.pt is put where the params were at load time (CPU); the bypass hook later moves
    the adapters to the GPU in place (bypass.py:221), leaving the state behind. `step` may stay on CPU."""
    for p, st in optimizer.state.items():
        for k, v in list(st.items()):
            if k == "step" or not isinstance(v, torch.Tensor):
                continue
            if v.device != p.device or (v.is_floating_point() and v.dtype != p.dtype):
                st[k] = v.to(device=p.device, dtype=p.dtype if v.is_floating_point() else v.dtype)


def small_latent_hw(h, w, target_px, ratio, multiple=2):
    """Latent (h, w) whose pixel area is about target_px^2 (aspect kept, never upscales), or None = keep as is."""
    if not target_px or target_px <= 0:
        return None
    cur = float(h * w) * ratio * ratio
    tgt = float(target_px) ** 2
    if cur <= tgt:
        return None
    s = (tgt / cur) ** 0.5
    nh = max(multiple, int(round(h * s / multiple)) * multiple)
    nw = max(multiple, int(round(w * s / multiple)) * multiple)
    return None if (nh, nw) == (h, w) else (nh, nw)


CROP_JITTER = 0.1   # unmasked samples: the crop window is centered, then shifted by up to +/- this fraction of the side


def crop_origin(h, w, nh, nw, mask=None, u=0.5, v=0.5):
    """Top-left (y0, x0) of an (nh, nw) window inside a latent of (h, w). Pure index math, no rescaling.
    mask: optional [Hm, Wm] tensor covering the whole image (any resolution). With a mask the window contains the
    mask's bounding box if it fits (else it is centered on the box); u, v in [0, 1) pick the position among the
    origins that still satisfy that (0.5 = middle). Without a mask the window is centered and shifted by
    (u - 0.5) * 2 * CROP_JITTER * side (0.5 = exact center), clamped to the latent."""
    box = None
    if mask is not None and mask.numel():
        ys = torch.nonzero((mask > 0.5).any(dim=1)).flatten()
        xs = torch.nonzero((mask > 0.5).any(dim=0)).flatten()
        if ys.numel() and xs.numel():
            sy, sx = mask.shape[-2] / h, mask.shape[-1] / w
            box = (int(ys[0].item() / sy), min(h, int(math.ceil((ys[-1].item() + 1) / sy))),
                   int(xs[0].item() / sx), min(w, int(math.ceil((xs[-1].item() + 1) / sx))))

    def axis(lo_b, hi_b, n, size, f):
        if box is None:
            return min(max(0, int(round((size - n) / 2 + (f - 0.5) * 2 * CROP_JITTER * size))), size - n)
        elif hi_b - lo_b <= n:
            lo, hi = max(0, hi_b - n), min(lo_b, size - n)
        else:
            lo = hi = min(max(0, int(round((lo_b + hi_b) / 2 - n / 2))), size - n)
        return min(hi, lo + int(f * (hi - lo + 1)))
    b = box or (0, h, 0, w)
    return axis(b[0], b[1], nh, h, u), axis(b[2], b[3], nw, w, v)


def crop_hw(t, y0, x0, nh, nw):
    """t[..., y0:y0+nh, x0:x0+nw] (latents [1,C,H,W] or [1,C,T,H,W]: only the last two dims)."""
    return t[..., y0:y0 + nh, x0:x0 + nw]


REPLAY_SOLVED_MARGIN = 1.0   # smoothed margin above which a sample counts as already learned (beta 50: ~2% error change)
REPLAY_SOLVED_WEIGHT = 0.1   # relative replay pick weight of already learned samples (unscored samples: 1.0)
REPLAY_FRESH_BOOST = 9.0    # extra replay weight of a never-trained sample, on top of the pool floor of 1
REPLAY_FRESH_HALF = 2.0     # that extra weight halves every this many runs that trained the sample
MARGIN_TAIL = 3              # a run's margin = mean of its last N rewards (one reward = one random sigma -> noisy)
MARGIN_EMA = 0.5             # stored margin = this * previous + (1 - this) * the run's margin, starting from 0
# A sample is drawn into training batches at most this often over all runs, then only kept on record: the node
# stops by itself, and one sample cannot pull the LoRA too far (2026-12 tests at batch 2: a masked like needs about
# 25 steps = 50 draws, more of them left speckles; a pair at 1024 needs about 40 draws, 2026-12-20: 9 latte pairs
# 0/8 at 20, 8/8 at 40 and 60, while longer training also changed unrelated details a little).
# sft only: kto learns much more slowly and already weakens by itself (saturating loss, solved samples replayed less).
DRAW_CAP = {"pair": 40, "like": 50, "dislike": 50}


def _lora_stats(session, backup):
    """Size of the LoRA and of this run's change (report page).
    Effective delta per module = up @ down (alpha/rank scale left out: constant within a session, the trend is
    what matters). ||B A||_F^2 = sum((B^T B) * (A A^T)) -> only r x r products, no full weight matrices.
    The run's change B1 A1 - B0 A0 = [B1, -B0] @ [A1; A0] uses the same identity at rank 2r."""
    def fro2(B, A):
        return float(((B.T @ B) * (A @ A.T)).sum())
    eff2 = step2 = raw2 = rawstep2 = 0.0
    n_eff = 0
    with torch.no_grad():
        for mkey, ad in session.adapters.items():
            names = [n for n, _ in ad.named_parameters()]
            cur, old = {}, {}
            for n in names:
                k = f"{mkey}.{n}"
                if k not in session.params or k not in backup:
                    continue
                cur[n] = session.params[k].detach().float()
                old[n] = backup[k].to(cur[n].device).float()
                raw2 += float(cur[n].pow(2).sum())
                rawstep2 += float((cur[n] - old[n]).pow(2).sum())
            up = next((n for n in cur if "up" in n), None)
            down = next((n for n in cur if "down" in n), None)
            if up is None or down is None:
                continue
            B1, A1 = cur[up].flatten(1), cur[down].flatten(1)
            B0, A0 = old[up].flatten(1), old[down].flatten(1)
            if B1.shape[1] != A1.shape[0]:
                continue
            eff2 += fro2(B1, A1)
            step2 += fro2(torch.cat([B1, -B0], 1), torch.cat([A1, A0], 0))
            n_eff += 1
    return {"lora_norm": math.sqrt(eff2) if n_eff else None,
            "lora_step": math.sqrt(max(step2, 0.0)) if n_eff else None,
            "param_norm": math.sqrt(raw2), "param_step": math.sqrt(rawstep2)}


def _model_sigmas(mp):
    """The model's own noise schedule (incl. any shift) at progress 0, 1/8, ..., 1, plus its shift if it has one:
    to compare the training sigma draws (taken in raw sigma) with where generation actually spends its steps."""
    try:
        ms = mp.get_model_object("model_sampling")
        return {"shift": getattr(ms, "shift", None), "multiplier": getattr(ms, "multiplier", None),
                "type": type(ms).__name__,
                "sigmas": [round(float(ms.percent_to_sigma(p / 8)), 4) for p in range(9)]}
    except Exception as e:   # diagnostics only
        return {"error": repr(e)}


def _decay_weight(t, start, end, high):
    """How often a noise level is trained, 0..1, by generation progress t = 1 - sigma: rises gently from `high` at
    pure noise to 1 at t = 0.2, stays flat until `start`, then falls along a half cosine to 0 at `end`."""
    if t >= end:
        return 0.0
    w = 1.0 if t >= 0.2 else high + (1.0 - high) * (0.5 - 0.5 * math.cos(math.pi * t / 0.2))
    if t > start:
        w *= 0.5 + 0.5 * math.cos(math.pi * (t - start) / (end - start))
    return w


def _diff_mask(mask, win, lose, power):
    """`mask` [H,W] weighted by how much the winner differs from the loser there, so that an inpainted region
    trains mostly where the correction really changed something. Latents are [1, ..., h, w]."""
    d = (win - lose).abs()
    d = d.mean(dim=tuple(range(d.ndim - 2)))
    inside = F.interpolate(mask[None, None], size=d.shape, mode="area")[0, 0] > 0.5
    if not bool(inside.any()):
        return mask
    d = (d / torch.quantile(d[inside], 0.95).clamp_min(1e-6)).clamp(0.0, 1.0) ** power
    return mask * F.interpolate(d[None, None], size=mask.shape, mode="bilinear", align_corners=False)[0, 0]


def _is_solved(margin):
    return margin is not None and margin > REPLAY_SOLVED_MARGIN


def _smooth_margin(prev, run_margin):
    """EMA over a sample's training runs. Starts from 0 so that one lucky run does not mark it as learned."""
    return MARGIN_EMA * (prev or 0.0) + (1.0 - MARGIN_EMA) * run_margin


def _replay_weight(count, margin):
    """`count` = runs that actually trained the sample; None (rated before counts existed) = boost used up."""
    w = 1.0
    if count is not None:
        w += REPLAY_FRESH_BOOST * 0.5 ** (count / REPLAY_FRESH_HALF)
    if _is_solved(margin):
        w *= REPLAY_SOLVED_WEIGHT
    return w


def _pick_replay(old, n, margins, counts):
    """Weighted sampling without replacement (the n smallest exponential arrival times, rate = weight).
    Little-trained samples are favoured; the boost fades as a sample gets trained, so picks drift towards the
    whole pool on their own (also in sft, which has no margins, and in forced runs without new feedback)."""
    if n <= 0 or not old:
        return []
    keys = {i: random.expovariate(_replay_weight(counts.get(i), margins.get(i))) for i in old}
    return sorted(old, key=keys.get)[:n]


def train(model, session, *, train_steps, learning_rate, rank, loss_mode, beta, replay, force=False,
          train_resolution=0, anchor_weight=1.0, timestep_sampling="shift"):
    """Run exactly `train_steps` optimizer steps on not-yet-trained feedback (+ replay).
    force=True: train even without new feedback, on already-trained feedback only (benchmark / extra pass).
    Returns a stats dict, or None if there was nothing to train."""
    if loss_mode == "sft+dislike":      # removed mode (an old saved workflow / script)
        logging.warning("[LFU] loss_mode sft+dislike was removed (dislikes train a separate dislike LoRA in sft); "
                        "using sft")
        loss_mode = "sft"
    new_ids = session.begin_training()    # the caller calls end_training()
    new_per_run = int(load_experiment(session)["new_per_run"])
    if new_per_run > 0:
        if not force:
            return None
        new_ids = new_ids[:new_per_run]
    if not new_ids and not force:
        return None
    if loss_mode == "kto" and beta > 300:
        # 2026-12-10 report: per-sample log ratios are ~0.005 per run, so beta 5 left r ~0.02 (linear regime)
        logging.warning("[LFU] beta=%s: beta scales a log ratio (observed ~0.005; typical beta 20-200); very large "
                        "values saturate the sigmoids - watch saturated_frac in the report", beta)

    # "pair" = D4 inpaint-correction pairs: usable in both modes (kto: Diffusion-DPO, sft: winner only)
    labels_ok = ("like", "pair") if loss_mode == "sft" else ("like", "dislike", "pair")
    if session.train_labels is not None:
        # the dislike LoRA (session.dislike): plain sft on the disliked images, exactly like likes - mask when
        # present, whole image otherwise; kinds/labels only matter to kto, not to _sft_loss.
        # A pair item trains on its LOSER latent (the original), see the swap below.
        if loss_mode != "sft":
            raise ValueError("[LFU] the dislike LoRA is trained with loss_mode=sft only")
        labels_ok = tuple(session.train_labels)
    train_new = [i for i in new_ids if session.label_of(i) in labels_ok]
    if new_ids and not train_new and not force:
        # sft with only dislikes: nothing to learn from, consume them so we do not retry forever
        session.mark_trained(new_ids, {"note": "no usable samples for loss_mode=" + loss_mode})
        return {"steps": 0, "skipped": True}

    old = session.trained_ids(labels=labels_ok)
    draws = session.get_draws(old)
    if loss_mode != "kto":
        old = [i for i in old if draws[i] < DRAW_CAP.get(session.label_of(i), DRAW_CAP["like"])]
    n_replay = max(0, int(replay))
    if not train_new:
        n_replay = max(n_replay, 1)   # forced run without new feedback: at least one old sample
    margins = session.get_margins(old)
    old = session.newest_first(old)
    counts = session.get_train_counts(old)
    replay_ids = _pick_replay(old, n_replay, margins, counts)
    n_replay_recent = len(set(replay_ids) & set(old[:20]))   # stats only
    n_replay_solved = sum(1 for i in replay_ids if _is_solved(margins.get(i)))
    ids = train_new + replay_ids
    if not ids:
        if new_ids:
            session.mark_trained(new_ids, {"note": "no usable samples for loss_mode=" + loss_mode})
        return None

    # KTO class balancing over the whole session (trained + untrained): the majority class is down-weighted
    n_like = len(session.trained_ids(labels=("like",))) + sum(1 for i in session.untrained_ids()
                                                              if session.label_of(i) == "like")
    n_dislike = len(session.trained_ids(labels=("dislike",))) + sum(1 for i in session.untrained_ids()
                                                                    if session.label_of(i) == "dislike")
    w_like = max(0.2, min(1.0, n_dislike / n_like)) if n_like else 1.0
    w_dislike = max(0.2, min(1.0, n_like / n_dislike)) if n_dislike else 1.0

    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()   # report: peak VRAM of this run (incl. the resident model)
    exp = load_experiment(session, {"sigma": TIMESTEP_SAMPLING.get(timestep_sampling, "logit_normal_shift")})
    with torch.inference_mode(False), torch.enable_grad():
        ensure_adapters(session, model, rank)
        if not session.adapters:
            raise RuntimeError("[LFU] no adapters could be created on this model")
        _revive_inference_params(session)

        # ---- dataset ----
        items = [session.load_item(i) for i in ids]
        lat_list = [it["latent"].detach().clone().float() for it in items]       # each [1, ...]
        kinds = ["pair" if it.get("kind") == "pair" else it["label"] for it in items]
        # loser latents of pair items (dataset index -> [1, ...] float32), resized like the winners below
        lose_raw = {k: it["latent_lose"].detach().clone().float() for k, it in enumerate(items)
                    if kinds[k] == "pair"}
        masks = [None if it.get("mask") is None else it["mask"].float() for it in items]
        if not exp["use_mask"]:
            masks = [None] * len(masks)
        # train_resolution is a CAP: a latent above it is cropped (never rescaled: a VAE round trip or latent
        # averaging degrades the target, and the LoRA's own outputs are fed back). Same window for winner, loser
        # and mask; chosen once per run, so it moves between runs.
        res_key = int(train_resolution or 0)
        if res_key > 0:
            ratio = getattr(getattr(model.model, "latent_format", None), "spacial_downscale_ratio", 8)
            orig_shapes = [tuple(l.shape) for l in lat_list]
            for k in range(len(lat_list)):
                h, w = lat_list[k].shape[-2:]
                hw = small_latent_hw(h, w, res_key, ratio)
                if hw is None:
                    continue
                nh, nw = hw
                if loss_mode == "kto":
                    # kto caches reference errors per sample id (+ sigma, noise seed): the window must not move
                    # between runs, so its position is derived from the id instead of random.
                    hsh = zlib.crc32(str(ids[k]).encode())
                    u, v = (hsh & 0xFFFF) / 65536.0, ((hsh >> 16) & 0xFFFF) / 65536.0
                    if masks[k] is None:
                        u = v = 0.5   # unmasked: exact center, no jitter
                else:
                    u, v = random.random(), random.random()
                y0, x0 = crop_origin(h, w, nh, nw, masks[k], u, v)
                lat_list[k] = crop_hw(lat_list[k], y0, x0, nh, nw)
                if k in lose_raw:
                    lose_raw[k] = crop_hw(lose_raw[k], y0, x0, nh, nw)
                if masks[k] is not None:
                    sy, sx = masks[k].shape[-2] / h, masks[k].shape[-1] / w
                    masks[k] = masks[k][int(round(y0 * sy)):int(round((y0 + nh) * sy)),
                                        int(round(x0 * sx)):int(round((x0 + nw) * sx))]
            if any(tuple(l.shape) != s for l, s in zip(lat_list, orig_shapes)):
                logging.info("[LFU] train_resolution %d: latent %s cropped to %s", res_key,
                             orig_shapes[0], tuple(lat_list[0].shape))
        if exp["grid_shift"] and loss_mode != "kto":
            for k in range(len(lat_list)):
                h, w = lat_list[k].shape[-2:]
                if h < 4 or w < 4:
                    continue
                y0, x0 = random.randint(0, 1), random.randint(0, 1)
                lat_list[k] = crop_hw(lat_list[k], y0, x0, h - 2, w - 2)
                if k in lose_raw:
                    lose_raw[k] = crop_hw(lose_raw[k], y0, x0, h - 2, w - 2)
                if masks[k] is not None:
                    sy, sx = masks[k].shape[-2] / h, masks[k].shape[-1] / w
                    masks[k] = masks[k][int(round(y0 * sy)):int(round((y0 + h - 2) * sy)),
                                        int(round(x0 * sx)):int(round((x0 + w - 2) * sx))]
        positive = [_materialize(it["cond"][0]) for it in items]                  # TODO(verify): only the first
        # conditioning entry of every sample is used (CLIPTextEncode-style single entry).
        labels = [1 if it["label"] == "like" else -1 for it in items]   # pairs: unused (kinds decides)
        if exp["diff_mask"] > 0:
            for k, lose in lose_raw.items():
                if masks[k] is not None:
                    masks[k] = _diff_mask(masks[k], lat_list[k], lose, float(exp["diff_mask"]))
        if session.train_labels is not None:
            # dislike LoRA: a pair's original is the sft target (the diff_mask above already weighted the pair's
            # mask by where the original differs from the correction); no winner, no DPO path
            for k, lose in lose_raw.items():
                lat_list[k] = lose
                kinds[k] = "dislike"
            lose_raw = {}
        must_idx = list(range(len(train_new)))
        shapes = {tuple(l.shape) for l in lat_list}
        multires = len(shapes) > 1
        num_images = len(lat_list)
        batch_size = 1 if multires else min(num_images, int(exp["batch_size"]) or MAX_BATCH_SIZE)

        mp = model.clone()
        # TODO(verify): TrainLoraNode also calls mp.set_model_compute_dtype(bf16) (manual_cast_dtype +
        # force_cast_weights). Skipped to keep patches_uuid equal to the inference clone (no model reload);
        # check non-quantized layers of the int8 Krea2 checkpoint are fine under plain bf16 autocast.
        # TODO(verify): adapters are bf16; at inference h() runs F.linear(x, bf16 weight) without autocast,
        # which needs x in bf16 (true if Krea2 compute dtype is bf16).
        if mp.is_dynamic():
            # TODO(verify): TrainLoraNode deep-copies into a non-dynamic patcher; training on a shared
            # dynamic (aimdo) patcher has not been checked.
            logging.warning("[LFU] model patcher is dynamic; training without force_deepcopy is untested")

        if multires:
            # TrainSampler's multires path does not call process_latent_in -> do it here
            real_dataset = [mp.model.process_latent_in(l) for l in lat_list]
            latents = lat_list
        else:
            real_dataset = None
            latents = torch.cat(lat_list, dim=0)
        # Standard mode: TrainGuider -> inner_sample applies process_latent_in to the whole dataset
        # (samplers.py:1223-1224). Loser latents never pass through there -> same transform here.
        lose_latents = {k: mp.model.process_latent_in(l) for k, l in lose_raw.items()}

        # ---- optimizer (persistent) ----
        # same rule as the training loop below (alpha is a frozen 0-dim scalar) - not p.requires_grad, which
        # generation-time moves / revives can leave False on the LoRA weights
        frozen = {f"{k}.{n}" for k in getattr(session, "frozen_adapters", ())
                  for n, _ in session.adapters[k].named_parameters()}
        trainable = [p for n, p in session.params.items() if p.ndim > 0 and n not in frozen]
        if session.optimizer is None:
            session.optimizer = _create_optimizer("AdamW", trainable, learning_rate)
            if session.opt_state is not None:
                try:
                    # same inference-tensor issue as ensure_adapters (state.pt loaded inside inference_mode)
                    session.optimizer.load_state_dict(_materialize(session.opt_state))
                except Exception:
                    logging.exception("[LFU] could not restore optimizer state; starting fresh")
                    session.optimizer = _create_optimizer("AdamW", trainable, learning_rate)
                session.opt_state = None
        optimizer = session.optimizer
        for g in optimizer.param_groups:
            g["lr"] = learning_rate

        backup = {n: p.detach().clone() for n, p in session.params.items()}
        losses = []
        seed = (int(time.time() * 1000) + session.lora_version * 7919) % (2**31)

        sampler = LFUTrainSampler(
            session=session, mode=loss_mode, beta=beta,
            labels=labels, masks=masks, ids=ids,
            kinds=kinds, lose_latents=lose_latents,
            w_like=w_like, w_dislike=w_dislike, anchor_weight=anchor_weight, start_params=backup, exp=exp,
            must_idx=must_idx, ref_cache=session.get_ref_cache(ids, f"v{REF_CACHE_FORMAT}:{res_key}"),
            profile=PROFILE_STEP and bool(force) and int(train_steps) >= 3,
            optimizer=optimizer, loss_callback=losses.append,
            batch_size=batch_size, grad_acc=1, total_steps=int(train_steps), seed=seed,
            training_dtype=TRAIN_DTYPE, real_dataset=real_dataset, use_grad_scaler=False,
        )
        guider = TrainGuider(mp, offloading=False)
        guider.set_conds(positive)

        train_hooks = _make_hook_set(mp.model, session.adapters, 1.0)   # sets adapter.multiplier = 1.0

        # ---- state to restore ----
        prev_model_training = mp.model.training
        prev_requires_grad = [p for p in mp.model.parameters() if p.requires_grad]
        prev_in_training = comfy.model_management.in_training
        prev_fp8_bwd = comfy.model_management.training_fp8_bwd
        patched = []
        injections = []
        try:
            mp.model.requires_grad_(False).train()
            for n, p in session.params.items():
                p.requires_grad_(p.ndim > 0 and n not in frozen)   # alpha is a frozen scalar inside LoraDiff

            # gradient checkpointing per block (see CHECKPOINT_DEPTH)
            # blocks only: find_modules_at_depth also returns top-level Linear layers (first, tproj.*) - no memory
            # gain there, and those are exactly the layers other nodes' bypass LoRAs swap forward on
            patched = [m for m in find_modules_at_depth(mp.model.diffusion_model, depth=CHECKPOINT_DEPTH)
                       if not isinstance(m, _LEAF_TYPES)]
            for m in patched:
                _ckpt_patch(m)
            n_blocks = sum(1 for m in patched if type(m).__name__ == "SingleStreamBlock")
            logging.info("[LFU] gradient checkpointing: %d modules (%d SingleStreamBlock)", len(patched), n_blocks)

            # A model left loaded by a generation on the same (raw) model holds weights created in inference mode;
            # load_models_gpu would keep them and backward fails ("Inference tensors cannot be saved for backward").
            comfy.model_management.unload_all_models()
            torch.cuda.empty_cache()
            comfy.model_management.load_models_gpu([mp], memory_required=1e20, force_full_load=True)
            torch.cuda.empty_cache()

            # stack-safe: retires any still-injected inference hooks (older generation's patcher) on these
            # modules, so the LoRA is not applied twice during training
            train_hooks.activate()
            injections = [train_hooks]
            _align_optimizer_state(optimizer)   # adapters are on the GPU only from here on

            comfy.model_management.in_training = True
            comfy.model_management.training_fp8_bwd = False
            _run_training_loop(guider, sampler, latents, num_images, seed, False, multires)
        except BaseException:
            # failed mid-run: put the LoRA back to its pre-training values (in-memory state == last snapshot)
            with torch.no_grad():
                for n, p in session.params.items():
                    p.copy_(backup[n].to(p.device))
            session.optimizer = None
            session.opt_state = None
            raise
        finally:
            comfy.model_management.in_training = prev_in_training
            comfy.model_management.training_fp8_bwd = prev_fp8_bwd
            for hs in injections:
                hs.deactivate()
            for m in patched:
                _ckpt_unpatch(m)
            mp.model.train(prev_model_training)
            for p in prev_requires_grad:
                p.requires_grad_(True)
            optimizer.zero_grad(set_to_none=True)
            _set_multiplier(session, 1.0)
            torch.cuda.empty_cache()

        # ---- sanity: refuse diverged updates (design priority: safety) ----
        if not losses or not all(math.isfinite(x) for x in losses) or \
                not all(torch.isfinite(p).all().item() for p in session.params.values()):
            with torch.no_grad():
                for n, p in session.params.items():
                    p.copy_(backup[n])
            session.optimizer = None
            raise RuntimeError("[LFU] training produced non-finite values; LoRA rolled back")
        try:
            lora_stats = _lora_stats(session, backup)
        except Exception:
            logging.exception("[LFU] LoRA norm stats failed (report only)")
            lora_stats = {}
        del backup

    # ---- timing summary (per optimizer step) ----
    tm = sampler.timing
    n = max(1, len(losses))
    full = tm["step_total"] / tm["steps"] if tm["steps"] else float("nan")
    lat_shape = tuple(lat_list[0].shape)
    timing = {
        "steps": len(losses), "batch_size": batch_size, "multires": multires, "latent_shape": list(lat_shape),
        "ref_s": round(tm["ref"] / n, 3), "fwd_s": round(tm["fwd"] / n, 3), "bwd_s": round(tm["bwd"] / n, 3),
        "full_step_s_excl_first": round(full, 3),
        "dynamic_patcher": bool(mp.is_dynamic()), "train_resolution": res_key,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None,
    }
    timing_line = (f"per step: ref {timing['ref_s']}s, fwd {timing['fwd_s']}s, bwd {timing['bwd_s']}s, "
                   f"full {timing['full_step_s_excl_first']}s (excl. 1st) | batch {batch_size}, "
                   f"latent {lat_shape}, dynamic={timing['dynamic_patcher']}")

    # ---- bookkeeping ----
    if loss_mode == "kto":
        session.store_ref_cache(sampler.ref_cache, invalidate_all=sampler.ref_invalidated,
                                  res_key=f"v{REF_CACHE_FORMAT}:{res_key}")
    session.lora_version += 1
    kind_of = {sid: kinds[k] for k, sid in enumerate(ids)}
    per_sample = {
        i: {"loss_first": s[0][0], "loss_last": s[-1][0],
            "ref_first": s[0][1], "ref_last": s[-1][1],
            "kind": kind_of.get(i),
            "r_first": sampler.r_log[i][0] if i in sampler.r_log else None,
            "r_last": sampler.r_log[i][-1] if i in sampler.r_log else None,
            "anchor_last": sampler.anchor_log[i][-1] if i in sampler.anchor_log else None}
        for i, s in sampler.stats.items()
    }
    sign = {"like": 1.0, "dislike": -1.0, "pair": 1.0}
    new_margins = {}
    prev_margins = session.get_margins(sampler.r_log)
    for i, rs in sampler.r_log.items():
        tail = rs[-MARGIN_TAIL:]
        if tail:
            new_margins[i] = _smooth_margin(prev_margins.get(i),
                                            sign.get(kind_of.get(i), 1.0) * sum(tail) / len(tail))
    if new_margins:
        session.store_margins(new_margins)
    # samples picked but never reached by a step stay uncounted (a new one gets 0 = full replay boost)
    session.add_train_counts(train_new, sampler.stats)
    session.add_draws({i: len(s) for i, s in sampler.stats.items()})
    # solved share of ALL trained samples of the session (a run's own samples would under-report it: replay
    # avoids solved ones); samples without a margin yet count as not solved
    pool = list(dict.fromkeys(old + train_new))
    n_solved = sum(1 for m in session.get_margins(pool).values() if _is_solved(m))
    session.mark_trained(
        new_ids,
        {"steps": int(train_steps), "mode": loss_mode, "beta": beta, "lr": learning_rate,
         "loss_mean": sum(losses) / len(losses), "kto_z": sampler.z_log[-1] if sampler.z_log else None,
         "replayed": replay_ids, "replay_solved": n_replay_solved, "replay_recent": n_replay_recent,
         "solved_frac": n_solved / len(pool) if new_margins and pool else None,
         "solved_n": n_solved, "solved_pool": len(pool), "solved_margin": REPLAY_SOLVED_MARGIN,
         "per_sample": per_sample, "seconds": round(time.time() - t0, 2),
         "ref_live": sampler.ref_live, "ref_cached": sampler.ref_cached,
         "ref_invalidated": sampler.ref_invalidated, "forced": bool(force and not train_new),
         "timing": timing, "reward": "log_ratio",
         "saturated_frac": sampler.sat_n / sampler.sat_total if sampler.sat_total else None,
         "w_like": w_like, "w_dislike": w_dislike, "n_like": n_like, "n_dislike": n_dislike,
         "anchor_weight": anchor_weight, "rank": int(rank), "train_resolution": res_key,
         "loss_first": losses[0], "loss_last": losses[-1], **lora_stats,
         "experiment": exp,
         "model_sigmas": _model_sigmas(mp),
         "draws": [[i, round(sg, 4)] for i, sg in sampler.draw_log] if exp != EXPERIMENT_DEFAULTS else None,
         "adapters": sorted({re.sub(r"\.\d+\.", ".N.", k) for k in session.adapters
                              if k not in getattr(session, "frozen_adapters", ())}) if exp != EXPERIMENT_DEFAULTS
         else None,
         "n_adapters": len(session.adapters) - len(getattr(session, "frozen_adapters", ())),
         "losses": [round(x, 6) for x in losses] if exp != EXPERIMENT_DEFAULTS else None,
         "anchor_mean": sum(sampler.anchor_vals) / len(sampler.anchor_vals) if sampler.anchor_vals else None},
    )
    session.save_snapshot(optimizer)
    logging.info("[LFU] session %s trained -> v%d (%d steps, %.1fs, loss %.4f, ref forward %d live / %d cached)",
                 session.name, session.lora_version, len(losses), time.time() - t0, losses[-1],
                 sampler.ref_live, sampler.ref_cached)
    logging.info("[LFU] timing %s", timing_line)
    if new_margins:
        logging.info("[LFU] solved %d of %d samples (margin > %.1f) | replay %d, of which solved %d, recent %d",
                     n_solved, len(pool), REPLAY_SOLVED_MARGIN, len(replay_ids), n_replay_solved, n_replay_recent)
    return {"steps": len(losses), "losses": losses, "lora_version": session.lora_version}
