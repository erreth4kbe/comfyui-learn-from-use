"""ComfyUI nodes (classic API): LearnFromUse and LearnFromUseFeedback (DESIGN section 4)."""

import logging
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import folder_paths

from . import session as S
from . import trainer

# refine_settings combo values. Saved workflows from earlier versions hold the Korean legacy values;
# the frontend rewrites them on load, and these aliases keep any stragglers working on the server side.
REFINE_FOLLOW = "follow sampler"
REFINE_MANUAL = "manual"
_LEGACY_REFINE_MANUAL = "직접 지정"   # legacy Korean value of REFINE_MANUAL (anything else = follow sampler)

# UI messages sent to the frontend. English text is sent under the original keys; the same message is sent as
# {"key", "params"} under "<name>_i18n" so the frontend can show a localised version (keys mirror js I18N).
MESSAGES = {
    "missing_inputs": "Inputs not connected: {inputs} - this run does not register a sample.",
    "refine_need_model_vae": "Inpaint correction needs the model and vae inputs of this node connected "
                             "(model = Learn From Use output).",
    "refine_need_clip": "No CLIP for the correction prompt - connect a CLIP to this node's clip input "
                        "(leave the prompt empty to use the original prompt).",
    "refine_sample_missing": "Original sample not found (expired or already deleted).",
    "refine_mask_empty": "The mask is empty.",
    "origin_manual": "manual",
    "origin_no_workflow": "manual (no workflow info)",
    "origin_no_latent": "manual (no latent input)",
    "origin_no_sampler": "manual (sampler not found)",
    "origin_traced": "taken from {ct} #{nid}",
    "origin_traced_partial": "taken from {ct} #{nid}, {missing} use manual values",
}


def _msg(key, **params):
    """-> (english text, {"key", "params"})"""
    return MESSAGES[key].format(**params), {"key": key, "params": params}


def _ui_message(ui_key, key, **params):
    text, i18n = _msg(key, **params)
    return {"ui": {ui_key: [text], ui_key + "_i18n": [i18n]}}


class LearnFromUse:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Training base model: the original Krea2 (int8 recommended), before any "
                                               "acceleration LoRA such as Turbo is attached. Training and "
                                               "reference predictions always use this model."}),
                "session": ("STRING", {"default": "default", "tooltip": "Session name; LoRA/feedback are stored under this name."}),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off: model passes through, no LoRA, no training."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05,
                                       "tooltip": "LoRA strength at generation time (0 = off)."}),
                "train_steps": ("INT", {"default": 10, "min": 1, "max": 500,
                                        "tooltip": "Optimizer steps run before generation when new feedback exists. "
                                                   "Each sample is trained only up to a fixed amount in total (a "
                                                   "correction pair about 10 steps, a like about 25), after that it "
                                                   "is kept on record only - the LoRA stops changing by itself."}),
                "learning_rate": ("FLOAT", {"default": 3e-4, "min": 1e-7, "max": 1e-2, "step": 1e-6}),
                "rank": ("INT", {"default": 16, "min": 1, "max": 128, "tooltip": "Only used when the session is first created."}),
                "loss_mode": (["sft", "kto"], {"default": "sft",
                                               "tooltip": "sft (recommended): learns from correction pairs (the "
                                                          "corrected image only) and likes. Paint a mask over the "
                                                          "part you liked - a like without a mask also copies "
                                                          "unrelated details. There is no Dislike button: in tests a "
                                                          "dislike alone barely changed anything, because it does not "
                                                          "say what to draw instead - make a correction pair instead. "
                                                          "kto (experimental): trains pairs as Diffusion-DPO (winner "
                                                          "vs. loser) and dislikes from older sessions."}),
                "beta": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 500.0, "step": 0.1,
                                   "tooltip": "KTO/DPO beta. r = beta * log(e_ref / e_lora), where e is the relative error "
                                              "(scale-independent). Units differ from the definition before "
                                              "2026-12-10 (absolute error difference, 1000). The measured log ratio "
                                              "is about 0.005, so 5 is a weak signal - tune 50-100 while watching "
                                              "the report's saturated ratio (keep it below 30%)."}),
                "replay": ("INT", {"default": 4, "min": 0, "max": 64,
                                   "tooltip": "Older feedback items mixed into each training run."}),
            },
            "optional": {
                "sampling_model": ("MODEL", {"tooltip": "Optional generation model, e.g. original -> Turbo LoRA output. When "
                                                        "connected, the output model = this model + the trained "
                                                        "LoRA. When empty, the LoRA is attached to the model above. "
                                                        "Must branch off the same original model."}),
                "force_train": ("BOOLEAN", {"default": False,
                                            "tooltip": "When on, trains on the existing feedback on every run even "
                                                       "without new feedback (for speed measurement or extra "
                                                       "training). Leave it off normally."}),
                "train_resolution": ("INT", {"default": 512, "min": 0, "max": 2048, "step": 64,
                                             "tooltip": "Training resolution by area (e.g. 512 = about 512x512 pixels "
                                                        "of area). The whole latent is downscaled keeping its aspect "
                                                        "ratio - faster, but fine detail is learned less well. "
                                                        "0 = original resolution. Never scaled up beyond the original."}),
                "lora_name": ("STRING", {"default": S.DEFAULT_LORA_PREFIX,
                                         "tooltip": "LoRA file name prefix. Saved as "
                                                    "<storage_dir>/<session>/lora/<name>_0001.safetensors "
                                                    "(the number is the LoRA version). Characters other than "
                                                    "letters, digits and _-. are replaced with _."}),
                "keep_snapshots": ("INT", {"default": S.KEEP_SNAPSHOTS, "min": 0, "max": 1000,
                                           "tooltip": "Number of LoRA files to keep (rolling). The oldest are deleted "
                                                      "when a new one is saved. Files of the same session are counted "
                                                      "together even if you change the name prefix. 0 = keep all."}),
                # empty default: an absolute default would be saved into (and shared with) every workflow
                "storage_dir": ("STRING", {"default": "",
                                           "tooltip": "Folder for LoRA and feedback data (absolute path). The actual "
                                                      "location is <storage_dir>/<session>/. When empty, the default "
                                                      "path (<ComfyUI user>/learn_from_use) is used."}),
                "anchor_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05,
                                            "tooltip": "For samples with a mask (kto): loss weight that keeps the area "
                                                       "outside the mask from drifting away from the prediction of "
                                                       "the LoRA as it was at the start of this training run (relative "
                                                       "to the previous LoRA, not the original model - what was "
                                                       "already learned is not undone). Stops a local correction "
                                                       "from degrading the whole image. 0 = off."}),
            },
        }

    RETURN_TYPES = ("MODEL", "LFU_SESSION", "MODEL")
    RETURN_NAMES = ("model", "session", "model_without_lora")   # 3rd appended: saved links keep their slots
    OUTPUT_TOOLTIPS = ("Generation model = (sampling_model if connected, else model) + the trained LoRA. "
                       "Connect it to the KSampler and to the feedback node's model. The raw training base is not "
                       "output.",
                       "Session info (connect to the feedback node's session).",
                       "For comparison: the same generation model with only the trained LoRA turned off. Connect it "
                       "to a second KSampler (same seed and prompt) and compare before/after with an Image "
                       "Comparer or similar. Do not connect it to the feedback node.")
    FUNCTION = "run"
    CATEGORY = "learn_from_use"

    @classmethod
    def IS_CHANGED(cls, model=None, session="default", enabled=True, strength=1.0, train_steps=10,
                   learning_rate=3e-4, rank=16, loss_mode="sft", beta=5.0, replay=4, storage_dir="",
                   force_train=False, anchor_weight=1.0, **kwargs):
        if force_train and enabled:
            return float("nan")   # NaN != NaN -> re-executes on every queue
        s = S.get_session(session, storage_dir or "")
        return f"{s.feedback_version}|{S.sanitize_name(session)}|{s.dir}|{enabled}|{strength}|{train_steps}|" \
               f"{learning_rate}|{rank}|{loss_mode}|{beta}|{replay}|{anchor_weight}"

    def run(self, model, session, enabled, strength, train_steps, learning_rate, rank, loss_mode, beta, replay,
            storage_dir="", force_train=False, train_resolution=512, lora_name=S.DEFAULT_LORA_PREFIX,
            keep_snapshots=S.KEEP_SNAPSHOTS, sampling_model=None, anchor_weight=1.0):
        # model = training base (raw); sampling_model = what generation runs on (e.g. + turbo LoRA)
        gen = sampling_model if sampling_model is not None else model
        if sampling_model is not None and getattr(sampling_model, "model", None) is not getattr(model, "model", None):
            logging.warning("[LFU] sampling_model is not derived from the same loaded model as model "
                            "(two copies in memory?) - the LoRA is still applied to its matching layers")
        sess = S.get_session(session, storage_dir or "")
        sess.lora_prefix = S.sanitize_name(lora_name or S.DEFAULT_LORA_PREFIX)
        sess.keep_snapshots = max(0, int(keep_snapshots))
        sess.train_resolution = int(train_resolution or 0)
        if not enabled:
            return (gen, {"session": sess.name, "lora_version": sess.lora_version}, trainer.build_base_model(gen))

        if sess.untrained_ids() or force_train:
            trainer.train(model, sess, train_steps=train_steps, learning_rate=learning_rate, rank=rank,
                          loss_mode=loss_mode, beta=beta, replay=replay, force=bool(force_train),
                          train_resolution=int(train_resolution or 0), anchor_weight=float(anchor_weight))

        out = trainer.build_inference_model(gen, sess, strength)
        return (out, {"session": sess.name, "lora_version": sess.lora_version}, trainer.build_base_model(gen))


class LearnFromUseFeedback:
    def __init__(self):
        self.output_dir = folder_paths.get_temp_directory()
        self.prefix = "lfu_temp_" + "".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(5))

    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers
        # All optional: an unconnected feedback node must not fail validation of the whole workflow.
        return {
            "required": {},
            "optional": {
                "session": ("LFU_SESSION",),
                "images": ("IMAGE",),
                "latent": ("LATENT", {"tooltip": "KSampler output latent of the same batch."}),
                "positive": ("CONDITIONING",),
                # D4 inpaint correction: used when the panel's "Inpaint correction" button runs only this node
                "model": ("MODEL", {"tooltip": "For inpaint correction: the model output of the Learn From Use node (the same model that feeds the KSampler)."}),
                "vae": ("VAE", {"tooltip": "The VAE used for decoding. Needed for inpaint correction, and recommended "
                                           "always: each image is then shrunk to the training resolution and "
                                           "encoded again, which keeps the training target sharp (without it the "
                                           "latent is averaged down, which blurs it)."}),
                "clip": ("CLIP", {"tooltip": "For the correction prompt: needed when you type a correction prompt "
                                             "in the panel (connect the CLIP loader used for your prompts). Not "
                                             "needed if you leave the prompt empty, since the original prompt is "
                                             "then used for inpainting."}),
                "refine_settings": ([REFINE_FOLLOW, REFINE_MANUAL], {
                    "default": REFINE_FOLLOW,
                    "tooltip": "follow sampler: uses the steps, sampler and scheduler of the sampler that produced "
                               "the latent input (only values it cannot find fall back to the refine_* values "
                               "below). manual: uses only the values below."}),
                "refine_steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "refine_sampler": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "refine_scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "refine_denoise": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01,
                                             "tooltip": "Denoise for inpaint corrections (used in both modes). About 0.6-0.8 keeps the original layout while still letting structure (e.g. fingers) be redrawn; 1.0 repaints the region from scratch."}),
                "grow_mask": ("INT", {"default": 16, "min": 0, "max": 256,
                                      "tooltip": "Pixels to expand the mask by before inpainting a correction."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ()
    FUNCTION = "register"
    OUTPUT_NODE = True
    CATEGORY = "learn_from_use"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # inputs unchanged -> cached as before; a new refine request forces a re-run (refine branch)
        return S.global_refine_version()

    def register(self, session=None, images=None, latent=None, positive=None, model=None, vae=None, clip=None,
                 refine_settings=REFINE_FOLLOW, refine_steps=8, refine_sampler="euler",
                 refine_scheduler="simple", refine_denoise=0.75, grow_mask=16, prompt=None, unique_id=None):
        # --- refine branch (D4): a pending request means this run was queued by the panel's inpaint correction button ---
        if session is not None:
            req = S.get_session(session["session"]).take_refine_request()
            if req is not None:
                if model is None or vae is None:
                    return _ui_message("lfu_refine_message", "refine_need_model_vae")
                if req.get("prompt") and clip is None:
                    return _ui_message("lfu_refine_message", "refine_need_clip")
                cfg = {"steps": int(refine_steps), "sampler_name": refine_sampler, "scheduler": refine_scheduler}
                origin = _msg("origin_manual")[1]
                if refine_settings not in (REFINE_MANUAL, _LEGACY_REFINE_MANUAL):
                    found, origin = _trace_sampler_settings(prompt, unique_id, start=req.get("trace_from"))
                    cfg.update(found)
                return self._refine(S.get_session(session["session"]), req, model, vae, cfg["steps"],
                                    cfg["sampler_name"], cfg["scheduler"], refine_denoise, grow_mask, origin,
                                    clip=clip)

        missing = [n for n, v in (("session", session), ("images", images), ("latent", latent),
                                  ("positive", positive)) if v is None]
        if missing:
            logging.info("[LFU] feedback node skipped (%s)", ", ".join(missing))
            return _ui_message("lfu_message", "missing_inputs", inputs=", ".join(missing))
        sess = S.get_session(session["session"])
        gen_version = int(session.get("lora_version", 0))
        samples_t = latent["samples"]
        n = min(images.shape[0], samples_t.shape[0])
        if images.shape[0] != samples_t.shape[0]:
            logging.warning("[LFU] image batch (%d) != latent batch (%d); using %d",
                            images.shape[0], samples_t.shape[0], n)

        cond_cpu = S.to_cpu_tree(positive)

        full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            self.prefix, self.output_dir, images[0].shape[1], images[0].shape[0])

        ui_images, ui_samples, pending = [], [], []
        for i in range(n):
            arr = np.clip(255.0 * images[i].cpu().numpy(), 0, 255).astype(np.uint8)
            fname = f"{filename}_{counter:05}_.png"
            Image.fromarray(arr).save(os.path.join(full_folder, fname), compress_level=1)
            counter += 1
            ui_images.append({"filename": fname, "subfolder": subfolder, "type": "temp"})

            sid = S.Session.new_sample_id()
            small, small_res = _small_latent(vae, images[i:i + 1], samples_t[i:i + 1], sess.train_resolution)
            pending.append(S.PendingSample(
                sample_id=sid,
                latent=samples_t[i:i + 1].detach().to("cpu").clone(),
                cond=cond_cpu,   # shared (read-only) between the batch items
                lora_version=gen_version,
                index=i,
                image_hw=(int(arr.shape[0]), int(arr.shape[1])),
                created=time.time(),
                image_path=os.path.join(full_folder, fname),
                latent_small=small,
                small_res=small_res,
            ))
            ui_samples.append({"sample_id": sid, "session": sess.name})

        sess.register_pending(pending)
        # "lfu_images" instead of "images": ComfyUI would otherwise draw its own preview under the panel too.
        return {"ui": {"lfu_images": ui_images, "lfu_samples": ui_samples}}

    def _refine(self, sess, req, model, vae, steps, sampler_name, scheduler, denoise, grow_mask, origin=None,
                clip=None):
        """D4: inpaint the masked region of a stored sample with the current model (candidate for a training
        pair). Does not touch the panel's samples (returns only lfu_refine / lfu_refine_message)."""
        import nodes as comfy_nodes   # ComfyUI's nodes.py (this module is lfu.nodes)

        sample_id, seed = req["sample_id"], int(req["seed"])
        try:
            src = sess.get_sample_source(sample_id)
        except KeyError:
            return _ui_message("lfu_refine_message", "refine_sample_missing")

        mask = _grow_mask(req["mask"], grow_mask)
        if float(mask.max()) <= 0.0:
            return _ui_message("lfu_refine_message", "refine_mask_empty")

        latent = src["latent"]
        cond = src["cond"]   # the pair always trains on the ORIGINAL prompt's cond
        text = (req.get("prompt") or "").strip()
        sample_cond = cond
        if text and clip is not None:
            # inpaint-only prompt: steers what gets drawn in the mask, not what the pair is learned under
            sample_cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
        # noise_mask [1,H,W] pixel resolution: comfy.utils.reshape_mask resizes it to the latent (also 5D Wan latents)
        # and the sampler keeps the original latent outside the mask (samplers.py KSamplerX0Inpaint).
        lat_in = {"samples": latent, "noise_mask": mask[None]}
        out = comfy_nodes.common_ksampler(model, seed, int(steps), 1.0, sampler_name, scheduler,
                                          sample_cond, sample_cond, lat_in, denoise=float(denoise))[0]
        new_latent = out["samples"].detach().to("cpu").clone()

        images = vae.decode(new_latent)
        if images.ndim == 5:   # [B,T,H,W,C] (video VAE) -> [B*T,H,W,C]
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            self.prefix + "_refine", self.output_dir, images[0].shape[1], images[0].shape[0])
        arr = np.clip(255.0 * images[0].cpu().numpy(), 0, 255).astype(np.uint8)
        fname = f"{filename}_{counter:05}_.png"
        image_path = os.path.join(full_folder, fname)
        Image.fromarray(arr).save(image_path, compress_level=1)

        small, small_res = _small_latent(vae, images[:1], new_latent, sess.train_resolution)
        cid = sess.add_refine_candidate(sample_id, new_latent, mask.to("cpu"), cond, seed, image_path,
                                        src["lora_version"], latent_lose=latent.detach().to("cpu").clone(),
                                        latent_small=small, small_res=small_res)
        origin = origin or _msg("origin_manual")[1]
        with_prompt = bool(text and clip is not None)
        settings = (f"{sampler_name} / {scheduler} / {int(steps)} steps / denoise {float(denoise):g} "
                    f"({MESSAGES[origin['key']].format(**origin['params'])})")
        if with_prompt:
            settings += " · correction prompt"
        logging.info("[LFU] refine candidate %s for sample %s (seed %d, grow %d, %s)",
                     cid, sample_id, seed, grow_mask, settings)
        return {"ui": {"lfu_refine": [{"sample_id": sample_id, "candidate_id": cid, "session": sess.name,
                                       "filename": fname, "subfolder": subfolder, "type": "temp",
                                       "settings": settings,
                                       "settings_i18n": {"sampler": sampler_name, "scheduler": scheduler,
                                                         "steps": int(steps), "denoise": float(denoise),
                                                         "origin": origin, "with_prompt": with_prompt}}]}}


class LearnFromUseUpgradeSamples:
    """One-off maintenance: give samples stored by older versions (or without a VAE) a sharp shrunk latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "session": ("STRING", {"default": "default", "tooltip": "Session whose samples are converted."}),
                "vae": ("VAE", {"tooltip": "The VAE the samples were generated with."}),
                "train_resolution": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64,
                                             "tooltip": "Same value as train_resolution of the Learn From Use node."}),
            },
            "optional": {
                "storage_dir": ("STRING", {"default": "", "tooltip": "Same as on the Learn From Use node (empty = "
                                                                       "default folder)."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "upgrade"
    OUTPUT_NODE = True
    CATEGORY = "learn_from_use"
    DESCRIPTION = ("Run once on a session made before samples were shrunk with the VAE: every stored sample (and both "
                   "halves of each correction pair) is decoded, shrunk to train_resolution as an image and encoded "
                   "again. Without this, such samples are shrunk as latents, which blurs the training target. "
                   "Samples that already have it are skipped. Do not train in the same queue.")

    def upgrade(self, session, vae, train_resolution, storage_dir=""):
        sess = S.get_session(session, storage_dir or "")
        res = int(train_resolution)
        done = skipped = failed = 0
        folder = sess.samples_dir
        names = sorted(f for f in os.listdir(folder) if f.endswith(".pt")) if os.path.isdir(folder) else []
        for fn in names:
            path = os.path.join(folder, fn)
            with sess.lock:
                it = torch.load(path, map_location="cpu", weights_only=False)
                if it.get("latent_small") is not None and int(it.get("small_res", 0)) == res:
                    skipped += 1
                    continue
                new = {}
                for key, small_key in (("latent", "latent_small"), ("latent_lose", "latent_lose_small")):
                    lat = it.get(key)
                    if lat is None:
                        continue
                    img = vae.decode(lat.to(torch.float32))
                    if img.ndim == 5:   # [B,T,H,W,C] (video VAE) -> [B*T,H,W,C]
                        img = img.reshape(-1, *img.shape[-3:])
                    new[small_key], _ = _small_latent(vae, img[:1], lat, res)
                    if new[small_key] is None:
                        new = None
                        break
                if not new:
                    failed += 1
                    continue
                it.update(new)
                it["small_res"] = res
                tmp = path + ".tmp"
                torch.save(it, tmp)
                os.replace(tmp, path)
                done += 1
        text = f"{sess.name}: {done} samples converted, {skipped} already done, {failed} not converted"
        if failed:
            text += " (already at or below train_resolution, or see the log)"
        logging.info("[LFU] upgrade samples - %s", text)
        return {"ui": {"text": [text]}}


def _is_link(v):
    return isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], str)


def _scalar(inputs, key):
    v = inputs.get(key)
    return None if v is None or _is_link(v) else v


def _trace_sampler_settings(prompt, node_id, max_nodes=40, start=None):
    """Walk the API prompt upstream from this node's `latent` input to the sampler that produced it.
    Returns ({steps?, sampler_name?, scheduler?} found as plain widget values, origin = {"key", "params"}).
    Handles KSampler-style nodes (sampler_name+scheduler+steps on one node) and SamplerCustom(Advanced)
    (sampler -> e.g. KSamplerSelect.sampler_name, sigmas -> e.g. BasicScheduler.scheduler/steps).
    Values converted to links (driven by other nodes) are skipped -> caller keeps its fallback."""
    if not isinstance(prompt, dict) or node_id is None:
        return {}, _msg("origin_no_workflow")[1]
    # `start` = upstream node id given by the panel (it removes the latent link from refine runs so the
    # generating sampler is not re-executed); otherwise follow this node's own latent link.
    if start is None:
        link = prompt.get(str(node_id), {}).get("inputs", {}).get("latent")
        if not _is_link(link):
            return {}, _msg("origin_no_latent")[1]
        start = link[0]
    queue, seen = [str(start)], set()
    while queue and len(seen) < max_nodes:
        nid = queue.pop(0)
        if nid in seen or nid not in prompt:
            continue
        seen.add(nid)
        node = prompt[nid]
        ins = node.get("inputs", {})
        ct = node.get("class_type", "?")
        found = {}
        if "sampler_name" in ins and "scheduler" in ins and "steps" in ins:          # KSampler family
            for k in ("steps", "sampler_name", "scheduler"):
                if _scalar(ins, k) is not None:
                    found[k] = _scalar(ins, k)
        elif "sampler" in ins and "sigmas" in ins:                                    # SamplerCustom(Advanced)
            s = ins.get("sampler")
            if _is_link(s) and s[0] in prompt:
                v = _scalar(prompt[s[0]].get("inputs", {}), "sampler_name")
                if v is not None:
                    found["sampler_name"] = v
            g = ins.get("sigmas")
            if _is_link(g) and g[0] in prompt:
                gi = prompt[g[0]].get("inputs", {})
                for k in ("steps", "scheduler"):
                    if _scalar(gi, k) is not None:
                        found[k] = _scalar(gi, k)
        else:
            queue.extend(v[0] for v in ins.values() if _is_link(v))
            continue
        if "steps" in found:
            found["steps"] = int(found["steps"])
        import comfy.samplers
        if found.get("sampler_name") not in comfy.samplers.KSampler.SAMPLERS:
            found.pop("sampler_name", None)
        if found.get("scheduler") not in comfy.samplers.KSampler.SCHEDULERS:
            found.pop("scheduler", None)
        missing = [k for k in ("steps", "sampler_name", "scheduler") if k not in found]
        if missing:
            return found, _msg("origin_traced_partial", ct=ct, nid=nid, missing="/".join(missing))[1]
        return found, _msg("origin_traced", ct=ct, nid=nid)[1]
    return {}, _msg("origin_no_sampler")[1]


def _small_latent(vae, image, latent, train_resolution):
    """Training target at train_resolution: the decoded IMAGE [1,H,W,C] shrunk and VAE-encoded again (averaging the
    latent instead blurs it). -> (latent [1, ...] CPU, train_resolution), or (None, 0) when not needed/possible."""
    if vae is None or not train_resolution:
        return None, 0
    import comfy.utils
    try:
        h, w = latent.shape[-2:]
        ratio = image.shape[1] / h
        hw = trainer.small_latent_hw(h, w, int(train_resolution), ratio)
        if hw is None:
            return None, 0
        px = image[..., :3].movedim(-1, 1)
        px = comfy.utils.common_upscale(px, int(round(hw[1] * ratio)), int(round(hw[0] * ratio)), "area",
                                        "disabled").movedim(1, -1)
        out = vae.encode(px).detach().to("cpu")
        if out.ndim == latent.ndim - 1:      # video-style latent [B,C,T,H,W] stored, image VAE gave [B,C,H,W]
            out = out.unsqueeze(2)
        elif out.ndim == latent.ndim + 1 and out.shape[2] == 1:
            out = out.squeeze(2)
        if tuple(out.shape[:-2]) != tuple(latent.shape[:-2]) or tuple(out.shape[-2:]) != tuple(hw):
            logging.warning("[LFU] shrunk latent has shape %s (expected %s + %s) - using the averaged fallback",
                            tuple(out.shape), tuple(latent.shape[:-2]), hw)
            return None, 0
        return out.to(latent.dtype), int(train_resolution)
    except Exception:
        logging.exception("[LFU] could not shrink the sample with the VAE - using the averaged fallback")
        return None, 0


def _grow_mask(mask, grow):
    """float [H,W] (or [1,H,W]) pixel mask -> binarized (>0.5) and dilated by `grow` pixels, float [H,W]."""
    m = (mask.float() > 0.5).float()
    if m.ndim == 3:
        m = m[0]
    if grow > 0:
        m = F.max_pool2d(m[None, None], kernel_size=2 * int(grow) + 1, stride=1, padding=int(grow))[0, 0]
    return m


NODE_CLASS_MAPPINGS = {
    "LearnFromUse": LearnFromUse,
    "LearnFromUseFeedback": LearnFromUseFeedback,
    "LearnFromUseUpgradeSamples": LearnFromUseUpgradeSamples,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LearnFromUse": "Learn From Use",
    "LearnFromUseFeedback": "Learn From Use (Feedback)",
    "LearnFromUseUpgradeSamples": "Learn From Use (Upgrade Samples)",
}
