# Design

Developer-facing design notes for ComfyUI Learn From Use. For usage, see the README.

## 1. Goals and principles

The question behind the project: can using ComfyUI be training? It is not a training tool. A short feedback step and a short training step are inserted into the normal generation loop, so a LoRA drifts toward the user's taste as they work.

Priorities, in order (the higher wins on conflict):

1. **Convenience.** Two nodes added to a normal workflow; defaults work without tuning.
2. **Safety.** The effect can always be switched off (`enabled`, `strength` 0) and rolled back with snapshots. A diverged update (non-finite loss or weights) is rolled back and raises an error.
3. **Training efficiency.** Each feedback triggers only a short training run. Progress accumulates.

Scope: one model family (Krea2), by default the int8 checkpoint. No automatic evaluation; effect is judged through the report page and the A/B output.

## 2. Architecture

| Part | File | Role |
|---|---|---|
| Nodes | `lfu/nodes.py` | `LearnFromUse` (train + attach LoRA), `LearnFromUseFeedback` (register samples, serve the panel, run inpaint corrections). |
| Session | `lfu/session.py` | Registry of sessions, on-disk storage, pending/rated samples, snapshots, reference cache, event log. |
| Trainer | `lfu/trainer.py` | Adapter creation, hook injection, loss, training loop, bookkeeping. |
| Routes | `lfu/routes.py` | HTTP API for the panel and the report page. |
| Frontend | `js/learn_from_use.js` | Feedback panel, mask painting, report links. |
| Report | `lfu/report.html` | Single-file page, no external libraries. |

### Nodes

`LearnFromUse.IS_CHANGED` returns a string that includes the session's feedback version, so a new submission makes the node (and everything downstream) re-run on the next queue. On execution, if there are untrained samples (or `force_train`), it calls `trainer.train`, then builds the generation model with `build_inference_model`. Outputs are the generation model, a small session handle (`{session, lora_version}`), and `model_without_lora`.

`LearnFromUseFeedback` is an output node. In a normal run it saves each image to the temp directory for display and registers a pending sample (latent, conditioning, image path, LoRA version at generation). Its `IS_CHANGED` returns a global refine counter, so inputs unchanged means cached, and a new refine request forces one run.

The same node also handles inpaint correction. The panel sets a pending refine request and queues the prompt with `partial_execution_targets` set to the feedback node, and without the links to `images`, `latent` and `positive`, so the sampler is not re-run. The run carries the request version in `extra_pnginfo`, and only that run takes the request, so an ordinary generation queued in between still registers its images (requests sent without `tagged` are taken by the next run, for scripts). When the node finds its request it skips registration, inpaints the masked region of the stored latent with the generation model with the learned LoRA switched off by `trainer.strip_lfu_lora` (unless `correct_with_lora`; closed-loop tests 2026-12-18 showed LoRA-drawn corrections feeding the LoRA's texture back in) (`noise_mask` on the latent, so the outside is kept), decodes the candidate, and stores it as a candidate in memory (FIFO, max 8). Sampler settings can follow the generating sampler: the node walks the API prompt upstream from the latent to find steps, sampler and scheduler, handling KSampler-style nodes and SamplerCustom(Advanced).

### Session and storage

A session is a folder under the storage root. Per-session state in memory (adapters, optimizer, counters) is held in a module-level registry and restored from the newest readable snapshot on first use.

Threading: HTTP routes run on the aiohttp thread and only change bookkeeping (`rate`, `unrate`, `set_mask`, status). The prompt worker thread does all trainable-state work. Shared bookkeeping takes the session lock.

Files: see the README storage section. `index.json` exists so counts and flags do not require loading large `.pt` files. `state.pt` is written atomically (temp file + replace). `feedback.jsonl` rotates to `feedback.1.jsonl` beyond 5 MB (one previous file kept). At most 500 samples are kept.

LoRA snapshots are saved with standard ComfyUI LoRA keys (`diffusion_model.<module>.lora_up.weight`, `lora_down.weight`, `alpha`), so they load in a normal LoRA loader. An earlier internal key format was loader-incompatible and also failed to restore after restart; restore converts the old keys.

### Routes

| Route | Purpose |
|---|---|
| `POST /learn_from_use/feedback` | Submit a Like/Dislike with optional mask. |
| `POST /learn_from_use/feedback_cancel` | Withdraw a submission (before training, current-card samples only). |
| `POST /learn_from_use/feedback_mask` | Replace the mask of a submitted, untrained sample. |
| `POST /learn_from_use/refine_request` | Queue an inpaint correction request. |
| `POST /learn_from_use/refine_confirm` | Turn a candidate into a stored pair. |
| `GET /learn_from_use/status` | Counts and versions for the panel status line. |
| `GET /learn_from_use/report` | Report page (`?session=`, `?lang=ko\|en`). |
| `GET /learn_from_use/sessions` | Session folders for the report's selector. |
| `GET /learn_from_use/report_data` | Flattened per-run data from the event log. |

### Frontend

A custom widget per feedback node draws a card grid. Each card has a mask canvas with a brush (size persisted in `localStorage`), Like/Dislike buttons, and refine controls. Like/Dislike submit immediately. A selected button clicked again cancels. Pair cards lock after confirmation, and the original is shown as Dislike so the same flaw is not taught twice. The report link is built with `api.apiURL` so it works with any host and port.

## 3. Training loop per queue run

1. `IS_CHANGED` detects a new feedback version and the node executes.
2. `train()` selects the batch: all new (untrained) samples first, then `replay` older samples chosen by priority (section 8).
3. Per-class weights are computed (section 5).
4. The training patcher is a shallow `model.clone()`. No deep copy of the model is made (section 9). LFU hooks are activated, gradient checkpointing is patched in, and `in_training` is set.
5. `train_steps` optimizer steps run (AdamW, persistent state across runs). Each step picks up to 4 samples (new ones first), draws `(sigma, noise)` per sample and computes the loss.
6. In `finally`, all global and shared-model state is restored: `in_training`, fp8 backward flag, checkpoint patches, `requires_grad`, train mode, hooks.
7. Sanity check: non-finite loss or parameters roll the LoRA back to its start-of-run values.
8. Bookkeeping: samples marked trained, margins stored (section 8), reference cache stored, version incremented, one event written to the log, snapshot saved.
9. `build_inference_model` attaches the LoRA to the generation model with the requested strength.

Training is synchronous inside the queue run on the prompt worker thread. There is no background trainer, so it cannot conflict with ComfyUI model management. The user only pays for it on the generation after feedback.

Training uses `train_resolution` (default 1024) as an area cap: a latent above it is cropped (never rescaled, so the stored latent is trained on unchanged), a loser latent and the mask of a pair get the same window, and the window is chosen once per run (around the mask for masked samples, else centered with a random shift of up to 10% of each side, `CROP_JITTER`; fixed per sample id in kto because reference errors are cached). In sft every run then also drops 2 latent rows and columns at a random offset of 0 or 1 (`grid_shift`): the model's own images carry a faint texture locked to its 2x2 patch grid (16 px), and training on it always at the same phase made a like-loop grow a visible 16 px mesh. Noise levels are drawn logit-normal through the model's own shifted schedule (`logit_normal_shift`, as SD3/Flux train), so low noise is trained about as rarely as generation visits it (8 steps: only the last step is below sigma 0.31). In like-only loops on the model's own images, drawing in raw sigma (plain logit-normal, uniform) trained low noise 5-10x more often and erased texture while exaggerating contrast; the hand-made `decay` curve that replaced it avoided that but lifted the blacks into a hazy look. It stays selectable with the node input `timestep_sampling` (`shift` / `decay`; a `sigma` key in `experiment.json` still overrides it). Mixed shapes force batch size 1 (multires mode). Each sample gets its own forward pass with its own conditioning. (Passing a list of conditionings to ComfyUI's cond batching applies every entry to the whole batch and averages, which would train B x B forwards on averaged prompts.)

## 4. Loss definitions

Notation: `x0` stored latent, `c` conditioning, `sigma` drawn from the model's sampling schedule, `eps` Gaussian noise, `x_sigma = noise_scaling(sigma, eps, x0)`. The model predicts `x0_pred`. Errors live in x0-prediction space:

```
err      = (x0_pred - x0)^2
e        = spatial mean of err; with a mask M: sum(M * err) / sum(M)   (M resized to latent size, area mode)
e_lora   = e with the LoRA on (with gradient)
e_ref    = e with the LoRA off (no gradient)
```

The LoRA-on and LoRA-off passes always use the same `(sigma, eps)` for a sample. A single `sigma` estimate is noisy, and sharing it is what keeps the comparison meaningful.

### KTO (single Like / Dislike)

Reward as a log ratio against the LoRA-off model:

```
r = beta * (log e_ref - log e_lora)
```

Positive when the LoRA reconstructs this sample better than the base. The log makes it scale-free, unlike the earlier absolute-error form (section 12).

Reference point `z`: an EMA (decay 0.9) of the batch mean of `r`, clamped at 0 from below, detached, kept across runs in the session. It approximates the KL reference term of KTO, since batches are too small to use the batch mean directly.

```
like:     L = w_like    * (1 - sigmoid(r - z))
dislike:  L = w_dislike * (1 - sigmoid(z - r))
```

Gradient ascent on the error of disliked samples is deliberately not used: it diverges.

Class weights come from the whole session count (trained and untrained): the majority class is down-weighted, `w_like = clamp(n_dislike / n_like, 0.2, 1)` and symmetrically for dislike.

Saturation: a loss term counts as saturated when `|r - z| > 5`, where the sigmoid gradient is almost zero. The run log records the fraction. Both too-small beta (reward stays in the linear region, `sigmoid` about 0.5) and too-large beta (saturation) are visible in the report.

### SFT

Likes and pairs: the masked x0-MSE `e_lora` of the liked or corrected image (pairs contribute only the corrected image).

Dislikes are not trained into the main LoRA (the main session only consumes them). Instead they train a separate dislike LoRA (`DislikeLoraView`, `session.dislike`) with this same sft loss (mask when present, whole image otherwise; a correction pair contributes its original, i.e. the loser latent, with the pair's diff-weighted mask, cap `DRAW_CAP["pair"]`), always relative to the base model, and it is subtracted at generation: `out + strength * h_main(x) - dislike_strength * h_dislike(x)` in one forward hook per module (`dislike_strength`, default 1.0). It has its own snapshots (`lora_dislike/`), state (`state_dislike.pt`) and per-sample index keys (`dislike_trained`, `dislike_n_draws`, ...), so dislikes already consumed by the main LoRA are still picked up. The steps of a run are split evenly between the two LoRAs when both have new feedback. Test basis (2026-12-18, black door): the subtraction removed most black doors with clean texture and kept a like LoRA's effect; strength 2 began to change the concept; not tested with many different flaws mixed. An earlier `sft+dislike` push term (removed 2026-12-18) damaged texture and blocked corrections. The earlier tests (2026-12, door colour, 8 masked dislikes, with and without 8 likes) with the KTO undesirable term inside sft found no setting that helped: beta 5 damaged the texture of the disliked region before changing what was drawn; beta 50 stayed clean but, mixed with likes, largely erased what the likes taught (also at 0.1 weight, which brought the damage back); training dislikes only at high noise damaged more. Presumably a target-less push both finds noise as the easiest way up and, sharing the optimizer with the likes, takes over AdamW's step normalisation.

### Region DPO for correction pairs

A pair has a winner latent (corrected), a loser latent (original) and a mask. Both noisy inputs share `(sigma, eps)`. With `ew`, `el` the masked errors of the winner and loser, and `_ref` the LoRA-off versions:

```
r_pair = beta * [(log ew_ref - log ew) - (log el_ref - log el)]
L      = -log sigmoid(r_pair)
```

This is Diffusion-DPO restricted to the masked region and in log-ratio form. It takes four forwards per step (two ON, two OFF), plus one for the outside-mask anchor. Pairs do not use the reference cache yet. The same `beta` is shared with KTO.

### Outside-mask anchor

For samples that have a mask, including correction pairs (KTO mode), the outside of the mask must not drift. The anchor is added to the loss with weight `anchor_weight`:

```
anchor = sum((1 - M) * (pred_lora - pred_start)^2) / sum((1 - M) * (pred_start - x0)^2)
```

where `pred_start` is the prediction of the LoRA as it was at the start of this training run (computed by temporarily swapping in the start weights under `no_grad` and restoring immediately). The denominator normalises by the start model's own error outside the mask, which makes the term scale-free like the reward.

The base is the LoRA at run start, not LoRA-off. With LoRA-off as base, the anchor keeps pulling already-learned improvements outside the mask back toward the original model. The cost is that small allowed drifts can accumulate across runs, whereas a LoRA-off base would bound the total drift. On the first step of a run the LoRA equals its start, so the anchor and its gradient are zero and the forward is skipped. Because weights are swapped in place, the multires path must stay at batch size 1.

Note that the KTO reward still uses LoRA-off as its reference. Only the anchor uses the run-start LoRA.

For a pair, the anchor uses the winner's noisy input only, because the winner and the loser are the same image outside the mask. Logs from before pairs were anchored count only single samples in `anchor_mean`.

## 5. Reference error cache

`e_ref` depends only on the frozen base model, the sample, `sigma`, `eps` and the training resolution. So for each sample the session stores up to 8 entries `[sigma, noise_seed, e_ref]` (noise is regenerated from the seed). When a sample is drawn, with probability `min(len(entries) / 8, 0.5)` a cached entry is reused, which saves the LoRA-off forward; otherwise a fresh `(sigma, seed)` is drawn and its `e_ref` is cached, replacing the oldest entry when full.

The reuse probability is capped at 0.5. Without the cap, a full cache reused with probability 1 and training saw only 8 fixed noise pairs per sample. The cache key includes a format version and the training resolution. On the first cache hit of a run, one cached value is re-checked against a live forward; if it differs by more than 2 percent (the base model changed), the whole cache is dropped and refilled.

## 6. LoRA injection

The adapters are ComfyUI's LoRA weight adapters in bypass style: the base weights are not modified, and the adapter output is added by a forward hook. This matters because int8 weights cannot be merged with a LoRA delta cheaply, and training must differentiate through the quantized linear layers (ComfyUI's quantized linear has an autograd path).

LFU uses its own torch forward hooks (one per module) instead of ComfyUI's forward replacement. Hooks can be attached and removed in any order, are re-armed at each model call by an `APPLY_MODEL` wrapper, and a per-module flag bypasses ComfyUI's fast path. Activating a hook set retires any other LFU hooks on those modules, so the LoRA is never applied twice during training.

Switching the LoRA off for reference passes sets the adapter multiplier to 0 (the adapter's `h()` multiplies by it). It must be back to 1.0 before backward, because checkpointing recomputes the forward.

### Export

`POST /learn_from_use/export_lora` (`lfu/export.py`, `merge_loras`) merges the latest main and dislike snapshots into one standard LoRA file: for each module `up = cat([strength * s_a * up_a, -w * s_b * up_b], dim=1)`, `down = cat([down_a, down_b], dim=0)`, `alpha = rank` (`s = alpha / rank`). It is exact (rank = sum of the ranks, no SVD) and uses only on-disk snapshots. Files go to `<session>/export/`; the frontend button is added last on the main node with `serialize: false` so `widgets_values` is unchanged.

## 7. Why no deep copy

ComfyUI's `TrainLoraNode` clones the model with `force_deepcopy=True`, copying all weights. That is acceptable for one-off training but not for training on every queue. Here, training uses `model.clone()` (shallow) plus hooks. The consequence is that anything touched on the shared model must be restored in `finally`: `requires_grad`, train mode, gradient-checkpointing patches, global flags. A past crash (NoneType errors and infinite recursion) came from gradient checkpointing patching top-level Linear layers, which saved and restored other nodes' bypass hooks; checkpointing now covers only non-leaf modules (depth 2 blocks), and the patch/unpatch helpers restore only if the wrapper is still ours.

## 8. Replay selection

Each run trains the new samples plus `replay` older ones. Selection is weighted, without replacement:

- For each trained sample the run computes a signed margin: the mean of the last 3 rewards, with sign `+` for likes and pairs and `-` for dislikes (one reward comes from one random `sigma`, hence the mean). The stored value is a moving average over the sample's runs (`0.5 * previous + 0.5 * run`, starting from 0), so one lucky run does not mark it as learned.
- A sample with margin above 1 counts as solved (at `beta` 50, about a 2% error change) and gets weight 0.1. The first version used 3 and 0.3, which almost no sample reached at `beta` 50. Samples with no score (old, or SFT) get weight 1.0.

This puts replay slots on samples the LoRA still gets wrong. Samples are not evicted by this rule, and solved ones still return occasionally, which refreshes their margin and keeps some protection against forgetting. The run log records `replay_solved` and `solved_frac`, the solved share of all trained samples in the session (before 2026-12-11: of that run's samples).

Before the solved factor, the weight is `1 + 9 * 0.5^(n / 2)`, where `n` (`n_trained` in the index) is the number of runs that actually trained the sample: a replay pick that no step reached does not count. A fresh sample therefore returns often, and its boost fades as it is trained until it equals the rest of the pool. The same rule covers forced runs: without new feedback the boosts are used up and selection approaches uniform (apart from the solved factor). It needs no margin, so it also works in `sft` and at low `beta`. Samples trained before the counter existed have no `n_trained` and stay at weight 1. (An earlier rule, `1 / (1 + rank / 10)` by rating order, only shifted when new ratings arrived, so forced runs kept favouring the newest samples.) No sample is ever excluded. The run record includes `replay_recent` (picks among the newest 20).

**Age decay as a way to follow changing taste was deliberately rejected.** The rank weight above only speeds up the learning of new feedback. A decay strong enough to forget old samples would let the model follow changing taste automatically, but the design decision is that a change of taste means starting a new session. Automatic detection of contradictions in random everyday use is not trustworthy, so no steering of a running session is offered.

## 9. Checkpointing and VRAM notes

- Gradient checkpointing is applied per block (depth 2). In testing this cut a step from about 175 s to 13 s and removed out-of-memory errors.
- The training model is loaded with `force_full_load`; model reload happens when switching from training to generation. Dynamic VRAM patchers print a warning; training on a shared dynamic patcher works in testing but is unchecked beyond that.
- Training dtype is bf16; adapters are bf16.
- Generation runs inside inference mode and moves adapter tensors there, turning them into inference tensors. Before training, parameters are re-materialised, with `requires_grad` set by `ndim > 0` (the frozen scalar `alpha` has none). An earlier version lost `requires_grad` after restart and failed the first training with an empty parameter list.
- Batch size is capped at 4 per step.
- Turbo split: `sampling_model` receives the learned LoRA, but training always uses `model`. Both should come from the same loaded model to avoid two copies in memory.

## 10. Report data flow

Each training run appends one `trained` event to `feedback.jsonl` with: loss first/last, per-sample reward and error summaries, saturation, solved fraction, class weights, anchor mean, `kto_z`, `lora_norm`, `lora_step`, `param_norm`, `param_step`, rank, resolution, timing. Each generation appends a `generated` event with the count and LoRA version.

`/learn_from_use/report_data` reads `feedback.1.jsonl` then `feedback.jsonl`, flattens trained events (reward by label, replay and new counts, step time) and builds per-version generation and Like/Dislike counts (cancellations accounted for). The page groups consecutive versions into bins of at least 20 generations and plots the dislike rate. It is a plain HTML file: EMA smoothing, ranges, synchronised crosshair, table view. Data is read only on open or refresh.

`lora_norm` is the Frobenius norm of the effective product `up @ down` summed over modules, computed from r x r products only: `||BA||_F^2 = sum((B^T B) * (A A^T))`. The per-run change uses the same identity at rank 2r on `[B1, -B0] @ [A1; A0]`. The alpha/rank scale is left out since it is constant in a session.

Caveat: `anchor_mean` changed meaning when the anchor base moved from LoRA-off to the run-start LoRA, so older logs are not comparable (the settings-change markers do not catch this).

## 11. Open questions and deferred designs

- **Keep pool.** Unrated images that get dropped on the next generation could be stored as a weak "keep" signal (penalise drift only, weight about 0.3, base = run-start LoRA). Deferred: masked dislikes already give a large "stay as is" signal outside the mask through the anchor. Gaps left are unmasked ratings and topics with little feedback. Revisit only if images of kinds that were never rated visibly shift in style or colour.
- **Sigma weighting / v-space loss.** x0-space error is larger at high noise. Whether to reweight by sigma is untested.
- **Diversity metric.** Collapse toward a few poses or compositions is a risk (mostly from Likes, which pull), but there is no measure of output diversity yet. Candidates: embedding spread over a fixed prompt set, or LoRA-off versus LoRA-on difference. Not implemented.
- **Pair reference cache.** Pairs recompute both LoRA-off forwards each step.
- **Separate `beta` for DPO.** Currently shared with KTO.
- **Only first conditioning entry** of each sample is trained; multi-entry conditioning is untested.
- **Version picker.** Generating with a chosen snapshot version (rather than the latest) is not offered; attaching a snapshot with a separate LoRA node would apply the learned LoRA twice.
- **Using reason text** (tags, VLM critique) was dropped from the UI and is not planned now.
- **Time-limited or capped replay pool** is not needed until the pool reaches thousands of samples.

## 12. History of notable fixes

- **KTO saturation (2026-12-10).** The first long test (about 100 feedback events, `beta` 1000, `lr` 1e-4, rank 64) degraded images into high contrast and jitter. The log showed `e_lora / e_ref` of 1.25 to 1.8 for all samples, so `r` was about -20 to -33, both sigmoids were saturated with near-zero gradient, yet AdamW's normalisation still moved the weights in a noise direction, and `kto_z` stayed at 0. The absolute-error reward `beta * (e_ref - e_lora)` with `beta` 1000 was the cause. Fix: log-ratio reward (scale-free), default `beta` 5 (later results suggest 50 to 100), class weights, outside-mask anchor.
- **Reference cache degeneration.** With 8 entries, reuse probability reached 1 and training used only 8 fixed noise pairs. Reuse is capped at 0.5 and the oldest entry is replaced when full.
- **B x B forward bug.** Passing per-sample conditioning lists to ComfyUI's batched cond path applied each cond to the whole batch and averaged, costing B x B forwards and training on mixed prompts. Per-sample forwards fix both the speed and the objective (about 1 s per sample).
- **Checkpoint patching crash.** See section 7.
- **LoRA file format.** Snapshots now use standard ComfyUI keys; the older format was not loadable by LoRA loaders and did not restore after restart.
- **Inference-tensor parameters** after generation: parameters are re-created before training (section 9).
- **Report tooltip bug.** Empty charts did not register a hover handler, so tooltips showed on the wrong chart; fixed by comparing handler identity instead of index.
- **First report reading (beta 5, rank 16).** `r` stayed within +-0.02, in the linear region of the sigmoid: solved and saturated fractions were 0 and the loss was flat, while each run still moved the LoRA by 4 to 5 percent of its norm, since Adam's step size is independent of gradient magnitude. This suggested undirected movement and motivated the norm-growth diagnostic (square-root versus linear growth) and testing higher `beta`.
