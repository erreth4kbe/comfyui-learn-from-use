# ComfyUI Learn From Use

Rate images while you generate, and let a LoRA learn from that feedback inside your normal generation loop.

Add two nodes to a workflow. After each generation, paint a mask over a part you like and click **Like**, or paint over a flaw and let an inpaint fix it. The next time you press Queue, the main node trains the LoRA for a few optimizer steps on that feedback, attaches it to the model, and generates. A confirmed inpaint fix is stored as a correction pair (original = worse, fix = better), and the LoRA learns the fix in the masked region.

The LoRA is meant to work together with your prompt: it makes the model fail less often at things the prompt already asks for. It is deliberately conservative. In the default `sft` mode each sample is trained only up to a fixed amount, and the overall colour or tone of the image is hardly touched (use the prompt for that).

It is not a training tool. It is a way to nudge a model toward your taste by using it.

> **Status: experimental / alpha.**
> Tested only with Krea2 (int8 checkpoint) on an RTX 5090 (32 GB). The defaults come from tests on a handful of topics (glasses, latte art, door colour); other topics may need other amounts of training. Stored data formats may change between versions, so do not rely on old sessions surviving an update.

## Features

- **Feedback panel** on the feedback node: one card per generated image, with a brush to paint a mask and a Like button.
- **Immediate submit.** Clicking Like submits at once. Clicking it again cancels the submission (until the sample has been trained).
- **Mask editing until trained.** You can change the mask of a submitted sample while it is still waiting to be trained. An empty mask means the whole image.
- **Inpaint correction to correction pair.** Paint a mask, generate a corrected candidate, confirm it: the corrected image is learned in the masked region, most strongly where it really differs from the original.
- **Dislikes (and originals of correction pairs) train a separate dislike LoRA.** In the default `sft` mode a dislike is stored with its mask and trained with the plain `sft` loss into its own LoRA (`lora_dislike/`; it also learns the original of every correction pair, with the pair's mask, while the corrected image goes to the main LoRA), which is subtracted at generation (`dislike_strength`, default 1.0). Training dislikes into the main LoRA either damaged the image or got in the way of the likes (a dislike does not say what to draw instead); subtracting a separate LoRA did neither. Test basis (2026-12-18): on a black-door test the subtraction removed most black doors with clean texture and kept a like LoRA's effect; strength 2 began to change the concept. Not tested with many different flaws mixed - the dislike LoRA grows as dislikes accumulate, so lower `dislike_strength` if images drift. The steps of a run are shared between the two LoRAs when both have new feedback. To fix a flaw with a target, make a correction pair.
- **Per-sample training limit (`sft`).** Each sample is drawn into training only up to a fixed number of times over all runs (a correction pair about 20 steps, a like about 25), then kept on record only. `kto` has no such limit; it replays samples it has already learned less often.
- **Untouched training targets.** The sampler's own latent is stored and trained as is: it is never decoded, rescaled or re-encoded (a VAE round trip degrades fine grain, and because the LoRA's own outputs are fed back as targets the error would compound). A latent above the `train_resolution` cap is cropped, not shrunk.
- **Replay with priority.** Each run mixes in older samples; little-trained ones are picked more often.
- **Training objectives.** `sft` (default) learns the liked or corrected image. `kto` (experimental) trains likes and dislikes with KTO and pairs as region Diffusion-DPO. In closed-loop tests (2026-12-18) `kto` did not beat `sft`: it either barely learned corrections (low learning rate) or broke the texture (3e-4).
- **Corrections drawn without the LoRA.** The feedback node switches the learned LoRA off while it inpaints a correction (`correct_with_lora`, off by default). A correction drawn with the LoRA becomes a training target that carries the LoRA's own look, and in closed-loop tests this fed back into wrinkled, embossed textures within 25-35 cycles; drawn without it the texture stayed close to the original while the corrections were still learned.
- **Raw-model / turbo-model split.** Train against the raw model and generate on a speed-up (turbo) variant.
- **A/B output.** A third output, `model_without_lora`, is the generation model with the learned LoRA switched off, for side-by-side comparison.
- **Rolling LoRA snapshots** saved in the standard ComfyUI LoRA format, loadable with a normal LoRA loader.
- **Training report page** with charts of the training signals and of the dislike rate per LoRA version.
- English UI by default, with a Korean locale that follows ComfyUI's language setting.

## Installation

```
cd ComfyUI/custom_nodes
git clone https://github.com/erreth4kbe/comfyui-learn-from-use
```

Restart ComfyUI. No extra Python packages are required: the node uses only what ComfyUI already ships (PyTorch, NumPy, Pillow, and ComfyUI's own training helpers from `comfy_extras.nodes_train`). Use a ComfyUI version that includes the LoRA training nodes and the bypass-mode weight adapters.

## Example workflow

`example_workflows/example.json` is a complete Krea2 setup: raw model for training, turbo LoRA for generation, feedback node with inpaint correction wired. ComfyUI lists it in the workflow template browser under this node pack; you can also drag the file onto the canvas.

Swap in the files you have:

- `UNETLoader` loads `krea2_raw_int8_convrot.safetensors`, a locally converted int8 copy of the raw (non-turbo) Krea2 model. Use your own raw Krea2 checkpoint.
- `LoraLoaderBypassModelOnly` loads the Krea2 turbo LoRA (`krea2_turbo_lora_rank_64_bf16.safetensors`). Remove it and leave `sampling_model` unconnected if you generate with the raw model.
- Text encoder and VAE are the Comfy-Org Krea-2 files (download links are embedded in the workflow).

The sample uses the node defaults (`sft`, 10 training steps, learning rate 3e-4, rank 16), 8 sampling steps, and `refine_denoise` 0.75.

## Nodes and wiring

All nodes are in the category `learn_from_use`.

### Learn From Use (`LearnFromUse`)

Takes a MODEL, trains if there is new feedback, and returns the model with the LoRA attached.

Outputs: `model` (generation model + learned LoRA), `session` (handle for the feedback node), `model_without_lora` (A/B comparison).

| Input | Default | Meaning |
|---|---|---|
| `model` | | The training base: the raw (non-turbo) model. int8 recommended. |
| `session` | `default` | Session name. LoRA, samples and logs are stored under this name. Letters of any language are kept; spaces and other symbols become `_`. |
| `enabled` | on | Off passes the model through: no LoRA, no training. |
| `strength` | 1.0 | LoRA strength at generation time. 0 turns the effect off. |
| `train_steps` | 10 | Optimizer steps per run that has new feedback. |
| `learning_rate` | 3e-4 | AdamW learning rate. |
| `rank` | 16 | LoRA rank. Only used when the session is first created. |
| `loss_mode` | `sft` | `sft` (likes and correction pairs, plus the dislike LoRA) or `kto` (experimental, see above). |
| `beta` | 5.0 | `kto` only: scale of the KTO/DPO reward. See [tuning notes](#tuning-notes). |
| `replay` | 4 | Older samples mixed into each run. |
| `sampling_model` (optional) | | Generation model, e.g. raw model + turbo LoRA. If empty, the LoRA is attached to `model`. |
| `force_train` (optional) | off | Train on every queue even without new feedback (for timing or extra passes). Leave off normally. |
| `train_resolution` (optional) | 1024 | Cap on the training area (about this many pixels per side, by area). Latents at or below it are trained as they are; larger ones are cropped (never rescaled) to about that area with the same aspect ratio. The crop window moves between runs and masked samples are cropped around their mask. Lower it if VRAM runs out. 0 = no cap. |
| `lora_name` (optional) | `lfu` | Prefix of snapshot files. |
| `keep_snapshots` (optional) | 5 | Rolling number of LoRA files kept. 0 keeps all. |
| `storage_dir` (optional) | `<ComfyUI user>/learn_from_use` | Where session folders are stored. |
| `anchor_weight` (optional) | 1.0 | `kto` only: keeps the area outside a mask close to the start of the run. 0 turns it off. |
| `dislike_strength` (optional) | 1.0 | `sft` only: weight with which the dislike LoRA is subtracted at generation. 0 turns it off. |
| `timestep_sampling` (optional) | shift | How training noise levels are drawn. `shift`: logit-normal through the model's own shifted schedule (as SD3/Flux train). `decay`: the earlier hand-made curve that fades training out toward the end of generation; it also kept texture in like-only loops but lifted the blacks into a hazy look. |

**Export LoRA.** The button at the bottom of the node (it is not saved in the workflow) writes ONE standard LoRA file from the latest snapshots on disk, using the node's current `strength`, `dislike_strength` and `loss_mode`:

```
exported = main LoRA * strength  -  dislike LoRA * dislike_strength
```

The merge is exact (the two LoRAs are concatenated, no SVD), so the file's rank is the sum of both ranks (e.g. 16 + 16 = 32). The ratio between the two parts is fixed at export; a loader's strength then scales both together. The file goes to `<session folder>/export/<lora_name>_<session>_m<main version>_d<dislike version>_s<strength>_w<dislike_strength>.safetensors` (an existing file with the same name is reused); move it into `models/loras` yourself to use it with a LoRA loader. In `kto` mode, or with `dislike_strength` 0, only the main LoRA is exported (scaled by `strength`).

Load it with a normal LoRA loader such as `LoraLoaderModelOnly`; the order relative to other LoRA loaders does not matter. Checked 2026-12-18 (Krea2 int8 + Turbo): this gave nearly the same image as the node itself. Avoid `LoraLoaderBypassModelOnly` when another bypass loader is in the chain (e.g. a Turbo LoRA loaded in bypass mode): ComfyUI's bypass loaders do not stack, only the last one takes effect.

### Learn From Use (Feedback) (`LearnFromUseFeedback`)

An output node. It shows the generated images, registers each one as a pending sample, and provides the feedback panel.

| Input | Meaning |
|---|---|
| `session` | From `Learn From Use`. |
| `images` | The decoded images (VAE Decode). |
| `latent` | The KSampler output latent of the same batch. |
| `positive` | The same positive CONDITIONING that goes into the KSampler. |
| `model` (optional) | Needed for inpaint corrections: the `model` output of `Learn From Use`. The learned LoRA is switched off for the correction unless `correct_with_lora` is on. |
| `vae` (optional) | Needed for inpaint corrections only. |
| `clip` (optional) | Needed only if you type a separate correction prompt in the panel. |
| `refine_settings` (optional) | `follow sampler`: use the steps, sampler and scheduler of the sampler that made the latent. `manual`: use the `refine_*` values below. |
| `refine_steps`, `refine_sampler`, `refine_scheduler` (optional) | Inpaint settings used by `manual` (and as fallback when the sampler settings cannot be found). |
| `refine_denoise` (optional) | Inpaint denoise, used in both modes (default 0.75). |
| `grow_mask` (optional) | Pixels by which the mask is expanded before inpainting (default 16). |
| `correct_with_lora` (optional) | Off (default, recommended): corrections are inpainted without the learned LoRA. On: with it (see Features). |

The inputs are optional so that an unconnected feedback node does not break validation of the whole workflow; unconnected required inputs simply skip sample registration for that run.

### Wiring

```
Load Krea2 int8 -> Learn From Use -> KSampler -> VAE Decode -> (Preview/Save)
                       |  session          |           |
                       +----------+        |LATENT     |IMAGE
                                  v        v           v
 positive CONDITIONING ------> Learn From Use (Feedback)
```

Also connect your VAE to `Feedback.vae` (sharp training targets, and needed for inpaint corrections) and `Learn From Use.model` to `Feedback.model` (inpaint corrections).

With a turbo / speed-up LoRA, train on the raw model and generate on the turbo one:

```
Load Krea2 --+--------------------------> Learn From Use.model           (training base, raw)
             +--> LoraLoader (turbo) ---> Learn From Use.sampling_model  (generation)
Learn From Use.model output (= turbo + learned LoRA) -> KSampler, and -> Feedback.model
```

Few-step distilled models are trained for a handful of fixed sigmas, while the loss samples random ones. Training directly on them mostly fights the distillation, so the LoRA is learned against the raw model and only added on top of the turbo model when generating. Leave `sampling_model` empty if you do not use a turbo LoRA.

For an A/B check, connect `model_without_lora` to a second KSampler with the same seed and conditioning, and compare the two decoded images (for example with an image comparer node). Do not connect this branch to the feedback node. Bypass the branch (Ctrl+B) when you are not comparing, since it doubles generation time.

## Using the feedback panel

1. Queue the workflow. The feedback node shows one card per generated image.
2. Paint a mask over the part you like, for example the colour of a door. No mask means the whole image, and then the LoRA also copies unrelated details (in tests an unmasked like moved door handles, flower pots and framing along with the door colour). The brush size is remembered.
3. Click **Like**. The feedback is submitted immediately and the card is locked. Click it again to cancel, as long as the sample has not been trained yet.
4. You can still edit the mask of a submitted sample until it has been trained.
5. Queue again. If there is untrained feedback, `Learn From Use` trains for `train_steps` steps first (typically a few seconds to tens of seconds), then generates with the updated LoRA. Without new feedback there is no extra cost.

Images you do not rate are not used for training. A correction pair teaches more per sample than a like: in tests a pair was learned after about 10 training steps, a masked like needed about 25.

### Inpaint corrections

1. Paint a mask over the flaw and press the refine button on the card. This runs only the feedback node (partial execution), so the upstream generation is not repeated.
2. A candidate appears in the card: the masked area is resampled with the generation model without the learned LoRA (the rest stays as in the original latent). Set `correct_with_lora` to draw it with the LoRA instead.
3. Confirm the candidate to store a pair (corrected = preferred, original = rejected) and lock the card, or try another seed, or cancel. Pairs cannot be cancelled after confirming.

Use `refine_denoise` of about 0.6 to 0.8 for corrections. With 1.0 the region is repainted from scratch, which often gives a different image rather than a fixed one and produces noisy pairs.

## Training report

Open the report in any of these ways:

- the "Training report" link at the bottom of the feedback panel,
- right-click the feedback node and choose "Open training report",
- browse to `http://<your ComfyUI host:port>/learn_from_use/report` (the port depends on your install, for example 8188 for the portable build, 8000 for Desktop). Add `?session=<name>` to pick a session, and `?lang=ko` or `?lang=en` to force the language.

The page reads the session log only when you open or refresh it. Several charts (rewards, saturation, the anchor, the KTO reference point) only have data in `kto` mode. Nothing runs in the background. Charts cover loss, reward by label, saturation and solved fraction, LoRA size and per-run change, the outside-mask anchor, the KTO reference point, accumulated feedback, and run time. Dotted vertical lines mark changes of settings.

How to read the key ones:

- **Reward by label (like vs dislike).** The two curves should separate around 0: likes positive, dislikes negative. If both sit at about 0, the signal is too weak (try a larger `beta`).
- **Saturated fraction.** Share of rewards far from the reference point (more than 5 away), where the sigmoid gradient is almost zero. Keep it below about 30 percent; high means beta is too large. Near 0 is fine on its own, but near 0 together with rewards stuck at about 0 means beta is too small.
- **Dislike rate per LoRA version.** The report groups generations by LoRA version and shows how often they were disliked. This is the real effect metric, since you normally generate with random seeds and prompts and cannot compare like for like. A falling dislike rate means the LoRA is helping.
- **LoRA norm.** If it grows roughly with the square root of the number of runs, the updates behave like a random walk (noise). If it grows linearly, the updates have a consistent direction.
- **Per-run change** relative to the LoRA norm shows how far each run moves the weights.

## Tuning notes

- **Amount of training.** Training happens only when new feedback arrives (`train_steps` per run, shared with `replay` older samples), and each sample stops after its cap. A few likes alone are therefore learned only weakly; the effect builds up as feedback accumulates.
- **`beta`** (`kto` only). The reward is `r = beta * log(e_ref / e_lora)`, where `e` is the masked reconstruction error. Observed log ratios per run are small (about 0.005), so `beta` 5 gives almost no signal. Try 50 to 100 and watch the saturated fraction. Very large values (over 300 triggers a warning) saturate the sigmoids.
- **Learning rate.** For broad, slowly learned things such as anatomy, use a low rate and many runs rather than a high rate.
- **`replay`.** More replay protects older feedback from being forgotten at the cost of step time.
- **`train_resolution`.** A cap, not a resize: 1024 trains images up to about 1024x1024 whole and crops larger ones. Lower it (e.g. 768) if VRAM runs out; 0 trains the whole latent at any size at higher cost.
- **`rank`.** Fixed when the session is created. Start a new session to change it.
- **`anchor_weight`** (`kto` only). Raise it if local fixes spread to the rest of the image. Set 0 to disable.
- **`refine_denoise`.** 0.6 to 0.8 for corrections (see above).
- **Changing taste.** There is no way to steer a running session in a new direction. If your taste changes, start a new session (new `session` name).

## Storage layout

Each session lives in `<storage_dir>/<session>/` (default `<ComfyUI user>/learn_from_use/<session>/`):

```
lora/<lora_name>_0001.safetensors   rolling LoRA snapshots (standard ComfyUI LoRA keys)
lora_dislike/, state_dislike.pt     the same for the dislike LoRA (sft)
export/                             merged LoRA files written by the Export LoRA button
state.pt                            optimizer state, version counters, reference cache, KTO reference point
samples/<id>.pt                     rated samples: latent, conditioning, mask, label
index.json                          per-sample metadata (label, trained flag, draw count, margin) and the feedback version
feedback.jsonl                      append-only event log (rotated to feedback.1.jsonl after 5 MB)
```

At most 500 samples are kept; the oldest trained ones are removed first. Conditioning tensors can be large (several MB per sample for Krea2), so budget disk space accordingly.

## Limitations and known issues

- Only Krea2 (int8) is tested. Other model families are untested and may fail.
- Few-step distilled models: train on the raw model and generate on the turbo model (see wiring). Training on the distilled model directly is not recommended.
- VRAM: training needs the full model loaded plus gradient checkpointing. It runs on 32 GB with an int8 Krea2 checkpoint; smaller cards are untested.
- Only the first conditioning entry of each sample is used for training.
- Bias and norm weights are not trained; only the bypass-mode LoRA adapters.
- Changing the model between runs invalidates the stored reference errors; the node detects this and rebuilds them.
- A log warning saying that the model patcher is dynamic is expected; training on a shared dynamic VRAM patcher works in testing but is not guaranteed.
- Data formats of sessions are not stable yet.

## License

GPL-3.0. The training code subclasses and reuses ComfyUI's GPL-3.0 training code (`comfy_extras.nodes_train`), so this package is distributed under the same license.

## Credits and references

- Diffusion-DPO (Wallace et al., 2023) and KTO / Diffusion-KTO ("Aligning Diffusion Models by Optimizing Human Utility", 2024) for the loss formulations.
- HERO (online human feedback with LoRA): https://arxiv.org/abs/2410.05116
- Focus-N-Fix (region-limited fine-tuning): https://arxiv.org/abs/2501.06481
- LocalDPO (mask-guided region DPO): https://arxiv.org/abs/2601.04068
- RPO: https://arxiv.org/abs/2503.11720
- FABRIC (training-free feedback): https://arxiv.org/abs/2307.10159
- ComfyUI TrainLoraNode: https://docs.comfy.org/built-in-nodes/TrainLoraNode
- ComfyUI Realtime LoRA Toolkit: https://github.com/shootthesound/comfyUI-Realtime-Lora
