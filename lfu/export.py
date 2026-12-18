"""Export one standard ComfyUI LoRA file = main LoRA * strength - dislike LoRA * dislike_strength (exact merge).

LoRA deltas add: strength * s_a * (up_a @ down_a) - w * s_b * (up_b @ down_b)
  = cat([strength * s_a * up_a, -w * s_b * up_b], dim=1) @ cat([down_a, down_b], dim=0)
so the merged module has rank r_a + r_b and no SVD (no approximation) is needed. s = alpha / rank; the merged file
stores alpha = its rank, so a loader applies it with scale 1 (LoraLoader strength then scales both parts together).
"""

import os

import torch

from . import session as S

_UP, _DOWN, _ALPHA = ".lora_up.weight", ".lora_down.weight", ".alpha"


class ExportError(Exception):
    def __init__(self, msg, key=None):
        super().__init__(msg)
        self.key = key


def _fmt(x):
    return f"{float(x):g}"


def _split_modules(sd):
    """standard-key state dict -> {module: {"up", "down", "alpha" | None}}"""
    sd = S.to_standard_lora_keys(sd)
    if any(k.endswith(".lora_mid.weight") for k in sd):
        raise ExportError("Conv LoRA parts (lora_mid) are not supported by the export", "err_export_format")
    mods = {}
    for k, v in sd.items():
        for tail, name in ((_UP, "up"), (_DOWN, "down"), (_ALPHA, "alpha")):
            if k.endswith(tail):
                mods.setdefault(k[: -len(tail)], {})[name] = v
                break
    for m, p in mods.items():
        if "up" not in p or "down" not in p:
            raise ExportError(f"Incomplete LoRA module in the snapshot: {m}", "err_export_format")
    return mods


def _scale(p):
    rank = p["down"].shape[0]
    return (float(p["alpha"]) / rank) if p.get("alpha") is not None else 1.0


def merge_loras(parts):
    """parts: [(state dict with standard LoRA keys, factor)] -> (merged state dict, max rank over modules).
    The factor multiplies the part's delta (strength, or -dislike_strength). Computed in float32; saved in the
    parts' dtype if all tensors share one float dtype, else float32."""
    mods = [(_split_modules(sd), f) for sd, f in parts]
    dtypes = {p[n].dtype for ms, _ in mods for p in ms.values() for n in ("up", "down")}
    out_dtype = next(iter(dtypes)) if len(dtypes) == 1 and next(iter(dtypes)).is_floating_point else torch.float32
    out, max_rank = {}, 0
    for m in sorted({m for ms, _ in mods for m in ms}):
        ups, downs = [], []
        for ms, factor in mods:
            p = ms.get(m)
            if p is None:
                continue
            ups.append(p["up"].float() * (factor * _scale(p)))
            downs.append(p["down"].float())
        rank = sum(d.shape[0] for d in downs)
        out[m + _UP] = torch.cat(ups, dim=1).to(out_dtype).contiguous()
        out[m + _DOWN] = torch.cat(downs, dim=0).to(out_dtype).contiguous()
        out[m + _ALPHA] = torch.tensor(float(rank), dtype=torch.float32)
        max_rank = max(max_rank, rank)
    return out, max_rank


def _latest(lora_dir):
    snaps = S.snapshot_files(lora_dir)
    return (snaps[-1][0], os.path.join(lora_dir, snaps[-1][1])) if snaps else (None, None)


def export_lora(sess, strength, dislike_strength, loss_mode):
    """Write (or reuse) <session dir>/export/<prefix>_<session>_m####_d####_s<strength>_w<dislike_strength>.safetensors
    from the latest snapshot files on disk. Blocking: call from a thread. Returns a dict for the route."""
    import safetensors.torch
    strength, dislike_strength = float(strength), float(dislike_strength)
    main_ver, main_path = _latest(sess.lora_dir)
    dis_ver, dis_path = _latest(sess.dislike.lora_dir)
    use_main = main_path is not None and strength != 0
    use_dis = loss_mode != "kto" and dis_path is not None and dislike_strength != 0
    if not use_main and not use_dis:
        raise ExportError("Nothing to export: no trained LoRA with a non-zero strength yet.", "err_export_empty")
    # the file name only names the parts that are in the file
    mv = f"{main_ver:04d}" if use_main else "x"
    dv = f"{dis_ver:04d}" if use_dis else "x"
    stem = S.sanitize_name(f"{sess.lora_prefix}_{sess.name}_m{mv}_d{dv}_s{_fmt(strength) if use_main else 0}"
                           f"_w{_fmt(dislike_strength) if use_dis else 0}")
    out_dir = os.path.join(sess.dir, "export")
    path = os.path.join(out_dir, stem + ".safetensors")
    result = {"path": path, "file": stem + ".safetensors", "main_version": main_ver if use_main else None,
              "dislike_version": dis_ver if use_dis else None}
    if os.path.isfile(path):
        with safetensors.torch.safe_open(path, framework="pt", device="cpu") as f:
            rank = int((f.metadata() or {}).get("rank", 0))
            modules = sum(1 for k in f.keys() if k.endswith(_UP))
        return {**result, "rank": rank, "modules": modules, "reused": True}

    parts = []
    if use_main:
        parts.append((safetensors.torch.load_file(main_path, device="cpu"), strength))
    if use_dis:
        parts.append((safetensors.torch.load_file(dis_path, device="cpu"), -dislike_strength))
    merged, rank = merge_loras(parts)
    os.makedirs(out_dir, exist_ok=True)
    tmp = path + ".tmp"
    safetensors.torch.save_file(merged, tmp, metadata={
        "lfu_format": "comfy_lora", "session": sess.name, "rank": str(rank),
        "main_version": str(main_ver if use_main else ""), "dislike_version": str(dis_ver if use_dis else ""),
        "strength": _fmt(strength), "dislike_strength": _fmt(dislike_strength)})
    S._replace(tmp, path)
    return {**result, "rank": rank, "modules": sum(1 for k in merged if k.endswith(_UP)), "reused": False}
