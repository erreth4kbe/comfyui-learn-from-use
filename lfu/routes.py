"""HTTP routes (DESIGN 4.3). Registered on import via PromptServer.instance.routes.

ComfyUI mirrors every route under /api, so the frontend reaches these through api.fetchApi().
"""

import asyncio
import base64
import io
import json
import logging
import math
import os
import random

import numpy as np
import torch
from aiohttp import web
from PIL import Image

from server import PromptServer

from . import session as S


def _decode_mask(b64: str):
    """PNG (base64 or data URL) -> float [H,W] tensor in 0..1 (painted = 1), or None if empty."""
    if "," in b64[:64]:
        b64 = b64.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    img.load()
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        alpha = rgba.getchannel("A")
        lo, hi = alpha.getextrema()
        if not (lo == 255 and hi == 255):
            arr = np.asarray(alpha, dtype=np.float32) / 255.0   # transparent canvas: alpha = paint
        else:
            arr = np.asarray(rgba.convert("L"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    if arr.max() <= 0.0:
        return None
    return torch.from_numpy(arr.copy())


def _bad(msg, status=400, key=None, **params):
    """Error response. `msg` is English; an optional `key` (+ params) lets the frontend show a localised text."""
    body = {"error": msg}
    if key:
        body["error_key"] = key
        body["error_params"] = params
    return web.json_response(body, status=status)


routes = PromptServer.instance.routes


@routes.post("/learn_from_use/feedback")
async def lfu_feedback(request):
    try:
        data = await request.json()
    except Exception:
        return _bad("invalid JSON body")
    if not isinstance(data, dict):
        return _bad("body must be an object")

    session = data.get("session")
    sample_id = data.get("sample_id")
    label = data.get("label")
    reason = data.get("reason", "")
    if not isinstance(session, str) or not session:
        return _bad("session required")
    if not isinstance(sample_id, str) or not sample_id:
        return _bad("sample_id required")
    if label not in ("like", "dislike"):
        return _bad("label must be 'like' or 'dislike'")
    if not isinstance(reason, str):
        return _bad("reason must be a string")

    mask = None
    mask_b64 = data.get("mask_png_base64")
    if mask_b64:
        if not isinstance(mask_b64, str):
            return _bad("mask_png_base64 must be a string")
        try:
            mask = _decode_mask(mask_b64)
        except Exception as e:
            return _bad(f"could not decode mask: {e}")

    sess = S.get_session(session)
    try:
        meta = await asyncio.to_thread(sess.rate, sample_id, label, reason, mask)
    except KeyError:
        return _bad("unknown, expired or already rated sample_id")
    except Exception as e:
        logging.exception("[LFU] failed to store feedback")
        return web.json_response({"error": f"store failed: {e}"}, status=500)
    return web.json_response({"ok": True, "meta": meta, "status": sess.status()})


@routes.post("/learn_from_use/feedback_cancel")
async def lfu_feedback_cancel(request):
    try:
        data = await request.json()
    except Exception:
        return _bad("invalid JSON body")
    if not isinstance(data, dict):
        return _bad("body must be an object")
    session = data.get("session")
    sample_id = data.get("sample_id")
    if not isinstance(session, str) or not session:
        return _bad("session required")
    if not isinstance(sample_id, str) or not sample_id:
        return _bad("sample_id required")
    sess = S.get_session(session)
    try:
        await asyncio.to_thread(sess.unrate, sample_id)
    except ValueError:
        return _bad("Already used for training - cannot be cancelled", status=409, key="err_cancel_trained")
    except KeyError:
        return _bad("This sample cannot be cancelled (earlier generation or correction pair)", key="err_cancel_invalid")
    except Exception as e:
        logging.exception("[LFU] failed to cancel feedback")
        return web.json_response({"error": f"cancel failed: {e}"}, status=500)
    return web.json_response({"ok": True, "status": sess.status()})


@routes.post("/learn_from_use/feedback_mask")
async def lfu_feedback_mask(request):
    """Change the mask of an already submitted (untrained) sample; empty / missing mask = whole image."""
    try:
        data = await request.json()
    except Exception:
        return _bad("invalid JSON body")
    if not isinstance(data, dict):
        return _bad("body must be an object")
    session = data.get("session")
    sample_id = data.get("sample_id")
    if not isinstance(session, str) or not session:
        return _bad("session required")
    if not isinstance(sample_id, str) or not sample_id:
        return _bad("sample_id required")
    mask = None
    mask_b64 = data.get("mask_png_base64")
    if mask_b64:
        if not isinstance(mask_b64, str):
            return _bad("mask_png_base64 must be a string")
        try:
            mask = _decode_mask(mask_b64)
        except Exception as e:
            return _bad(f"could not decode mask: {e}")
    sess = S.get_session(session)
    try:
        await asyncio.to_thread(sess.set_mask, sample_id, mask)
    except ValueError:
        return _bad("Already used for training - the mask cannot be changed", status=409, key="err_mask_trained")
    except KeyError:
        return _bad("The mask of this sample cannot be changed (earlier generation or correction pair)", key="err_mask_invalid")
    except Exception as e:
        logging.exception("[LFU] failed to update mask")
        return web.json_response({"error": f"mask update failed: {e}"}, status=500)
    return web.json_response({"ok": True})


@routes.post("/learn_from_use/refine_request")
async def lfu_refine_request(request):
    try:
        data = await request.json()
    except Exception:
        return _bad("invalid JSON body")
    if not isinstance(data, dict):
        return _bad("body must be an object")
    session = data.get("session")
    sample_id = data.get("sample_id")
    if not isinstance(session, str) or not session:
        return _bad("session required")
    if not isinstance(sample_id, str) or not sample_id:
        return _bad("sample_id required")

    mask_b64 = data.get("mask_png_base64")
    if not mask_b64 or not isinstance(mask_b64, str):
        return _bad("mask_png_base64 required")
    try:
        mask = _decode_mask(mask_b64)
    except Exception as e:
        return _bad(f"could not decode mask: {e}")
    if mask is None:
        return _bad("mask is empty")

    seed = data.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        seed = random.getrandbits(31)

    text = data.get("prompt")
    text = text.strip()[:4000] if isinstance(text, str) else ""
    trace_from = data.get("trace_from")
    trace_from = str(trace_from) if isinstance(trace_from, (str, int)) and not isinstance(trace_from, bool) else None

    sess = S.get_session(session)
    try:
        await asyncio.to_thread(sess.get_sample_source, sample_id)
    except KeyError:
        return _bad("unknown or expired sample_id", 404)
    except Exception as e:
        logging.exception("[LFU] refine source lookup failed")
        return web.json_response({"error": f"lookup failed: {e}"}, status=500)
    version = sess.set_refine_request(sample_id, mask, seed, prompt=text, trace_from=trace_from,
                                      tagged=data.get("tagged") is True)
    return web.json_response({"ok": True, "request_version": version})


@routes.post("/learn_from_use/refine_confirm")
async def lfu_refine_confirm(request):
    try:
        data = await request.json()
    except Exception:
        return _bad("invalid JSON body")
    if not isinstance(data, dict):
        return _bad("body must be an object")
    session = data.get("session")
    candidate_id = data.get("candidate_id")
    if not isinstance(session, str) or not session:
        return _bad("session required")
    if not isinstance(candidate_id, str) or not candidate_id:
        return _bad("candidate_id required")
    sess = S.get_session(session)
    try:
        pair_id = await asyncio.to_thread(sess.confirm_refine, candidate_id)
    except KeyError:
        return _bad("unknown or expired candidate_id", 404)
    except Exception as e:
        logging.exception("[LFU] failed to store pair")
        return web.json_response({"error": f"store failed: {e}"}, status=500)
    return web.json_response({"ok": True, "pair_id": pair_id, "status": sess.status()})


@routes.post("/learn_from_use/export_lora")
async def lfu_export_lora(request):
    """Merged LoRA file (main * strength - dislike * dislike_strength) into <session dir>/export/."""
    from . import export as E
    try:
        body = await request.json()
        sess = S.get_session(str(body.get("session") or "default"), str(body.get("storage_dir") or ""))
        strength = float(body.get("strength", 1.0))
        dislike_strength = float(body.get("dislike_strength", 1.0))
        loss_mode = str(body.get("loss_mode") or "sft")
    except (ValueError, TypeError) as e:
        return _bad(f"bad request: {e}")
    try:
        res = await asyncio.to_thread(E.export_lora, sess, strength, dislike_strength, loss_mode)
    except E.ExportError as e:
        return _bad(str(e), key=e.key)
    except Exception as e:
        logging.exception("[LFU] LoRA export failed")
        return web.json_response({"error": f"export failed: {e}"}, status=500)
    return web.json_response(res)


# ---------------------------------------------------------------- report page
REPORT_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report.html")
_KIND_SIGN = {"like": 1.0, "dislike": -1.0, "pair": 1.0}   # signed margin: positive = label satisfied


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def _slim_run(rec):
    """One 'trained' log record -> flat scalars for the charts (per-sample data summarised, lists counted)."""
    out = {k: v for k, v in rec.items()
           if k != "event" and (v is None or isinstance(v, (int, float, str, bool)))}
    out["n_new"] = len(rec.get("ids") or [])
    out["n_replay"] = len(rec.get("replayed") or [])
    t = rec.get("timing") or {}
    out["step_s"] = t.get("full_step_s_excl_first")
    out["batch_size"] = t.get("batch_size")
    by_kind = {"like": [], "dislike": [], "pair": []}
    anchors = []
    for s in (rec.get("per_sample") or {}).values():
        k = s.get("kind")
        if k in by_kind and isinstance(s.get("r_last"), (int, float)):
            by_kind[k].append(s["r_last"])
        if isinstance(s.get("anchor_last"), (int, float)):
            anchors.append(s["anchor_last"])
    out["r_like"] = _mean(by_kind["like"])                                   # raw reward (want > 0)
    out["r_dislike"] = _mean(by_kind["dislike"])                             # raw reward (want < 0)
    out["margin_pair"] = _mean(by_kind["pair"])                              # DPO margin (want > 0)
    out["n_like_run"], out["n_dislike_run"], out["n_pair_run"] = (len(by_kind[k]) for k in ("like", "dislike", "pair"))
    out["anchor_last_mean"] = _mean(anchors)
    return out


def _version_rates(gen, rated):
    """gen: version -> images generated; rated: sample_id -> (label, version) after cancels.
    Only versions with logged generations (logging started 2026-12-10) are returned."""
    out = {v: {"v": v, "generated": n, "like": 0, "dislike": 0} for v, n in gen.items()}
    for label, v in rated.values():
        if v in out and label in ("like", "dislike"):
            out[v][label] += 1
    return [out[v] for v in sorted(out)]


def _read_report(sess_dir):
    runs, feedback = [], []
    gen, rated = {}, {}
    for fn in ("feedback.1.jsonl", "feedback.jsonl"):        # rotated (older) file first
        p = os.path.join(sess_dir, fn)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                ev = rec.get("event")
                if ev == "trained" and rec.get("loss_mean") is not None and rec.get("lora") != "dislike":   # dislike LoRA runs are not the main LoRA's history
                    runs.append(_slim_run(rec))
                elif ev == "feedback":
                    feedback.append({"ts": rec.get("ts"), "label": rec.get("label")})
                    if isinstance(rec.get("lora_version"), int):
                        rated[rec.get("sample_id")] = (rec.get("label"), rec["lora_version"])
                elif ev == "feedback_cancel":
                    rated.pop(rec.get("sample_id"), None)
                elif ev == "generated" and isinstance(rec.get("lora_version"), int):
                    gen[rec["lora_version"]] = gen.get(rec["lora_version"], 0) + int(rec.get("n") or 0)
    return {"runs": runs, "feedback": feedback, "versions": _version_rates(gen, rated)}


@routes.get("/learn_from_use/report")
async def lfu_report(request):
    if not os.path.exists(REPORT_HTML):
        return _bad("report.html missing", 404)
    return web.FileResponse(REPORT_HTML, headers={"Cache-Control": "no-cache"})


@routes.get("/learn_from_use/sessions")
async def lfu_sessions(request):
    dirs = await asyncio.to_thread(S.list_session_dirs)
    return web.json_response({"sessions": sorted(dirs)})


@routes.get("/learn_from_use/report_data")
async def lfu_report_data(request):
    name = request.rel_url.query.get("session", "")
    if not name:
        return _bad("session query parameter required")
    dirs = await asyncio.to_thread(S.list_session_dirs)
    d = dirs.get(S.sanitize_name(name))
    if d is None:
        return _bad("unknown session", 404)
    try:
        data = await asyncio.to_thread(_read_report, d)
    except Exception as e:
        logging.exception("[LFU] report read failed")
        return web.json_response({"error": f"read failed: {e}"}, status=500)
    data["session"] = name
    return web.json_response(data)


@routes.get("/learn_from_use/status")
async def lfu_status(request):
    name = request.rel_url.query.get("session", "")
    if not name:
        return _bad("session query parameter required")
    return web.json_response(S.get_session(name).status())
