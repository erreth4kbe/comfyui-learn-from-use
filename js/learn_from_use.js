// Learn From Use - frontend extension for the LearnFromUseFeedback node.
// Plain JS, no build step. Served from WEB_DIRECTORY ("./js").
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "LearnFromUseFeedback";
const PANEL_MIN_WIDTH = 380;
const BTN_BG = "rgba(90,90,90,0.55)";
const C_LIKE = "#2e7d32";
const C_DISLIKE = "#c62828";
const C_MASK = "#8e6d1f";
const C_PRIMARY = "#2f6fd6";
const BRUSH_KEY = "lfu.brushSize";            // mask brush size, kept across editor openings
const SESSION_TYPE = "LFU_SESSION";
const SESSION_COLOR = "#4DB6AC";              // teal: not used by any stock ComfyUI type

// ---------------------------------------------------------------- i18n
// English is the default; Korean is used when ComfyUI's language setting (Comfy.Locale) starts with "ko".
// Server messages arrive as English text plus an optional {key, params} (see lfu/nodes.py MESSAGES, lfu/routes.py
// error_key); when the key exists here the localised text is shown, otherwise the English text from the server.
const I18N = {
    en: {
        brush: "Brush",
        eraser_off: "Eraser off",
        eraser_on: "Eraser on",
        clear_all: "Clear all",
        done: "Done",
        cancel: "Cancel",
        placeholder: "Images appear here after generation",
        placeholder_inputs: "Images appear here once all inputs are connected",
        btn_like: "👍 Like",
        btn_dislike: "👎 Dislike",
        btn_mask: "🖌 Mask",
        btn_mask_set: "🖌 Mask ✓",
        btn_refine: "🎨 Inpaint correction",
        refine_busy: "Generating correction…",
        refine_tip_nomask: "Click the image to paint a mask first",
        refine_tip_saved: "A correction pair is already saved for this sample",
        refine_tip_done: "This sample is already submitted",
        refine_tip_ready: "Redraws the masked area with the current model",
        veil_submitted: "✓ Submitted - learned on the next generation",
        veil_trained: "✓ Submitted - used in training",
        veil_pair: "✓ Correction pair saved - original counts as 👎",
        hint_mask: "🖌 Click to mark an area",
        btn_confirm: "✓ Use this one",
        btn_retry: "🔄 Retry",
        btn_drop: "✕ Discard",
        btn_peek: "👁 Original",
        peek_tip: "Hold to show the original",
        prompt_ph: "Correction prompt (optional) - leave empty to inpaint with the original prompt",
        prompt_tip: "Prompt used only when redrawing the masked area (the clip input of this node must be connected).\nA confirmed correction pair is still learned under the original prompt.",
        badge_original: "Original",
        badge_candidate: "Correction candidate",
        badge_saved: "✓ Correction pair saved",
        badge_submitted: "{icon} Submitted - learned on the next generation",
        rate_tip_new: "Submits immediately. The mask can still be edited after submitting (until it is trained)",
        rate_tip_cancel: "Press again to cancel the submission (only until it is learned on the next generation)",
        rate_tip_none: "Cannot be cancelled",
        status_line: "LoRA v{v} · {untrained} untrained · 👍{likes} 👎{dislikes} 🎨{pairs}",
        status_title: "Session {session}\nStorage: {dir}\nTotal feedback: {total}\n👍 Like · 👎 Dislike · 🎨 Correction pair",
        status_fail: "Status check failed: {err}",
        mask_saving: "Saving mask…",
        mask_changed: "Mask updated",
        mask_removed: "Mask removed (whole image)",
        mask_fail: "Mask update failed: {err}",
        cancelling: "Cancelling…",
        cancelled: "Submission cancelled",
        cancel_fail: "Cancel failed: {err}",
        submitting: "Submitting…",
        submit_fail: "Submit failed: {err}",
        refine_need_inputs: "Inpaint correction needs the {inputs} input of this node connected (model = Learn From Use output)",
        refine_need_clip_ui: "To use a correction prompt, connect a CLIP to this node's clip input (leave the prompt empty to use the original prompt)",
        refine_fail: "Inpaint correction failed: {err}",
        refine_run_failed: "Inpaint correction failed - execution error or interrupted (check the console / server log)",
        confirm_fail: "Confirm failed: {err}",
        pair_saved_msg: "✓ Correction pair saved (original counts as 👎) - learned on the next queue",
        report_link: "Training report ↗",
        report_link_title: "LoRA training progress charts (new tab)",
        report_menu: "Open training report",
        // server messages (mirror lfu/nodes.py MESSAGES and lfu/routes.py error_key)
        missing_inputs: "Inputs not connected: {inputs} - this run does not register a sample.",
        refine_need_model_vae: "Inpaint correction needs the model and vae inputs of this node connected (model = Learn From Use output).",
        refine_need_clip: "No CLIP for the correction prompt - connect a CLIP to this node's clip input (leave the prompt empty to use the original prompt).",
        refine_sample_missing: "Original sample not found (expired or already deleted).",
        refine_mask_empty: "The mask is empty.",
        origin_manual: "manual",
        origin_no_workflow: "manual (no workflow info)",
        origin_no_latent: "manual (no latent input)",
        origin_no_sampler: "manual (sampler not found)",
        origin_traced: "taken from {ct} #{nid}",
        origin_traced_partial: "taken from {ct} #{nid}, {missing} use manual values",
        settings_line: "{sampler} / {scheduler} / {steps} steps / denoise {denoise} ({origin})",
        settings_prompt: " · correction prompt",
        err_cancel_trained: "Already used for training - cannot be cancelled",
        err_cancel_invalid: "This sample cannot be cancelled (earlier generation or correction pair)",
        err_mask_trained: "Already used for training - the mask cannot be changed",
        err_mask_invalid: "The mask of this sample cannot be changed (earlier generation or correction pair)",
        export_btn: "💾 Export LoRA",
        export_busy: "Exporting LoRA...",
        export_ok: "LoRA saved ({reused}rank {rank}, {modules} modules):\n{path}\nMove it to models/loras to use it with a LoRA loader.",
        export_reused: "already existed, ",
        export_fail: "LoRA export failed: {err}",
        err_export_empty: "Nothing to export: no trained LoRA with a non-zero strength yet.",
        err_export_format: "This LoRA snapshot has a format the export does not support.",
    },
    ko: {
        brush: "브러시",
        eraser_off: "지우개 off",
        eraser_on: "지우개 on",
        clear_all: "전체 지우기",
        done: "완료",
        cancel: "취소",
        placeholder: "생성하면 여기에 이미지가 표시됩니다",
        placeholder_inputs: "입력이 모두 연결되면 여기에 이미지가 표시됩니다",
        btn_mask: "🖌 마스크",
        btn_mask_set: "🖌 마스크 ✓",
        btn_refine: "🎨 수정 생성",
        refine_busy: "수정 생성 중…",
        refine_tip_nomask: "먼저 이미지를 클릭해 마스크를 칠하세요",
        refine_tip_saved: "이 샘플은 수정 쌍이 이미 저장되었습니다",
        refine_tip_done: "이미 제출된 샘플입니다",
        refine_tip_ready: "마스크 영역을 현재 모델로 다시 그립니다",
        veil_submitted: "✓ 제출됨 — 다음 생성 때 학습",
        veil_trained: "✓ 제출됨 — 학습에 사용됨",
        veil_pair: "✓ 수정 쌍 저장됨 — 원본은 👎로 처리",
        hint_mask: "🖌 클릭해서 영역 표시",
        btn_confirm: "✓ 이걸로 확정",
        btn_retry: "🔄 다시",
        btn_drop: "✕ 취소",
        btn_peek: "👁 원본",
        peek_tip: "누르고 있는 동안 원본을 보여 줍니다",
        prompt_ph: "수정 프롬프트 (선택) — 비우면 원래 프롬프트로 인페인트",
        prompt_tip: "마스크 영역을 다시 그릴 때만 쓰는 프롬프트입니다 (이 노드의 clip 입력 연결 필요).\n확정된 수정 쌍은 원래 프롬프트 기준으로 학습됩니다.",
        badge_original: "원본",
        badge_candidate: "수정 후보",
        badge_saved: "✓ 수정 쌍 저장됨",
        badge_submitted: "{icon} 제출됨 — 다음 생성 때 학습",
        rate_tip_new: "누르면 바로 제출됩니다. 마스크는 제출 뒤에도 (학습 전까지) 고칠 수 있습니다",
        rate_tip_cancel: "다시 누르면 제출 취소 (다음 생성에서 학습되기 전까지만)",
        rate_tip_none: "취소할 수 없습니다",
        status_line: "LoRA v{v} · 미학습 {untrained} · 👍{likes} 👎{dislikes} 🎨{pairs}",
        status_title: "세션 {session}\n저장 위치: {dir}\n피드백 총 {total}개\n👍 좋아요 · 👎 싫어요 · 🎨 교정 페어",
        status_fail: "상태 조회 실패: {err}",
        mask_saving: "마스크 저장 중…",
        mask_changed: "마스크 변경됨",
        mask_removed: "마스크 제거됨 (이미지 전체)",
        mask_fail: "마스크 변경 실패: {err}",
        cancelling: "취소 중…",
        cancelled: "제출 취소됨",
        cancel_fail: "취소 실패: {err}",
        submitting: "제출 중…",
        submit_fail: "제출 실패: {err}",
        refine_need_inputs: "수정 생성에는 이 노드의 {inputs} 입력 연결이 필요합니다 (model = Learn From Use 출력)",
        refine_need_clip_ui: "수정 프롬프트를 쓰려면 이 노드의 clip 입력에 CLIP을 연결하세요 (프롬프트를 비우면 원래 프롬프트로 생성)",
        refine_fail: "수정 생성 실패: {err}",
        refine_run_failed: "수정 생성 실패 — 실행 오류 또는 중단 (콘솔/서버 로그 확인)",
        confirm_fail: "확정 실패: {err}",
        pair_saved_msg: "✓ 수정 쌍 저장됨 (원본 = 👎 처리) — 다음 Queue에서 학습됩니다",
        report_link: "학습 보고서 ↗",
        report_link_title: "LoRA 학습 추이 그래프 (새 탭)",
        report_menu: "학습 보고서 열기",
        missing_inputs: "연결되지 않은 입력: {inputs} — 이번 실행은 샘플을 등록하지 않습니다.",
        refine_need_model_vae: "수정 생성에는 이 노드의 model·vae 입력 연결이 필요합니다 (model = Learn From Use 출력).",
        refine_need_clip: "수정 프롬프트용 CLIP이 없습니다 — 이 노드의 clip 입력에 CLIP을 연결하세요 (프롬프트를 비우면 원래 프롬프트로 생성).",
        refine_sample_missing: "원본 샘플을 찾을 수 없습니다 (만료되었거나 이미 삭제됨).",
        refine_mask_empty: "마스크가 비어 있습니다.",
        origin_manual: "직접 지정",
        origin_no_workflow: "직접 지정 (워크플로 정보 없음)",
        origin_no_latent: "직접 지정 (latent 입력 없음)",
        origin_no_sampler: "직접 지정 (샘플러를 찾지 못함)",
        origin_traced: "{ct} #{nid}에서 가져옴",
        origin_traced_partial: "{ct} #{nid}에서 가져옴, {missing}는 직접 지정값",
        settings_prompt: " · 수정 프롬프트",
        err_cancel_trained: "이미 학습에 사용되어 취소할 수 없습니다",
        err_cancel_invalid: "취소할 수 없는 샘플입니다 (이전 생성 또는 수정 쌍)",
        err_mask_trained: "이미 학습에 사용되어 마스크를 바꿀 수 없습니다",
        err_mask_invalid: "마스크를 바꿀 수 없는 샘플입니다 (이전 생성 또는 수정 쌍)",
        export_btn: "💾 LoRA 내보내기",
        export_busy: "LoRA 내보내는 중...",
        export_ok: "LoRA 저장됨 ({reused}rank {rank}, 모듈 {modules}개):\n{path}\nLoRA 로더에서 쓰려면 models/loras 폴더로 옮기세요.",
        export_reused: "이미 있던 파일, ",
        export_fail: "LoRA 내보내기 실패: {err}",
        err_export_empty: "내보낼 것이 없습니다: 강도가 0이 아닌 학습된 LoRA가 아직 없습니다.",
        err_export_format: "내보내기가 지원하지 않는 형식의 LoRA 스냅샷입니다.",
    },
};

// Read lazily (at render time): settings are loaded after extensions register.
function getLocale() {
    let loc = "";
    try { loc = app.extensionManager?.setting?.get?.("Comfy.Locale") || ""; } catch { /* not ready */ }
    if (!loc) { try { loc = app.ui?.settings?.getSettingValue?.("Comfy.Locale") || ""; } catch { /* not ready */ } }
    if (!loc) loc = navigator.language || "en";
    return String(loc).toLowerCase().startsWith("ko") ? "ko" : "en";
}

// current locale -> en -> key; {name} interpolation
function t(key, params) {
    let s = I18N[getLocale()]?.[key] ?? I18N.en[key] ?? key;
    if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => (params[k] != null ? String(params[k]) : m));
    return s;
}
const hasKey = (key) => typeof key === "string" && Object.prototype.hasOwnProperty.call(I18N.en, key);

// Error text from a server JSON body: localised by error_key when we know it, else the server's English text.
function srvErr(j, status) {
    if (j && hasKey(j.error_key)) return t(j.error_key, j.error_params);
    return (j && j.error) || status;
}

// Messages from node outputs: `texts` = English strings, `i18n` = parallel [{key, params}] (either may be missing).
function srvTexts(texts, i18n) {
    const n = Math.max((texts || []).length, (i18n || []).length);
    const out = [];
    for (let i = 0; i < n; i++) {
        const m = i18n?.[i];
        out.push(m && hasKey(m.key) ? t(m.key, m.params) : (texts?.[i] ?? ""));
    }
    return out.join("\n");
}

// "euler / simple / 8 steps / denoise 1 (taken from KSampler #3)"; falls back to the server's English string.
function settingsText(c) {
    const o = c.settings_i18n;
    if (!o || !hasKey("settings_line")) return c.settings || "";
    const origin = o.origin && hasKey(o.origin.key) ? t(o.origin.key, o.origin.params) : "";
    return t("settings_line", { sampler: o.sampler, scheduler: o.scheduler, steps: o.steps,
        denoise: Number(o.denoise.toPrecision(6)), origin }) + (o.with_prompt ? t("settings_prompt") : "");
}

// refine_settings combo values: Korean ones were stored in workflows saved by earlier versions.
const REFINE_FOLLOW = "follow sampler";
const REFINE_MANUAL = "manual";
const LEGACY_REFINE_VALUES = { "샘플러 따라가기": REFINE_FOLLOW, "직접 지정": REFINE_MANUAL };

// Stock types (MODEL, IMAGE, ...) get their colors from the frontend palette; our custom type needs its own
// entry, or its links and slot dots stay default grey.
function registerSessionColor() {
    const canvas = app.canvas;
    if (canvas?.default_connection_color_byType) canvas.default_connection_color_byType[SESSION_TYPE] = SESSION_COLOR;
    const LGC = canvas?.constructor;
    if (LGC?.link_type_colors) LGC.link_type_colors[SESSION_TYPE] = SESSION_COLOR;
}

// The frontend draws OPTIONAL inputs grey; ours are optional on purpose (an unconnected feedback node must not
// fail the whole workflow), so give every slot of our nodes its type color explicitly.
const LFU_CLASSES = new Set(["LearnFromUse", NODE_NAME]);
function typeColor(type) {
    const canvas = app.canvas;
    return canvas?.default_connection_color_byType?.[type] || canvas?.constructor?.link_type_colors?.[type] || null;
}
function colorizeSlots(node) {
    if (!LFU_CLASSES.has(node?.comfyClass)) return;
    registerSessionColor();
    for (const slot of [...(node.inputs || []), ...(node.outputs || [])]) {
        const c = typeColor(slot.type);
        if (c) { slot.color_on = c; slot.color_off = c; }
    }
    node.setDirtyCanvas?.(true, true);
}

function el(tag, props = {}, children = []) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
        if (k === "style") Object.assign(e.style, v);
        else if (k === "text") e.textContent = v;
        else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
        else e[k] = v;
    }
    for (const c of children) e.appendChild(c);
    return e;
}

// Explicitly styled button (ComfyUI's theme resets plain <button>s to bare text).
function btn(text, extra = {}) {
    const b = el("button", {
        text,
        style: {
            padding: "4px 10px", borderRadius: "6px", cursor: "pointer", font: "12px sans-serif",
            border: "1px solid rgba(160,160,160,0.6)", background: BTN_BG, color: "#eee",
            ...extra,
        },
    });
    b.addEventListener("mouseenter", () => { if (!b.disabled) b.style.filter = "brightness(1.25)"; });
    b.addEventListener("mouseleave", () => { b.style.filter = ""; });
    return b;
}

function setEnabled(b, on) {
    b.disabled = !on;
    b.style.opacity = on ? "1" : "0.45";
    b.style.cursor = on ? "pointer" : "default";
}

function imageUrl(img) {
    const p = new URLSearchParams({
        filename: img.filename,
        type: img.type || "temp",
        subfolder: img.subfolder || "",
        rand: String(Math.random()),
    });
    return api.apiURL("/view?" + p.toString());
}

// ---------------------------------------------------------------- mask modal
function openMaskModal(url, initialMask, onDone) {
    const overlay = el("div", {
        style: {
            position: "fixed", inset: "0", background: "rgba(0,0,0,0.85)", zIndex: 10000,
            display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "8px",
        },
    });
    const img = new Image();
    img.crossOrigin = "anonymous";
    const stage = el("div", { style: { position: "relative", lineHeight: 0 } });
    const mask = el("canvas", { style: { position: "absolute", left: 0, top: 0, width: "100%", height: "100%", opacity: 0.55, touchAction: "none", cursor: "crosshair" } });
    const bar = el("div", { style: { display: "flex", gap: "8px", alignItems: "center", color: "#eee", font: "13px sans-serif" } });
    let savedSize = 40;
    try {
        const v = parseInt(localStorage.getItem(BRUSH_KEY), 10);
        if (v >= 2 && v <= 200) savedSize = v;
    } catch { /* storage unavailable */ }
    const size = el("input", { type: "range", min: 2, max: 200, value: savedSize });
    const sizeLabel = el("span", { text: String(savedSize) });
    size.addEventListener("input", () => {
        sizeLabel.textContent = size.value;
        try { localStorage.setItem(BRUSH_KEY, size.value); } catch { /* storage unavailable */ }
    });
    let erasing = false;
    const eraseBtn = btn(t("eraser_off"));
    eraseBtn.addEventListener("click", () => {
        erasing = !erasing;
        eraseBtn.textContent = erasing ? t("eraser_on") : t("eraser_off");
        eraseBtn.style.background = erasing ? C_MASK : BTN_BG;
    });
    const clearBtn = btn(t("clear_all"));
    clearBtn.addEventListener("click", () => ctx && ctx.clearRect(0, 0, mask.width, mask.height));
    const doneBtn = btn(t("done"), { background: C_PRIMARY, border: "1px solid #5b8fe6", fontWeight: "bold" });
    const cancelBtn = btn(t("cancel"));
    cancelBtn.addEventListener("click", () => overlay.remove());
    bar.append(el("span", { text: t("brush") }), size, sizeLabel, eraseBtn, clearBtn, doneBtn, cancelBtn);
    stage.append(img, mask);
    overlay.append(stage, bar);
    document.body.appendChild(overlay);

    let ctx = null;
    img.onload = () => {
        mask.width = img.naturalWidth;     // mask PNG has exactly the image size
        mask.height = img.naturalHeight;
        ctx = mask.getContext("2d");
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        const maxW = window.innerWidth * 0.9, maxH = window.innerHeight * 0.8;
        const k = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
        img.style.width = img.naturalWidth * k + "px";
        img.style.height = img.naturalHeight * k + "px";
        stage.style.width = img.style.width;
        stage.style.height = img.style.height;
        if (initialMask) {
            const prev = new Image();
            prev.onload = () => ctx.drawImage(prev, 0, 0);
            prev.src = initialMask;
        }
    };
    img.src = url;

    let drawing = false, last = null;
    const pos = (ev) => {
        const r = mask.getBoundingClientRect();
        return { x: (ev.clientX - r.left) * (mask.width / r.width), y: (ev.clientY - r.top) * (mask.height / r.height) };
    };
    const brushPx = () => Number(size.value) * (mask.width / mask.getBoundingClientRect().width);
    const stroke = (a, b) => {
        ctx.globalCompositeOperation = erasing ? "destination-out" : "source-over";
        ctx.strokeStyle = "rgba(255,0,0,1)";
        ctx.lineWidth = brushPx();
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
    };
    mask.addEventListener("pointerdown", (ev) => {
        if (!ctx) return;
        drawing = true;
        mask.setPointerCapture(ev.pointerId);
        last = pos(ev);
        stroke(last, { x: last.x + 0.01, y: last.y });
    });
    mask.addEventListener("pointermove", (ev) => {
        if (!drawing) return;
        const p = pos(ev);
        stroke(last, p);
        last = p;
    });
    const end = () => { drawing = false; };
    mask.addEventListener("pointerup", end);
    mask.addEventListener("pointercancel", end);

    doneBtn.addEventListener("click", () => {
        if (!ctx) return;
        const data = ctx.getImageData(0, 0, mask.width, mask.height).data;
        let any = false;
        for (let i = 3; i < data.length; i += 4) { if (data[i] > 0) { any = true; break; } }
        onDone(any ? mask.toDataURL("image/png") : null);
        overlay.remove();
    });
}

// ---------------------------------------------------------------- node panel
// Layout like ComfyUI's Save/Preview image: the panel fills whatever height the node has; the images scale
// down to fit (object-fit: contain) and the node can be shrunk freely down to the controls' minimum.
const PANEL_MIN_HEIGHT = 230;
const CARD_STYLE = { display: "flex", flexDirection: "column", gap: "6px", padding: "6px", minHeight: "0", border: "1px solid rgba(128,128,128,0.4)", borderRadius: "6px", overflow: "hidden" };
const FILL_IMG = { position: "absolute", inset: "0", width: "100%", height: "100%", objectFit: "contain", display: "block" };
const BADGE = { position: "absolute", left: "6px", top: "6px", padding: "2px 6px", borderRadius: "4px", background: "rgba(0,0,0,0.65)", color: "#eee", font: "11px sans-serif", lineHeight: "1.4", pointerEvents: "none", maxWidth: "calc(100% - 12px)" };

function ensurePanel(node) {
    if (node._lfu) return node._lfu;
    const root = el("div", { style: { display: "flex", flexDirection: "column", gap: "8px", padding: "4px", boxSizing: "border-box", width: "100%", height: "100%", overflow: "hidden", font: "12px sans-serif", color: "var(--input-text, #ddd)" } });
    const grid = el("div", { style: { flex: "1 1 0", minHeight: "0", display: "grid", gridTemplateColumns: "1fr", gridAutoRows: "minmax(0, 1fr)", gap: "10px" } });
    // no separate submit buttons: Like / Dislike submit immediately
    const statusLine = el("div", { style: { flex: "1 1 auto", minWidth: "0", opacity: 0.8, whiteSpace: "pre-wrap" }, text: "" });
    // training report page (lfu/report.html); api.apiURL keeps whatever host/port this ComfyUI runs on
    const reportLink = el("a", { href: reportURL(""), target: "_blank", rel: "noopener", text: t("report_link"),
        title: t("report_link_title"),
        style: { flex: "none", color: "inherit", opacity: 0.8, textDecoration: "underline", whiteSpace: "nowrap" } });
    const footer = el("div", { style: { flex: "none", display: "flex", gap: "10px", alignItems: "flex-start" } },
        [statusLine, reportLink]);
    root.append(grid, footer);

    // no computeSize override: the frontend then gives the DOM widget all remaining node height
    const widget = node.addDOMWidget("lfu_panel", "lfu_panel", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => PANEL_MIN_HEIGHT,
    });

    const state = { samples: [], images: [], items: new Map(), grid, statusLine, reportLink, root, widget, session: "" };
    node._lfu = state;
    return state;
}

// Dislike in sft (the default): stored with its mask and trained into a separate dislike LoRA (plain sft loss) that
// is subtracted at generation (dislike_strength). Training them into the main LoRA damaged the image or got in the
// way of the likes (2026-12 tests); the kto loss mode still trains them in the main LoRA.
const SHOW_DISLIKE = true;
const LIKE_RADIUS = SHOW_DISLIKE ? "6px 0 0 6px" : "6px";

// Empty card shown before the first execution so the controls are discoverable.
function renderPlaceholder(node, state, text) {
    state.samples = [];
    state.images = [];
    state.items.clear();
    state.grid.style.gridTemplateColumns = "1fr";
    const box = el("div", {
        text: text || t("placeholder"),
        style: { flex: "1 1 0", minHeight: "40px", display: "flex", alignItems: "center", justifyContent: "center", border: "1px dashed rgba(160,160,160,0.5)", borderRadius: "4px", opacity: 0.7, lineHeight: "1.4", textAlign: "center", padding: "0 8px" },
    });
    const likeBtn = btn(t("btn_like"), { borderRadius: LIKE_RADIUS, ...(SHOW_DISLIKE ? { borderRight: "none" } : {}) });
    const dislikeBtn = btn(t("btn_dislike"), { borderRadius: "0 6px 6px 0", ...(SHOW_DISLIKE ? {} : { display: "none" }) });
    const maskBtn = btn(t("btn_mask"));
    const refineBtn = btn(t("btn_refine"));
    refineBtn.title = t("refine_tip_nomask");
    for (const b of [likeBtn, dislikeBtn, maskBtn, refineBtn]) setEnabled(b, false);
    const row = el("div", { style: { flex: "none", display: "flex", gap: "6px", alignItems: "center", justifyContent: "space-between" } },
        [el("div", { style: { display: "flex" } }, [likeBtn, dislikeBtn]), el("div", { style: { display: "flex", gap: "6px" } }, [maskBtn, refineBtn])]);
    state.grid.replaceChildren(el("div", { style: CARD_STYLE }, [box, row]));
}

function renderSamples(node, state) {
    state.grid.replaceChildren();
    state.items.clear();
    state.grid.style.gridTemplateColumns = state.samples.length > 1 ? "1fr 1fr" : "1fr";

    state.samples.forEach((s, i) => {
        const img = state.images[i];
        const url = img ? imageUrl(img) : null;
        const item = {
            sample: s, url, label: null, mask: null, reason: "", done: false, node,
            refine: { busy: false, candidate: null, saved: false, peek: false },
        };
        state.items.set(s.sample_id, item);

        // image stage (fills the card): original, mask overlay, inpaint candidate on top, veil, badges.
        // Click = edit mask (not while a candidate is shown).
        const pic = el("img", { src: url || "", style: { ...FILL_IMG } });
        const maskOver = el("img", { style: { ...FILL_IMG, opacity: "0.45", pointerEvents: "none", display: "none" } });
        const candOver = el("img", { style: { ...FILL_IMG, pointerEvents: "none", display: "none" } });
        const veil = el("div", { text: t("veil_submitted"), style: { position: "absolute", inset: "0", display: "none", alignItems: "center", justifyContent: "center", background: "rgba(0,0,0,0.55)", color: "#fff", font: "bold 13px sans-serif", pointerEvents: "none" } });
        const badge = el("div", { style: { ...BADGE, display: "none" } });
        const hint = el("div", { text: t("hint_mask"), style: { position: "absolute", left: "6px", bottom: "6px", padding: "2px 6px", borderRadius: "4px", background: "rgba(0,0,0,0.55)", color: "#eee", font: "11px sans-serif", pointerEvents: "none", opacity: "0", transition: "opacity 0.15s" } });
        const stage = el("div", { style: { position: "relative", flex: "1 1 0", minHeight: "40px", borderRadius: "4px", overflow: "hidden", cursor: url ? "crosshair" : "default" } }, [pic, maskOver, candOver, veil, badge, hint]);
        const candidateShown = () => !!item.refine.candidate && !item.refine.saved;
        stage.addEventListener("mouseenter", () => { if (item.editable && url && !candidateShown()) hint.style.opacity = "1"; });
        stage.addEventListener("mouseleave", () => { hint.style.opacity = "0"; });

        // normal row: like / dislike toggle + mask + refine
        const likeBtn = btn(t("btn_like"), { borderRadius: LIKE_RADIUS, ...(SHOW_DISLIKE ? { borderRight: "none" } : {}) });
        const dislikeBtn = btn(t("btn_dislike"), { borderRadius: "0 6px 6px 0", ...(SHOW_DISLIKE ? {} : { display: "none" }) });
        const seg = el("div", { style: { display: "flex" } }, [likeBtn, dislikeBtn]);
        const maskBtn = btn(t("btn_mask"));
        const refineBtn = btn(t("btn_refine"));
        const row = el("div", { style: { flex: "none", display: "flex", gap: "6px", alignItems: "center", justifyContent: "space-between" } },
            [seg, el("div", { style: { display: "flex", gap: "6px" } }, [maskBtn, refineBtn])]);

        // candidate row (D4): replaces the normal row while an inpaint candidate covers the image.
        // Like/Dislike always rate the ORIGINAL, so they are not offered while the candidate is on screen.
        const confirmBtn = btn(t("btn_confirm"), { background: C_LIKE, border: "1px solid #5fae63", fontWeight: "bold" });
        const retryBtn = btn(t("btn_retry"));
        const dropBtn = btn(t("btn_drop"));
        const peekBtn = btn(t("btn_peek"));
        peekBtn.title = t("peek_tip");
        const candRow = el("div", { style: { flex: "none", display: "none", gap: "6px", alignItems: "center", justifyContent: "space-between" } },
            [peekBtn, el("div", { style: { display: "flex", gap: "6px" } }, [confirmBtn, retryBtn, dropBtn])]);

        // D4: optional inpaint-only prompt (sampling only - the confirmed pair is still learned under the original prompt)
        const refinePrompt = el("textarea", {
            placeholder: t("prompt_ph"),
            title: t("prompt_tip"),
            rows: 1,
            style: { flex: "none", width: "100%", boxSizing: "border-box", resize: "none", font: "12px sans-serif", display: "none" },
        });
        refinePrompt.value = item.refine.prompt || "";
        refinePrompt.addEventListener("input", () => { item.refine.prompt = refinePrompt.value; });
        refinePrompt.addEventListener("focus", () => { if (refinePrompt.rows < 2) refinePrompt.rows = 2; });
        refinePrompt.addEventListener("blur", () => { if (!refinePrompt.value) refinePrompt.rows = 1; });
        const msg = el("div", { style: { flex: "none", opacity: 0.8, minHeight: "0" } });

        const paint = () => {
            const r = item.refine;
            const cand = candidateShown();
            likeBtn.style.background = item.label === "like" ? C_LIKE : BTN_BG;
            dislikeBtn.style.background = item.label === "dislike" ? C_DISLIKE : BTN_BG;
            maskBtn.style.background = item.mask ? C_MASK : BTN_BG;
            maskBtn.textContent = item.mask ? t("btn_mask_set") : t("btn_mask");
            if (item.mask) maskOver.src = item.mask; else maskOver.removeAttribute("src");
            maskOver.style.display = item.mask && !cand ? "block" : "none";
            if (cand && candOver.dataset.src !== r.candidate.url) { candOver.dataset.src = r.candidate.url; candOver.src = r.candidate.url; }
            candOver.style.display = cand && !r.peek ? "block" : "none";
            if (cand) {
                const st = settingsText(r.candidate);
                badge.textContent = r.peek ? t("badge_original") : t("badge_candidate") + (st ? " - " + st : "");
                badge.style.display = "block";
            } else if (r.busy) {
                badge.textContent = t("refine_busy");
                badge.style.display = "block";
            } else if (r.error) {
                badge.textContent = "⚠ " + r.error;
                badge.style.display = "block";
            } else if (r.saved) {
                badge.textContent = t("badge_saved");
                badge.style.display = "block";
            } else if (item.done && !item.locked) {
                badge.textContent = t("badge_submitted", { icon: item.label === "like" ? "✓ 👍" : "✓ 👎" });
                badge.style.display = "block";
            } else {
                badge.style.display = "none";
            }
            // submitted: only the chosen button stays active (press again = cancel, until it is trained) and the
            // mask stays editable (label and mask are independent); a pair-confirmed card or one the server
            // refused to cancel is fully locked (veil)
            const cancellable = item.done && !r.saved && !item.locked;
            const editable = !item.done || cancellable;
            veil.style.display = item.done && !cancellable && !cand ? "flex" : "none";
            veil.textContent = r.saved ? t("veil_pair") : t("veil_trained");
            row.style.display = cand ? "none" : "flex";
            candRow.style.display = cand ? "flex" : "none";
            const idle = !r.busy && !item.submitting;
            setEnabled(likeBtn, idle && (!item.done || (cancellable && item.label === "like")));
            setEnabled(dislikeBtn, idle && (!item.done || (cancellable && item.label === "dislike")));
            setEnabled(maskBtn, idle && editable);
            const rateTip = !item.done ? t("rate_tip_new") : cancellable ? t("rate_tip_cancel") : t("rate_tip_none");
            likeBtn.title = rateTip;
            dislikeBtn.title = rateTip;
            stage.style.cursor = editable && url && !cand ? "crosshair" : "default";
            item.editable = editable;
            // already submitted as Like/Dislike -> no refine either (same double-teaching, the other way round)
            setEnabled(refineBtn, !!item.mask && !r.busy && !r.saved && !item.done);
            refineBtn.title = r.saved ? t("refine_tip_saved")
                : item.done ? t("refine_tip_done")
                : item.mask ? t("refine_tip_ready") : t("refine_tip_nomask");
            refineBtn.textContent = r.busy ? t("refine_busy") : t("btn_refine");
            for (const b of [confirmBtn, retryBtn, dropBtn, peekBtn]) setEnabled(b, !r.busy);
            refinePrompt.style.display = item.mask && !r.saved && !item.done ? "block" : "none";
            refinePrompt.disabled = r.busy;
        };
        item.paint = paint;
        item.ui = { msg };

        const editMask = () => {
            if (!url || !item.editable || item.submitting || candidateShown() || item.refine.busy) return;
            openMaskModal(url, item.mask, (m) => {
                if (item.done) updateMask(state, item, m);   // submitted: change the stored mask only
                else { item.mask = m; paint(); }
            });
        };
        stage.addEventListener("click", editMask);
        maskBtn.addEventListener("click", editMask);
        likeBtn.addEventListener("click", () => submitOne(state, item, "like"));
        dislikeBtn.addEventListener("click", () => submitOne(state, item, "dislike"));
        refineBtn.addEventListener("click", () => requestRefine(item));
        retryBtn.addEventListener("click", () => requestRefine(item));
        dropBtn.addEventListener("click", () => { item.refine.candidate = null; msg.textContent = ""; paint(); });
        confirmBtn.addEventListener("click", () => confirmRefine(item));
        const peek = (on) => { if (item.refine.peek !== on) { item.refine.peek = on; paint(); } };
        peekBtn.addEventListener("pointerdown", () => peek(true));
        for (const ev of ["pointerup", "pointerleave", "pointercancel"]) peekBtn.addEventListener(ev, () => peek(false));

        state.grid.appendChild(el("div", { style: CARD_STYLE }, [stage, row, candRow, refinePrompt, msg]));
        paint();
    });
    state.statusLine.textContent = "";
    resizeNode(node);
}

function reportURL(session) {
    return api.apiURL("/learn_from_use/report" + (session ? "?session=" + encodeURIComponent(session) : ""));
}

async function refreshStatus(state, sessionName) {
    state.session = sessionName || "";
    state.reportLink.href = reportURL(state.session);
    try {
        const r = await api.fetchApi("/learn_from_use/status?session=" + encodeURIComponent(sessionName));
        const j = await r.json();
        if (!r.ok) throw new Error(srvErr(j, r.status));
        state.statusLine.textContent =
            t("status_line", { v: j.lora_version, untrained: j.feedback_untrained, likes: j.likes, dislikes: j.dislikes, pairs: j.pairs ?? 0 });
        state.statusLine.title = t("status_title", { session: j.session, dir: j.dir, total: j.feedback_total });
    } catch (e) {
        state.statusLine.textContent = t("status_fail", { err: e });
    }
}

// Submitted card: change only the stored mask (label kept). null mask = whole image.
async function updateMask(state, item, mask) {
    const prev = item.mask;
    item.submitting = true;
    item.mask = mask;
    item.ui.msg.textContent = t("mask_saving");
    item.paint();
    try {
        const body = { session: item.sample.session, sample_id: item.sample.sample_id };
        if (mask) body.mask_png_base64 = mask.split(",")[1];
        const r = await api.fetchApi("/learn_from_use/feedback_mask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        const j = await r.json();
        if (!r.ok) {
            if (r.status === 409) item.locked = true;
            throw new Error(srvErr(j, r.status));
        }
        item.ui.msg.textContent = mask ? t("mask_changed") : t("mask_removed");
    } catch (e) {
        item.mask = prev;
        item.ui.msg.textContent = t("mask_fail", { err: e.message || e });
    }
    item.submitting = false;
    item.paint();
}

// Pressing the chosen button again on a submitted card = cancel (server refuses once it has been trained).
async function cancelOne(state, item) {
    item.submitting = true;
    item.ui.msg.textContent = t("cancelling");
    item.paint();
    try {
        const r = await api.fetchApi("/learn_from_use/feedback_cancel", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session: item.sample.session, sample_id: item.sample.sample_id }),
        });
        const j = await r.json();
        if (!r.ok) {
            item.locked = true;     // trained already / not cancellable: stop offering it
            throw new Error(srvErr(j, r.status));
        }
        item.done = false;
        item.label = null;
        item.ui.msg.textContent = t("cancelled");
    } catch (e) {
        item.ui.msg.textContent = t("cancel_fail", { err: e.message || e });
    }
    item.submitting = false;
    item.paint();
    await refreshStatus(state, item.sample.session);
}

// Like / Dislike = submit right away (the mask painted so far goes with it); the card locks afterwards.
async function submitOne(state, item, label) {
    if (item.submitting || item.refine.busy) return;
    if (item.done) {
        if (item.label === label && !item.refine.saved && !item.locked) await cancelOne(state, item);
        return;
    }
    item.submitting = true;
    item.label = label;
    item.ui.msg.textContent = t("submitting");
    item.paint();
    const body = { session: item.sample.session, sample_id: item.sample.sample_id, label };
    if (item.mask) body.mask_png_base64 = item.mask.split(",")[1];
    try {
        const r = await api.fetchApi("/learn_from_use/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        const j = await r.json();
        if (!r.ok) throw new Error(srvErr(j, r.status));
        item.done = true;
        item.ui.msg.textContent = "";
    } catch (e) {
        item.label = null;          // not stored: allow another try
        item.ui.msg.textContent = t("submit_fail", { err: e });
    }
    item.submitting = false;
    item.paint();
    await refreshStatus(state, item.sample.session);
}

// ---------------------------------------------------------------- D4: inpaint correction pairs
// refine_settings = "follow sampler" -> the manual refine_steps/sampler/scheduler widgets are not used: hide them.
// (Hidden, not disabled: the frontend draws disabled number and combo widgets differently - a disabled number
// still showed a bright value. Hidden widgets keep serializing their values, so "manual" restores them.)
const REFINE_MANUAL_WIDGETS = ["refine_steps", "refine_sampler", "refine_scheduler"];

function syncRefineWidgets(node) {
    const mode = node.widgets?.find((w) => w.name === "refine_settings");
    if (!mode) return;
    // workflows saved before the combo values were renamed hold the Korean ones: rewrite first
    if (Object.prototype.hasOwnProperty.call(LEGACY_REFINE_VALUES, mode.value)) mode.value = LEGACY_REFINE_VALUES[mode.value];
    const follow = mode.value !== REFINE_MANUAL;
    for (const name of REFINE_MANUAL_WIDGETS) {
        const w = node.widgets.find((x) => x.name === name);
        if (!w) continue;
        w.hidden = follow;
        if (w.disabled) w.disabled = false;           // undo the earlier greyed-out style on old workflows
        if (w.options?.disabled) w.options.disabled = false;
        if (w.label?.endsWith("(샘플러 따라감)")) w.label = undefined;   // label set by an old version
    }
    resizeNode(node);
}

function hookRefineWidgets(node) {
    const mode = node.widgets?.find((w) => w.name === "refine_settings");
    if (!mode || mode._lfuHooked) return;
    mode._lfuHooked = true;
    const cb = mode.callback;
    mode.callback = function () {
        const r = cb?.apply(this, arguments);
        syncRefineWidgets(node);
        return r;
    };
    syncRefineWidgets(node);
}

function resizeNode(node) {
    requestAnimationFrame(() => {
        // only enforce the minimum (like Preview Image: the node never auto-grows; images scale to fit)
        const sz = node.computeSize();
        const w = Math.max(node.size[0], PANEL_MIN_WIDTH);
        const h = Math.max(node.size[1], sz[1]);
        if (w !== node.size[0] || h !== node.size[1]) node.setSize([w, h]);
        // DOM widgets are only re-positioned on a canvas redraw -> force one (otherwise it waits for a mouse move)
        node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
        app.canvas?.setDirty?.(true, true);
    });
}

function allItems() {
    const out = [];
    for (const n of app.graph?._nodes || []) {
        if (n._lfu) for (const it of n._lfu.items.values()) out.push(it);
    }
    return out;
}

function unlinkedInputs(node, names) {
    return names.filter((nm) => {
        const inp = (node.inputs || []).find((i) => i.name === nm);
        return !inp || inp.link == null;
    });
}

async function requestRefine(item) {
    const r = item.refine;
    if (!item.mask || r.busy) return;
    // the feedback node itself is the partial-execution target (its refine branch runs, cards stay as they are)
    const refNode = item.node;
    const missing = unlinkedInputs(refNode, ["model", "vae"]);
    if (missing.length) {
        showRefineError(item, t("refine_need_inputs", { inputs: missing.join("·") }));
        return;
    }
    const text = (r.prompt || "").trim();
    // refine prompt needs an explicitly wired CLIP (no auto-detection: prompt enhancers / several text
    // encoders make "the" upstream CLIP ambiguous) -> just tell the user
    if (text && unlinkedInputs(refNode, ["clip"]).length) {
        showRefineError(item, t("refine_need_clip_ui"));
        return;
    }
    r.busy = true;
    r.candidate = null;
    r.error = "";
    item.ui.msg.textContent = t("refine_busy");
    item.paint();
    try {
        const seed = Math.floor(Math.random() * 2147483647);
        // partial execution of this feedback node only. The refine branch reads the stored sample, so the
        // images/latent/positive links are dropped: otherwise the generating KSampler + VAE decode run again
        // whenever they are not cached (e.g. the LoRA was retrained after a submit) -> a second progress bar.
        const p = await app.graphToPrompt();
        const me = p.output[String(refNode.id)];
        const latLink = me?.inputs?.latent;
        const traceFrom = Array.isArray(latLink) ? String(latLink[0]) : null;   // for "follow sampler"
        if (me?.inputs) for (const k of ["images", "latent", "positive"]) delete me.inputs[k];
        let res = await api.fetchApi("/learn_from_use/refine_request", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session: item.sample.session,
                sample_id: item.sample.sample_id,
                mask_png_base64: item.mask.split(",")[1],
                seed,
                prompt: text,
                trace_from: traceFrom,
                tagged: true,
            }),
        });
        let j = await res.json();
        if (!res.ok) throw new Error(srvErr(j, res.status));
        res = await api.fetchApi("/prompt", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                client_id: api.clientId,
                prompt: p.output,
                partial_execution_targets: [String(refNode.id)],
                // the tag lets only this run take the request (nodes.py REFINE_TAG)
                extra_data: { extra_pnginfo: { workflow: p.workflow, lfu_refine_request: j.request_version } },
            }),
        });
        if (!res.ok) {
            j = await res.json().catch(() => ({}));
            throw new Error(j.error?.message || j.error || res.status);
        }
    } catch (e) {
        r.busy = false;
        showRefineError(item, t("refine_fail", { err: e?.message || e }));
    }
}

// errors used to go only to the small line under the card (easy to miss): also put them on the image badge
function showRefineError(item, text) {
    item.refine.error = text;
    item.ui.msg.textContent = text;
    item.paint();
}


async function confirmRefine(item) {
    const r = item.refine;
    if (!r.candidate || r.busy) return;
    r.busy = true;
    item.paint();
    try {
        const res = await api.fetchApi("/learn_from_use/refine_confirm", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session: item.sample.session, candidate_id: r.candidate.candidate_id }),
        });
        const j = await res.json();
        if (!res.ok) throw new Error(srvErr(j, res.status));
        r.saved = true;
        r.candidate = null;
        // the confirmed pair already says "original is worse here": show the original as Dislike and lock the
        // card (done -> not submittable again) so the same flaw cannot be taught twice (pair + separate Dislike)
        item.label = "dislike";
        item.done = true;
        item.ui.msg.textContent = t("pair_saved_msg");
    } catch (e) {
        item.ui.msg.textContent = t("confirm_fail", { err: e });
    }
    r.busy = false;
    item.paint();
    resizeNode(item.node);
}

function onRefineExecuted(ev) {
    const out = ev?.detail?.output;
    if (!out) return;
    const cands = out.lfu_refine;
    if (cands && cands.length) {
        for (const c of cands) {
            const item = allItems().find((it) => it.sample.sample_id === c.sample_id);
            // only a card that is waiting for a refine accepts it: ComfyUI may re-send a cached node's old
            // ui output on later runs, which would resurrect an already confirmed/cancelled candidate
            if (!item || !item.refine.busy) continue;
            item.refine.busy = false;
            item.refine.saved = false;
            item.refine.candidate = { ...c, url: imageUrl(c) };
            item.refine.error = "";
            item.ui.msg.textContent = "";
            item.paint();
            resizeNode(item.node);
        }
        return;
    }
    const note = out.lfu_refine_message;
    if (note && note.length) {
        const item = allItems().find((it) => it.refine.busy);
        if (item) {
            item.refine.busy = false;
            showRefineError(item, srvTexts(note, out.lfu_refine_message_i18n));
        }
    }
}

function onRefineFailed() {
    for (const item of allItems()) {
        if (item.refine.busy && !item.refine.candidate) {
            item.refine.busy = false;
            item.ui.msg.textContent = t("refine_run_failed");
            item.paint();
        }
    }
}

// ---------------------------------------------------------------- Export LoRA button (main node)
function notify(node, severity, text) {
    const toast = app.extensionManager?.toast;
    if (toast?.add) {
        toast.add({ severity, summary: "Learn From Use", detail: text, life: severity === "error" ? 12000 : 15000 });
    } else {
        console.log("[LFU]", text);
        const w = node.widgets?.find((x) => x.name === "lfu_export");
        if (w) { const old = w.label; w.label = text.split("\n")[0]; node.setDirtyCanvas?.(true, true);
            setTimeout(() => { w.label = old; node.setDirtyCanvas?.(true, true); }, 8000); }
    }
}

async function exportLora(node) {
    const val = (name, dflt) => node.widgets?.find((w) => w.name === name)?.value ?? dflt;
    notify(node, "info", t("export_busy"));
    try {
        const r = await api.fetchApi("/learn_from_use/export_lora", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session: val("session", "default"), storage_dir: val("storage_dir", ""),
                strength: val("strength", 1), dislike_strength: val("dislike_strength", 1),
                loss_mode: val("loss_mode", "sft"),
            }),
        });
        const j = await r.json();
        if (!r.ok) throw new Error(srvErr(j, r.status));
        notify(node, "success", t("export_ok", { reused: j.reused ? t("export_reused") : "", rank: j.rank,
            modules: j.modules, path: j.path }));
    } catch (e) {
        notify(node, "error", t("export_fail", { err: e.message || e }));
    }
}

// The button is added last and marked non-serializable: saved workflows store widget values by position, a
// serialized button would add an entry and shift/disturb the values of the widgets after it. Both the widget's own
// `serialize` flag and `options.serialize` are set (different frontend versions read one or the other).
function addExportButton(node) {
    if (node.widgets?.some((w) => w.name === "lfu_export")) return;
    const w = node.addWidget("button", t("export_btn"), null, () => exportLora(node), { serialize: false });
    w.name = "lfu_export";
    w.label = t("export_btn");
    w.serialize = false;
    w.options = { ...(w.options || {}), serialize: false };
}

app.registerExtension({
    name: "learn_from_use.export",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "LearnFromUse") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            addExportButton(this);
            return r;
        };
    },
});

app.registerExtension({
    name: "learn_from_use.feedback",
    setup() {
        registerSessionColor();
        api.addEventListener("executed", onRefineExecuted);
        api.addEventListener("execution_error", onRefineFailed);
        api.addEventListener("execution_interrupted", onRefineFailed);
    },
    // the palette may be (re)applied after setup (load, theme switch) -> re-add our entry, idempotent
    nodeCreated(node) { registerSessionColor(); colorizeSlots(node); },
    loadedGraphNode(node) { colorizeSlots(node); },      // saved workflows rebuild slots from JSON
    afterConfigureGraph() {
        registerSessionColor();
        for (const node of app.graph?._nodes || []) colorizeSlots(node);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const note = message?.lfu_message;
            if (note && note.length) {
                const state = ensurePanel(this);
                renderPlaceholder(this, state, t("placeholder_inputs"));
                state.statusLine.textContent = srvTexts(note, message.lfu_message_i18n);
                return;
            }
            const samples = message?.lfu_samples;
            if (!samples || !samples.length) return;
            const state = ensurePanel(this);
            state.samples = samples;
            state.images = message.lfu_images || message.images || [];
            renderSamples(this, state);
            refreshStatus(state, samples[0].session);
        };

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            const state = ensurePanel(this);
            renderPlaceholder(this, state);
            const sz = this.computeSize();
            // initial size big enough to see an image; afterwards the user resizes freely
            this.setSize([Math.max(this.size[0], PANEL_MIN_WIDTH), Math.max(this.size[1], sz[1], 640)]);
            hookRefineWidgets(this);
            return r;
        };

        const getExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_canvas, options) {
            const r = getExtraMenuOptions?.apply(this, arguments);
            const sess = this._lfu?.session || "";
            options.push({ content: t("report_menu"), callback: () => window.open(reportURL(sess), "_blank", "noopener") });
            return r;
        };

        // loading a saved workflow sets widget values after creation -> migrate legacy values, re-apply the hidden state
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            hookRefineWidgets(this);
            syncRefineWidgets(this);
            return r;
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            onRemoved?.apply(this, arguments);
            this._lfu = null;
        };
    },
});
