"""ReviewerBrain local research workbench.

Run with ``streamlit run ui/app.py``. The UI calls only the configured local
llama.cpp server; research modes and prompt construction live in the shared
inference pipeline.
"""
import sys
import hashlib
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402
import streamlit as st  # noqa: E402

from reviewerbrain.inference import adapters  # noqa: E402
from reviewerbrain.inference import backends, llama_cpp_client  # noqa: E402
from reviewerbrain.inference import pipeline as pipe  # noqa: E402

SERVER_URL = llama_cpp_client.DEFAULT_ENDPOINT
MODEL_NAME = "qwen2.5-coder-7b"
MODEL_LABEL = "Qwen2.5-Coder-7B"
REVIEWERS = ("thockin", "ezyang")
REVIEWER_INFO = {
    "thockin": ("Tim Hockin", "kubernetes/kubernetes"),
    "ezyang": ("Edward Yang", "pytorch/pytorch"),
}
MODE_INFO = {
    "base": ("Base model", "General code-review baseline", "◈"),
    "base_rag": ("Base + RAG", "Retrieves relevant historical reviews", "⌕"),
    "lora": ("Reviewer-tuned", "Uses the selected reviewer's adapter", "⟡"),
    "lora_rag": ("Tuned + RAG", "Reviewer tuning with retrieval", "✳"),
}
DIFF_MAX_CHARS = 6000
DESC_MAX_CHARS = 1000

st.set_page_config(page_title="ReviewerBrain", page_icon="RB", layout="wide")
st.markdown("""
<style>
:root { color-scheme:dark; --bg:#090b12; --surface:#111522; --surface-2:#151a29; --line:#242b3b; --violet:#8b5cf6; --cyan:#22d3ee; --text:#f1f3fa; --muted:#929bb0; }
html, body, [class*="css"] { color:var(--text); font-family:Inter, ui-sans-serif, system-ui, sans-serif; }
.stApp { background:radial-gradient(ellipse at 74% -12%, #44247a35 0, transparent 36%), radial-gradient(ellipse at 8% 55%, #123b4d20 0, transparent 32%), var(--bg); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#0d1019; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.25rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.65rem; }
.brand { display:flex; align-items:center; gap:10px; font-size:1.05rem; font-weight:750; letter-spacing:-.035em; padding:.1rem 0 1.1rem; }
.brand-mark { width:31px;height:31px;display:inline-grid;place-items:center;border-radius:9px;color:white;background:linear-gradient(140deg,var(--violet),#6157df 55%,var(--cyan));box-shadow:0 4px 18px #8b5cf64a; }
.reviewer-mark { display:inline-grid;place-items:center;width:26px;height:26px;margin-right:7px;border-radius:8px;background:#24213a;color:#c4b5fd;font-size:.68rem;font-weight:750; }
.eyebrow { color:#a78bfa; font-size:.68rem; font-weight:750; letter-spacing:.14em; text-transform:uppercase; }
.page-title { font-size:1.8rem; line-height:1.15; letter-spacing:-.055em; font-weight:760; margin:.2rem 0 .35rem; }
.subtitle,.section-note { color:var(--muted); font-size:.86rem; }
.section-heading { font-size:1.03rem; font-weight:700; letter-spacing:-.02em; }
.status { display:inline-flex; align-items:center; gap:7px; color:#c1c8d7; font-size:.78rem; }
.dot { width:8px;height:8px;border-radius:50%;background:#748096;display:inline-block; }
.dot.ok { background:#34d399; box-shadow:0 0 0 3px #34d39920; }
.dot.bad { background:#fb7185; }
.panel { border:1px solid var(--line); border-radius:14px; background:linear-gradient(155deg,#141827,#10131e 70%); padding:1rem 1.15rem; box-shadow:0 14px 40px #0003; }
div.stButton > button { border:1px solid var(--line); border-radius:9px; background:#121624; color:#e8eaf2; min-height:2.55rem; transition:all .16s ease; }
div.stButton > button:hover { border-color:#7651cc; color:white; background:#1a1d2e; }
div.stButton > button:focus-visible { outline:2px solid var(--cyan); outline-offset:2px; }
div.stButton > button[kind="primary"] { background:linear-gradient(100deg,#7c3aed,#6d5dfc 70%,#5868ef); border-color:#8b5cf6; box-shadow:0 7px 24px #7044db55; color:white; font-weight:700; min-height:2.9rem; }
div.stButton > button[kind="primary"]:hover { filter:brightness(1.12); box-shadow:0 9px 28px #7044db70; }
div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea { background:#0d111b; border-color:#2a3041; border-radius:8px; color:var(--text); }
div[data-testid="stTextInput"] input:focus, div[data-testid="stTextArea"] textarea:focus { border-color:var(--violet); box-shadow:0 0 0 1px var(--violet); }
.stTextArea textarea { font-family:ui-monospace,Consolas,monospace; font-size:.82rem; line-height:1.6; }
[data-testid="stMetric"] { background:#121624; border:1px solid var(--line); padding:.6rem .75rem; border-radius:9px; }
[data-testid="stMetricValue"] { font-family:ui-monospace,Consolas,monospace; font-size:1rem; }
[data-testid="stExpander"] { border-color:var(--line); background:#10141f; border-radius:9px; }
[data-testid="stAlert"] { background:#131827; border-color:var(--line); }
[data-testid="stCode"] { border:1px solid var(--line); border-radius:10px; }
hr { border-color:var(--line); }
@media (max-width: 900px) { .page-title { font-size:1.55rem; } }
</style>
""", unsafe_allow_html=True)


def set_mode(mode):
    """Streamlit callback for the mode tile grid."""
    st.session_state["mode"] = mode


def refresh_health():
    server_health.clear()
    server_adapter_status.clear()


@st.cache_data(ttl=15, show_spinner=False)
def server_health():
    """Check the local server at most once per cache interval."""
    try:
        response = requests.get(f"{SERVER_URL}/health", timeout=1.5,
                                allow_redirects=False)
        return response.status_code == 200, None
    except requests.RequestException as exc:
        return False, str(exc)


@st.cache_data(ttl=15, show_spinner=False)
def server_adapter_status(reviewer):
    """Report whether llama.cpp has this reviewer's adapter loaded."""
    try:
        loaded = llama_cpp_client.list_lora_adapters(
            endpoint=SERVER_URL, timeout_s=1.5)
        marker = reviewer.lower()
        matches = [item for item in loaded
                   if marker in str(item.get("path", "")).replace("\\", "/").lower().split("/")]
        return len(matches) == 1, None
    except Exception as exc:  # status is advisory; generation shows detailed errors
        return False, str(exc)


def build_record(reviewer, file_path, diff, pr_title, pr_description):
    """Build the cleaned-schema-shaped input expected by the pipeline."""
    return {
        "reviewer": reviewer, "repo": "", "pr_number": 0,
        "pr_title": pr_title, "pr_description": pr_description,
        "file": file_path, "diff_hunk": diff, "review_comment": "",
        "is_code_related": True, "led_to_code_change": False,
        "follow_up_patch": "",
    }


with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">⌁</span><span>ReviewerBrain</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Workspace</div>', unsafe_allow_html=True)
    st.markdown("**◉  Code Review**")
    st.divider()
    st.markdown('<div class="eyebrow">Reviewer profile</div>', unsafe_allow_html=True)
    reviewer_initials = "TH" if st.session_state.get("reviewer", REVIEWERS[0]) == "thockin" else "EY"
    st.markdown(f'<span class="reviewer-mark">{reviewer_initials}</span><b>{REVIEWER_INFO[st.session_state.get("reviewer", REVIEWERS[0])][0]}</b>', unsafe_allow_html=True)
    reviewer = st.selectbox("Reviewer", REVIEWERS, key="reviewer",
                            format_func=lambda r: f"{REVIEWER_INFO[r][0]}  ·  {REVIEWER_INFO[r][1]}")
    st.divider()
    st.markdown('<div class="eyebrow">Local model</div>', unsafe_allow_html=True)
    healthy, health_error = server_health()
    label = "Connected" if healthy else "Unavailable"
    css = "ok" if healthy else "bad"
    st.markdown(f'<span class="status"><span class="dot {css}"></span>{label}</span>',
                unsafe_allow_html=True)
    st.caption(f"llama.cpp  /  {MODEL_LABEL}")
    st.caption(SERVER_URL)
    st.button("↻  Refresh status", on_click=refresh_health, use_container_width=True)
    if not healthy:
        st.caption("Start the local llama.cpp server to generate reviews.")
        if health_error:
            with st.expander("Connection details"):
                st.code(health_error, language=None)
    adapter_loaded, _adapter_error = server_adapter_status(reviewer) if healthy else (False, health_error)
    has_adapter = adapters.has_adapter(reviewer)
    st.markdown("**Reviewer adapter**")
    st.caption(("●  Loaded in server" if adapter_loaded else "○  Not loaded in server") +
               (" · required for reviewer-tuned modes" if not adapter_loaded else ""))
    if has_adapter:
        with st.expander("Adapter details"):
            st.json(adapters.adapter_meta(reviewer))
    with st.expander("About the research modes"):
        st.caption("RAG adds similar historical review examples to the prompt. Fine-tuned modes activate the selected reviewer's LoRA adapter.")

st.caption("Workspace  /  Code Review")
st.markdown('<div class="page-title">Review intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Reviewer-specific intelligence for AI code review</div>', unsafe_allow_html=True)
st.markdown(f'<span class="status"><span class="dot {"ok" if healthy else "bad"}"></span>Local inference · {label}</span>', unsafe_allow_html=True)
st.divider()

input_col, result_col = st.columns([1.05, .95], gap="large")
loading_slot = result_col.empty()
with input_col:
    st.markdown('<div class="section-heading">Review input</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-note">Provide the change context and paste a diff to begin.</div>', unsafe_allow_html=True)
    pr_title = st.text_input("PR title / review summary", key="pr_title",
                             placeholder="What does this change do?")
    file_path = st.text_input("File path", key="file_path",
                              placeholder="e.g. pkg/api/handler.go")
    uploaded = st.file_uploader("Upload a patch (optional)", type=["diff", "patch", "txt"],
                                help="An uploaded patch is used in place of text below.")
    upload_bytes = uploaded.getvalue() if uploaded else b""
    upload_signature = hashlib.sha256(upload_bytes).hexdigest() if upload_bytes else None
    if upload_signature and upload_signature != st.session_state.get("loaded_upload_signature"):
        st.session_state["diff_hunk"] = upload_bytes.decode("utf-8", errors="replace")
        st.session_state["loaded_upload_signature"] = upload_signature
    diff = st.text_area("Code diff", key="diff_hunk",
                        height=290, max_chars=DIFF_MAX_CHARS,
                        placeholder="Paste a unified diff or code hunk…")
    st.caption(f"{len(diff):,} characters  ·  {len(diff.splitlines()):,} lines  ·  {DIFF_MAX_CHARS:,} character limit")
    with st.expander("PR description (optional)"):
        pr_description = st.text_area("Description", key="pr_description",
                                      max_chars=DESC_MAX_CHARS, height=90,
                                      label_visibility="collapsed",
                                      placeholder="Additional context for the reviewer…")
    st.markdown("**Research mode**")
    if "mode" not in st.session_state:
        st.session_state["mode"] = "base"
    selected_mode = st.session_state["mode"]
    for row_start in (0, 2):
        mode_cols = st.columns(2, gap="small")
        for col, mode_id in zip(mode_cols, pipe.MODES[row_start:row_start + 2]):
            title, description, icon = MODE_INFO[mode_id]
            with col:
                st.button(f"{icon}   {title}", key=f"mode_tile_{mode_id}",
                          type="primary" if selected_mode == mode_id else "secondary",
                          use_container_width=True, on_click=set_mode, args=(mode_id,))
                st.caption(description)
    valid_inputs = bool(file_path.strip() and diff.strip())
    can_run = valid_inputs and healthy and not st.session_state.get("running", False)
    if st.button("✦   Generate review", type="primary", use_container_width=True,
                 disabled=not can_run):
        st.session_state["running"] = True
        with loading_slot.container():
            st.markdown("### Review report")
            st.caption("Selected reviewer · local inference")
            st.status("Running review with llama.cpp…", state="running", expanded=True)
        record = build_record(reviewer, file_path.strip(), diff[:DIFF_MAX_CHARS],
                              pr_title.strip(), pr_description[:DESC_MAX_CHARS])
        try:
            backend = backends.LlamaCppBackend(MODEL_NAME, endpoint=SERVER_URL)
            started = time.perf_counter()
            with st.spinner("Generating a review with the local model…"):
                result = pipe.run_review(selected_mode, reviewer, record, backend)
            result["ui_latency_s"] = round(time.perf_counter() - started, 2)
            st.session_state["result"] = result
            st.session_state.pop("generation_error", None)
        except Exception as exc:  # surface a short explanation; retain details for debugging
            st.session_state.pop("result", None)
            st.session_state["generation_error"] = (str(exc), repr(exc))
        finally:
            st.session_state["running"] = False
            loading_slot.empty()

with result_col:
    st.markdown('<div class="section-heading">Review report</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-note">Generated findings from the selected research configuration.</div>', unsafe_allow_html=True)
    err = st.session_state.get("generation_error")
    result = st.session_state.get("result")
    if err:
        message = err[0]
        friendly = (message if "adapter" in message.lower()
                    else "The local review request could not be completed. Check the llama.cpp server and try again. Your inputs are still here.")
        st.error(friendly)
        with st.expander("Troubleshooting details"):
            st.code(err[0], language=None)
            st.caption(err[1])
    elif result:
        st.markdown(f"### Findings")
        st.caption(f"{REVIEWER_INFO[result['reviewer']][0]}  ·  {MODE_INFO[result['mode']][0]}  ·  `{result['prompt_template']}`")
        with st.container(border=True):
            # Streamlit's Markdown renderer sanitizes generated HTML. This
            # preserves headings, lists, inline code and fenced code blocks.
            st.markdown(result["generated_comment"])
        with st.expander("Copy review text"):
            st.caption("Use the copy control in the code block to copy the complete generated review.")
            st.code(result["generated_comment"], language=None, wrap_lines=True)
        meta = result.get("meta", {})
        metrics = st.columns(3)
        latency = meta.get("latency_s", result.get("ui_latency_s"))
        if latency is not None:
            metrics[0].metric("Elapsed", f"{latency} s")
        tokens = meta.get("eval_count")
        if tokens is not None:
            metrics[1].metric("Tokens", str(tokens))
        metrics[2].caption(f"llama.cpp  ·  {MODEL_LABEL}")
        if result.get("uses_rag"):
            with st.expander("Retrieved historical evidence", expanded=False):
                evidence = result.get("retrieved") or []
                if not evidence:
                    st.caption("No examples passed the configured similarity threshold for this change.")
                for index, item in enumerate(evidence, 1):
                    st.markdown(f"**Example {index} · similarity {item['cos']:.3f} · PR #{item['pr_number']} · `{item['file']}`**")
                    st.markdown(item["document"])
                    if index < len(evidence):
                        st.divider()
        mode_label, mode_description, _ = MODE_INFO[result["mode"]]
        with st.expander("How this review was generated"):
            st.markdown(f"**{mode_label}** — {mode_description}")
            st.caption("Historical retrieval was " + ("used for this mode." if result.get("uses_rag") else "not used for this mode."))
            st.caption("Generated text is research output and has not been independently validated.")
        with st.expander("Request diagnostics", expanded=False):
            st.json({"reviewer": result["reviewer"], "mode": result["mode"],
                     "prompt_template": result["prompt_template"],
                     "backend": meta.get("backend"), "model": MODEL_NAME,
                     "meta": meta})
            st.markdown("**Prompt sent**")
            for message in result["messages"]:
                st.markdown(f"_{message['role']}_")
                st.code(message["content"], language=None)
    else:
        with st.container(border=True):
            st.markdown("#### ◈  Review console ready")
            st.markdown("The selected reviewer and research mode will shape the review generated from your diff.")
            st.caption("Add a file path and code diff, then generate a review to see the report here.")

if not valid_inputs:
    st.caption("Enter a file path and a code diff to enable review generation.")
elif not healthy:
    st.caption("Review generation is paused until the local llama.cpp server is available.")
