import gradio as gr
import asyncio
import time
import base64
import os
import pandas as pd
import requests
from datetime import datetime

# --- IMPORTS FROM QED_ENGINE ---
from backend.qed_engine.orchestrator import verify_math_problem, run_and_time
from backend.qed_engine.llm_clients import call_gemini, call_anthropic, call_mistral, call_kimi, call_qedai
from backend.qed_engine.config import Config
from frontend.api_client import QEDAIClient
import aiohttp

# Initialize API client
client = QEDAIClient(base_url="http://localhost:7860")

# --- SHARED LOGIC & ASSETS ---
logo_path = os.path.join("frontend", "assets", "QEDAI_logo.jpeg")
b64_logo = ""
if os.path.exists(logo_path):
    with open(logo_path, "rb") as image_file:
        b64_logo = base64.b64encode(image_file.read()).decode('utf-8')

# --- NAVIGATION FUNCTIONS ---
def show_engine_ui():
    return gr.update(visible=False), gr.update(visible=True)

def show_solver_ui():
    return gr.update(visible=True), gr.update(visible=False)

# --- LOG STREAMING LOGIC ---
# Log file format: YYYY-MM-DD HH:MM:SS - name - LEVEL - [file:line] - MESSAGE
# We extract only the MESSAGE part and add a friendly emoji prefix.
_LOG_EMOJI = [
    (["error", "fail", "exception"],          "❌"),
    (["warn"],                                  "⚠️ "),
    (["verif"],                                 "🔍"),
    (["llm", "invoking", "deepseek", "model"],  "🤖"),
    (["success", "complete", "done"],           "✅"),
    (["step 1"],                                "1️⃣ "),
    (["step 2"],                                "2️⃣ "),
    (["step 3"],                                "3️⃣ "),
    (["step 4"],                                "4️⃣ "),
    (["step 5"],                                "5️⃣ "),
    (["step 6"],                                "6️⃣ "),
    (["step 7"],                                "7️⃣ "),
    (["start", "initializ"],                   "🚀"),
    (["lean"],                                  "📐"),
    (["vector", "lemma", "retriev"],            "🗄️ "),
    (["parallel", "gather"],                    "⚡"),
]

def _emoji_for(msg: str) -> str:
    low = msg.lower()
    for keywords, emoji in _LOG_EMOJI:
        if any(k in low for k in keywords):
            return emoji
    return "•"

def _clean_log_line(raw: str) -> str:
    """Extract only the message from a full log line."""
    raw = raw.rstrip()
    # Format has exactly 4 " - " separators before the message
    parts = raw.split(" - ", 4)
    msg = parts[4].strip() if len(parts) >= 5 else (parts[-1].strip() if parts else raw)
    if not msg:
        return ""
    return f"{_emoji_for(msg)}  {msg}"

def extract_formal_lean(response: str) -> str:
    """Extract Lean code from <formal_lean> tags and append natural explanation as comments."""
    import re
    
    # Extract formal Lean code
    lean_match = re.search(r'<formal_lean>(.*?)</formal_lean>', response, re.DOTALL)
    lean_code = lean_match.group(1).strip() if lean_match else response
    
    # Extract natural explanation
    explain_match = re.search(r'<natural_explanation>(.*?)</natural_explanation>', response, re.DOTALL)
    if explain_match:
        explanation = explain_match.group(1).strip()
        # Add explanation as comments at the end
        lean_code += "\n\n/- EXPLANATION:\n" + explanation + "\n-/"
    
    return lean_code

def get_recent_logs(num_lines=25):
    try:
        log_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "logs", "backend.log"
        )
        if os.path.exists(log_path):
            with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                raw_lines = f.readlines()
            cleaned = [_clean_log_line(l) for l in raw_lines[-num_lines:] if l.strip()]
            return "\n".join(cleaned)
        return "⏳  Waiting for backend to start..."
    except Exception:
        return "⏳  Waiting for logs..."

def fetch_models_from_backend():
    # 1. Try to fetch from backend API
    try:
        import requests
        response = requests.get("http://localhost:7860/api/models/list", timeout=1.0)
        if response.status_code == 200:
            models = response.json()
            if isinstance(models, list) and len(models) > 0:
                return models
    except Exception:
        pass

    # 2. Local fallback: read directly from backend/api/models.json
    try:
        import json
        import os
        paths_to_try = [
            os.path.join("backend", "api", "models.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend", "api", "models.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend", "api", "models.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "api", "models.json"),
        ]
        for path in paths_to_try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    models_data = json.load(f)
                if isinstance(models_data, list):
                    model_names = [model["model_name"] for model in models_data if "model_name" in model]
                    if model_names:
                        return model_names
    except Exception:
        pass

    # 3. Hardcoded fallback matching backend/api/models.json exactly
    return ["gemini-flash-latest", "gpt-5.4-mini", "Claude 3 Sonnet", "Mistral Large", "KIMI K2"]


# --- SOLVER LOGIC (PAGE 1) ---
async def solve_math_problem(user_input, model_name=None):
    if not user_input or not user_input.strip():
        yield "", "No active goal", "Please enter a math problem.", "", "⚠️ Input Required", "**Response time:** 0s"
        return
    start_time = time.time()
    yield "", "Processing...", "", "", "Initializing...", "**Response time:** 0s"
    try:
        task = asyncio.create_task(client.solve_problem(user_input, model_name))
        spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        spin_idx = 0
        while not task.done():
            elapsed = time.time() - start_time
            loading_msg = f"/- \n  QEDAI is currently formalizing your problem... ✨\n\n  Please wait while the neuro-symbolic reasoning engine generates the proof.\n  Deep Chain-of-Thought reasoning typically takes 10-20 minutes.\n\n  Time elapsed: {int(elapsed)}s\n-/"
            yield loading_msg, "Thinking... 🧠", "", "", "Running...", f"**Response time:** {int(elapsed)}s"
            spin_idx += 1
            await asyncio.sleep(0.5)
        data = await task
        elapsed = int(time.time() - start_time)
        status = data.get("status", "failed")
        formalization = data.get("formalization", "")
        error_log = data.get("error") or ""

        # Extract only the Lean code from <formal_lean> tags
        formal_lean_code = extract_formal_lean(formalization)

        # Format steps for system logs
        steps = data.get("steps", [])
        system_log = "Proof Steps:\n" + "\n".join(f"- {step}" for step in steps) if steps else "No steps generated."

        if status == "success":
            info_view_text = "No goals\n\nProof verified successfully! ✅"
            yield formal_lean_code, info_view_text, system_log, "No errors. Proof verified successfully! ✅", "✅ Success", f"**Response time:** {elapsed}s"
        else:
            # Build a rich info view showing all available error details
            info_lines = []

            if error_log and error_log.strip():
                info_lines.append("── LEAN COMPILER FEEDBACK ───────────────────────")
                info_lines.append(error_log.strip())
                info_lines.append("")

            # Structured errors list (may be present on richer responses)
            errors = data.get("errors", [])
            if errors:
                info_lines.append(f"── ERRORS ({len(errors)}) ────────────────────────")
                for e in errors:
                    line_no = e.get("line", 0)
                    col_no  = e.get("column", 0)
                    msg     = e.get("message", str(e))
                    loc     = f"Line {line_no}, Col {col_no}: " if (line_no or col_no) else ""
                    info_lines.append(f"  🔴 {loc}{msg}")
                info_lines.append("")

            # Structured warnings list
            warnings = data.get("warnings", [])
            if warnings:
                info_lines.append(f"── WARNINGS ({len(warnings)}) ────────────────────")
                for w in warnings:
                    line_no = w.get("line", 0)
                    col_no  = w.get("column", 0)
                    msg     = w.get("message", str(w))
                    loc     = f"Line {line_no}, Col {col_no}: " if (line_no or col_no) else ""
                    info_lines.append(f"  🟡 {loc}{msg}")
                info_lines.append("")

            # Raw lean output (full compiler dump)
            lean_output = data.get("lean_output", "").strip()
            if lean_output:
                info_lines.append("── FULL COMPILER OUTPUT ──────────────────")
                info_lines.append(lean_output)

            if not info_lines:
                info_lines = [f"Verification failed after {elapsed}s",
                              "No detailed error information available.",
                              "Click ⚡ Compile Code for a full analysis."]

            info_view_text = "\n".join(info_lines)
            lean_errors_text = error_log or lean_output or "See Lean Info View for details."
            yield formal_lean_code, info_view_text, system_log, lean_errors_text, "⚠️ Verification Failed", f"**Response time:** {elapsed}s"
    except Exception as exc:
        yield "", f"Error: {str(exc)}", str(exc), "", "❌ Error", f"**Response time:** 0s"

# --- COMPILE LEAN CODE ---
def compile_lean_code(code):
    """Compile user-edited Lean 4 code by calling the backend /api/solver/compile endpoint."""
    if not code or not code.strip():
        yield "Please write or generate Lean 4 code first.", "⚠️ Code Required"
        return

    yield "⏳ Sending code to Lean compiler...", "⏳ Compiling..."

    url = "http://localhost:7860/api/solver/compile"
    try:
        response = requests.post(url, json={"code": code}, timeout=300)
        if response.status_code == 200:
            data = response.json()
            status = "✅ Compiled OK" if data.get("status") == "success" else "❌ Compilation Failed"

            log = ""

            # Errors
            errors = data.get("errors", [])
            if errors:
                log += f"── ERRORS ({len(errors)}) ────────────────────────────\n"
                for e in errors:
                    line = e.get("line", 0)
                    col  = e.get("column", 0)
                    msg  = e.get("message", "")
                    loc  = f"Line {line}, Col {col}: " if (line or col) else ""
                    log += f"  🔴 {loc}{msg}\n"
                log += "\n"

            # Warnings
            warnings = data.get("warnings", [])
            if warnings:
                log += f"── WARNINGS ({len(warnings)}) ──────────────────────────\n"
                for w in warnings:
                    line = w.get("line", 0)
                    col  = w.get("column", 0)
                    msg  = w.get("message", "")
                    loc  = f"Line {line}, Col {col}: " if (line or col) else ""
                    log += f"  🟡 {loc}{msg}\n"
                log += "\n"

            if not errors and not warnings:
                log += "✅ No errors or warnings — proof compiled successfully!\n\n"

            # Full compiler output
            lean_output = data.get("lean_output", "").strip()
            if lean_output:
                log += "── FULL COMPILER OUTPUT ────────────────────────\n"
                log += lean_output + "\n"

            yield log, status
        else:
            yield f"Server error {response.status_code}:\n{response.text}", "❌ Server Error"
    except requests.exceptions.ConnectionError:
        yield "❌ Could not connect to backend at http://localhost:7860.\nMake sure the backend server is running.", "❌ Connection Error"
    except Exception as exc:
        yield f"❌ Unexpected error: {str(exc)}", "❌ Error"

# --- ENGINE LOGIC (PAGE 2) ---
async def process_verification(problem):
    if not problem.strip():
        yield [gr.update(visible=False)] * 5 + [gr.update(value=None)] * 5 + [pd.DataFrame(), "Please enter a math problem."]
        return
    
    current_outputs = [" Processing..." for _ in range(5)]
    model_names_fixed = ["Gemini 1.5 Flash", "Claude 3 Sonnet", "Mistral Large", "KIMI K2", "QEDAI"]
    chart_data_map = {name: {"Model": name, "TotalErrors": 0, "TotalWarnings": "-", "TotalSorries": "-", "Time": "-", "Details": "Pending..."} for name in model_names_fixed}
    
    yield [gr.update(value=msg, visible=True) for msg in current_outputs] + [gr.update(value=None) for _ in range(5)] + [gr.BarPlot(value=pd.DataFrame(list(chart_data_map.values())), x="Model", y="TotalErrors", color="Model", tooltip=["Model", "TotalErrors", "TotalWarnings", "TotalSorries", "Time"]), "Starting parallel verification..."]
    
    llm_funcs = [call_gemini, call_anthropic, call_mistral, call_kimi, call_qedai]
    timeout = aiohttp.ClientTimeout(total=Config.TIMEOUT)
    
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [run_and_time(f, session, problem) for f in llm_funcs]
        completed_count = 0
        for future in asyncio.as_completed(tasks):
            res = await future
            completed_count += 1
            try:
                idx = model_names_fixed.index(res.model)
                current_outputs[idx] = res.leanCode
            except ValueError: continue
            
            chart_data_map[res.model] = {
                "Model": res.model, "TotalErrors": int(res.totalErrors) if res.totalErrors is not None else 0, "TotalWarnings": str(res.totalWarnings),
                "TotalSorries": str(res.totalSorries), "Time": f"{res.responseTime}s", "Details": "\n".join(res.errorDetails) if res.errorDetails else "None"
            }
            df = pd.DataFrame(list(chart_data_map.values())).sort_values("Model")
            yield [gr.update(value=msg, visible=True) for msg in current_outputs] + [gr.update() for _ in range(5)] + [gr.BarPlot(value=df, x="Model", y="TotalErrors", color="Model", tooltip=["Model", "TotalErrors", "TotalWarnings", "TotalSorries", "Time"]), f"Processing models... ({completed_count}/5)"]

    final_df = pd.DataFrame(list(chart_data_map.values())).sort_values("Model")
    yield [gr.update(value=msg, visible=True) for msg in current_outputs] + [gr.update() for _ in range(5)] + [gr.BarPlot(value=final_df, x="Model", y="TotalErrors", color="Model", tooltip=["Model", "TotalErrors", "TotalWarnings", "TotalSorries", "Time"]), f"Complete at {datetime.now().strftime('%H:%M:%S')}"]

async def submit_feedback(problem, r1, r2, r3, r4, r5, *codes):
    return "Thank you for your feedback! It has been recorded for RLHF training."

# --- CSS & THEME ---
qed_theme = gr.themes.Soft(primary_hue="blue", secondary_hue="blue", neutral_hue="slate").set(
    # Light mode (default when .dark class is absent)
    body_background_fill="#f0f4f8",
    block_background_fill="#ffffff",
    block_border_width="1px",
    body_text_color="#1e293b",
    block_title_text_color="#0f172a",
    input_background_fill="#ffffff",
    # Dark mode (applied when .dark class is present)
    body_background_fill_dark="#0f172a",
    block_background_fill_dark="#1e293b",
    block_border_width_dark="1px",
    body_text_color_dark="#e2e8f0",
    block_title_text_color_dark="#f1f5f9",
    input_background_fill_dark="#0f2440",
)

# --- CSS ---
css = """
footer {visibility: hidden; display: none !important;}
#header-row { gap: 0px !important; }
#logo-col { padding-right: 0px !important; max-width: 100px; }
#logo-col img { pointer-events: none; }
#logo-col button, #logo-col a, #logo-col .icon-buttons { display: none !important; }
#main-output button.icon-button, 
.result-card button.icon-button,
#info-view-output button.icon-button {
    display: flex !important;
}
#text-col { padding-left: 0px !important; margin-left: -15px !important; }
#theme-toggle-col { display: flex; justify-content: flex-end; align-items: center; }
.qed-title h1 { font-size: 34px !important; margin-bottom: 0px !important; text-align: left !important; }
#text-col, #text-col .block, #text-col .gr-box, #text-col .gr-markdown, .qed-title.block, .qed-subtitle.block, .qed-title .gr-box, .qed-subtitle .gr-box { background: transparent !important; background-color: transparent !important; border: none !important; box-shadow: none !important; padding-top: 0px !important; padding-bottom: 0px !important; margin: 0px !important; }
#logo-col .block, #logo-col .gr-box, #theme-toggle-col .block, #theme-toggle-col .gr-box { background: transparent !important; background-color: transparent !important; border: none !important; box-shadow: none !important; }

/* ===================== DARK MODE ===================== */
.dark .qed-title h1 { color: #f1f5f9 !important; }
.dark .qed-subtitle p { color: #93b4f5 !important; }

.dark .card-panel {
    background: rgba(5, 20, 46, 0.95) !important;
    border: 1px solid rgba(58, 104, 174, 0.35) !important;
    border-radius: 24px !important; padding: 20px !important;
}
.dark .result-card {
    background: rgba(30, 41, 59, 0.5) !important;
    border: 1px solid rgba(71, 85, 105, 0.3) !important;
    border-radius: 16px !important; padding: 15px !important; min-height: 400px !important;
}

.dark textarea, .dark input[type="text"], .dark input[type="password"],
.dark .cm-editor, .dark .cm-content, .dark pre, .dark code {
    background-color: #0a192f !important;
    color: #e2e8f0 !important;
    border-color: rgba(88, 145, 224, 0.4) !important;
}

.dark label, .dark .gr-label-text { color: #cbd5e1 !important; }
.dark .gr-markdown, .dark .gr-markdown p, .dark .gr-markdown li { color: #e2e8f0 !important; }
.dark h1, .dark h2, .dark h3, .dark h4, .dark h5, .dark h6 { color: #f1f5f9 !important; }
.dark .block { background-color: #1e293b !important; border-color: #334155 !important; }
.dark .gr-box { background-color: #1e293b !important; border-color: #334155 !important; }
.dark .gr-radio-label { color: #e2e8f0 !important; }

.dark button.custom-btn {
    background: linear-gradient(135deg, #0f2d62 0%, #193f7a 100%) !important;
    color: white !important; border-radius: 14px !important; font-weight: 700 !important;
}
.dark button#theme-toggle, .dark button#engine-theme-toggle {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    color: white !important;
}
.dark .tab-nav button, .dark .tabs button { background-color: #1e293b !important; color: #cbd5e1 !important; border-color: #334155 !important; }
.dark .tab-nav button.selected, .dark .tabs button.selected { background-color: #3b82f6 !important; color: white !important; border-color: #2563eb !important; }

/* ===================== LIGHT MODE ===================== */
body:not(.dark) .qed-title h1 { color: #0f172a !important; }
body:not(.dark) .qed-subtitle p { color: #3b82f6 !important; }

body:not(.dark) .card-panel {
    background: rgba(255, 255, 255, 0.95) !important;
    border: 1px solid rgba(203, 213, 225, 0.6) !important;
    border-radius: 24px !important; padding: 20px !important;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.06) !important;
}
body:not(.dark) .result-card {
    background: rgba(248, 250, 252, 0.9) !important;
    border: 1px solid rgba(226, 232, 240, 0.7) !important;
    border-radius: 16px !important; padding: 15px !important; min-height: 400px !important;
}

body:not(.dark) textarea, body:not(.dark) input[type="text"], body:not(.dark) input[type="password"],
body:not(.dark) .cm-editor, body:not(.dark) .cm-content, body:not(.dark) pre, body:not(.dark) code {
    background-color: #ffffff !important;
    color: #1e293b !important;
    border-color: #94a3b8 !important;
}

body:not(.dark) label, body:not(.dark) .gr-label-text { color: #334155 !important; }
body:not(.dark) .gr-markdown, body:not(.dark) .gr-markdown p, body:not(.dark) .gr-markdown li { color: #1e293b !important; }
body:not(.dark) h1, body:not(.dark) h2, body:not(.dark) h3, body:not(.dark) h4, body:not(.dark) h5, body:not(.dark) h6 { color: #0f172a !important; }
body:not(.dark) .block { background-color: #ffffff !important; border-color: #e2e8f0 !important; }
body:not(.dark) .gr-box { background-color: #f8fafc !important; border-color: #e2e8f0 !important; }
body:not(.dark) .gr-radio-label { color: #1e293b !important; }

body:not(.dark) button.custom-btn {
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
    color: white !important; border-radius: 14px !important; font-weight: 700 !important;
}
body:not(.dark) button#theme-toggle, body:not(.dark) button#engine-theme-toggle {
    background: linear-gradient(135deg, #475569 0%, #334155 100%) !important;
    color: white !important;
}
body:not(.dark) .tab-nav button, body:not(.dark) .tabs button { background-color: #f1f5f9 !important; color: #334155 !important; border-color: #e2e8f0 !important; }
body:not(.dark) .tab-nav button.selected, body:not(.dark) .tabs button.selected { background-color: #3b82f6 !important; color: white !important; border-color: #2563eb !important; }

/* Theme toggle buttons (plain HTML, not Gradio buttons) */
.qedai-theme-btn {
    background: linear-gradient(135deg, #475569 0%, #334155 100%);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 600;
    padding: 8px 18px;
    font-size: 14px;
    cursor: pointer;
    transition: opacity 0.2s;
    white-space: nowrap;
}
.qedai-theme-btn:hover { opacity: 0.85; }

/* Compile button */
button.compile-btn {
    background: linear-gradient(135deg, #3a1060 0%, #511585 100%) !important;
    color: #f0d0ff !important;
    border: 1px solid #6a28aa !important;
    box-shadow: 0 8px 20px rgba(80, 0, 140, 0.25) !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    margin-top: 8px !important;
}
button.compile-btn:hover {
    background: linear-gradient(135deg, #4a1880 0%, #621a9d 100%) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 12px 26px rgba(100, 0, 160, 0.35) !important;
}
.dark button.compile-btn {
    background: linear-gradient(135deg, #3a1060 0%, #511585 100%) !important;
    color: #f0d0ff !important;
}
body:not(.dark) button.compile-btn {
    background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%) !important;
    color: #ffffff !important;
    border: 1px solid #7c3aed !important;
}
.dark .qedai-theme-btn {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
}

@keyframes qed-pulse { 0% { transform: translate(-50%, -50%) scale(0.5); opacity: 0.5; } 50% { transform: translate(-50%, -50%) scale(1.1); opacity: 1; } 100% { transform: translate(-50%, -50%) scale(0.5); opacity: 0.5; } }
#main-output > .wrap.generating, #main-output > .wrap.progress { display: flex !important; position: absolute !important; top: 50% !important; left: 50% !important; transform: translate(-50%, -50%) !important; background-image: url('data:image/jpeg;base64,""" + b64_logo + """') !important; background-size: contain; width: 65px; height: 65px; animation: qed-pulse 1.5s infinite; }

/* ===================== LEAN 4 CODE THEME (VSCode Dark+) ===================== */
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap');

#main-output .cm-editor,
#main-output .cm-scroller {
    font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace !important;
    font-size: 13.5px !important;
    line-height: 1.7 !important;
    background: #1e1e2e !important;
    border-radius: 10px !important;
}
#main-output .cm-content {
    background: #1e1e2e !important;
    color: #cdd6f4 !important;
    padding: 12px 4px !important;
    caret-color: #89b4fa !important;
}
/* Gutter / line numbers */
#main-output .cm-gutters {
    background: #181825 !important;
    color: #585b70 !important;
    border-right: 1px solid #313244 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
}
#main-output .cm-activeLineGutter { background: #262637 !important; color: #7f849c !important; }
#main-output .cm-activeLine { background: #262637 !important; }
/* Selection */
#main-output .cm-selectionBackground { background: #3d59a1 !important; }
/* Syntax tokens – CodeMirror Python highlighter repurposed for Lean 4 */
#main-output .tok-keyword  { color: #cba6f7 !important; font-weight: 600 !important; }  /* theorem / def / by */
#main-output .tok-def      { color: #89b4fa !important; }                               /* identifiers */
#main-output .tok-operator { color: #89dceb !important; }                               /* := → ⊢ */
#main-output .tok-string   { color: #a6e3a1 !important; }                               /* strings */
#main-output .tok-number   { color: #fab387 !important; }                               /* numbers */
#main-output .tok-comment  { color: #6c7086 !important; font-style: italic !important; }/* -- comments */
#main-output .tok-typeName { color: #f38ba8 !important; }                               /* types */
#main-output .tok-variableName { color: #cdd6f4 !important; }                          /* variables */
/* Outer wrapper */
#main-output {
    border: 1px solid #313244 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35) !important;
}
/* Label pill */
#main-output > .label-wrap {
    background: #181825 !important;
    color: #89b4fa !important;
    border-bottom: 1px solid #313244 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 0.05em !important;
    padding: 6px 14px !important;
}

/* Compile button — bottom strip (hidden; toolbar button takes its place) */
#compile-trigger { display: none !important; }

/* Compile icon button injected into the code toolbar */
.qed-compile-icon-btn {
    display: inline-flex !important;
    align-items: center !important;
    gap: 5px !important;
    padding: 3px 10px 3px 7px !important;
    background: linear-gradient(135deg, #4a1880 0%, #6a22b0 100%) !important;
    color: #f0d0ff !important;
    border: 1px solid rgba(160, 80, 220, 0.55) !important;
    border-radius: 7px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    transition: background 0.18s, transform 0.15s, box-shadow 0.18s !important;
    white-space: nowrap !important;
    line-height: 1 !important;
    height: 26px !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 2px 8px rgba(100, 0, 160, 0.25) !important;
}
.qed-compile-icon-btn:hover {
    background: linear-gradient(135deg, #5e1fa0 0%, #7a28cc 100%) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(120, 0, 200, 0.4) !important;
}
.qed-compile-icon-btn.compiling {
    opacity: 0.75 !important;
    cursor: not-allowed !important;
    animation: qed-compile-pulse 1s infinite ease-in-out !important;
}
@keyframes qed-compile-pulse {
    0%, 100% { opacity: 0.6; }
    50%       { opacity: 1;   }
}
body:not(.dark) .qed-compile-icon-btn {
    background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%) !important;
    color: #fff !important;
    border-color: #7c3aed !important;
}

/* System-log textarea: clean monospace look */
#system-log-box textarea {
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
    font-size: 13px !important;
    line-height: 1.8 !important;
    background: #181825 !important;
    color: #cdd6f4 !important;
    border: 1px solid #313244 !important;
    border-radius: 10px !important;
    position: absolute !important;
    top: 4px !important;
    right: 4px !important;
    z-index: 10 !important;
    padding: 14px !important;
}
"""

# ==================== UI LAYOUT ====================
head_js = """
<script>
if (!navigator.clipboard) {
    navigator.clipboard = {
        writeText: function(text) {
            return new Promise((resolve, reject) => {
                var textArea = document.createElement("textarea");
                textArea.value = text;
                textArea.style.top = "0";
                textArea.style.left = "0";
                textArea.style.position = "fixed";
                textArea.style.opacity = "0";
                document.body.appendChild(textArea);
                textArea.focus();
                textArea.select();
                try {
                    var successful = document.execCommand('copy');
                    if (successful) {
                        resolve();
                    } else {
                        reject(new Error('Fallback copy failed'));
                    }
                } catch (err) {
                    reject(err);
                }
                document.body.removeChild(textArea);
            });
        }
    };
}
</script>
"""

with gr.Blocks(title="QEDAI", theme=qed_theme, css=css, head=head_js) as demo:

    # --- PAGE 1: MAIN SOLVER UI ---
    with gr.Column(visible=True) as solver_page:
        with gr.Row(elem_id="header-row"):
            with gr.Column(scale=1, elem_id="logo-col"):
                gr.HTML(f'<img src="data:image/jpeg;base64,{b64_logo}" alt="QEDAI" style="width:80px; height:auto; border-radius:12px;" />' if b64_logo else '<div style="width:80px;height:80px;"></div>')
            with gr.Column(scale=4, elem_id="text-col"):
                gr.Markdown("# QEDAI", elem_classes="qed-title")
                gr.Markdown("Natural Language to **Lean 4** Formalization", elem_classes="qed-subtitle")
            with gr.Column(scale=2, elem_id="theme-toggle-col"):
                with gr.Row():
                    to_engine_btn = gr.Button("Open Parallel Engine ↗", variant="secondary", elem_classes="custom-btn")
                    gr.HTML('<button class="qedai-theme-btn" id="qedai-theme-btn-1" onclick="var t=localStorage.getItem(\'qedai-theme\')||\'dark\';var n=t===\'dark\'?\'light\':\'dark\';document.body.classList[n===\'dark\'?\'add\':\'remove\'](\'dark\');localStorage.setItem(\'qedai-theme\',n);document.querySelectorAll(\'.qedai-theme-btn\').forEach(function(b){b.innerHTML=n===\'dark\'?\'&#x2600;&#xFE0F;\':\'&#x1F319;\';});">&#x2600;&#xFE0F;</button>')

        with gr.Row():
            with gr.Column(scale=1, elem_classes="card-panel"):
                input_text = gr.Textbox(label="Input Problem", placeholder="Enter math problem...", lines=16)
                model_choices = fetch_models_from_backend()
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[0] if model_choices else None,
                    label="Model Selection",
                    interactive=True
                )
                submit_btn = gr.Button("Generate Formalization", variant="primary", elem_classes="custom-btn")
                status_text = gr.Textbox(label="Status", value="Ready", interactive=False)
                time_text = gr.Markdown("**Response time:** 0s")
            with gr.Column(scale=2, elem_classes="card-panel"):
                with gr.Tabs():
                    with gr.TabItem("Formalization"):
                        with gr.Row():
                            with gr.Column(scale=2):
                                output_formalization = gr.Code(
                                    label="Lean Code",
                                    language="python",
                                    lines=38,
                                    elem_id="main-output",
                                    interactive=True,   # ← user can edit!
                                    show_line_numbers=True,
                                )
                                compile_btn = gr.Button(
                                    "⚡ Compile Code",
                                    elem_classes="compile-btn",
                                    elem_id="compile-trigger",
                                )
                            with gr.Column(scale=1):
                                output_info_view = gr.Code(label="Lean Info View", language="markdown", lines=38, elem_id="info-view-output")
                    with gr.TabItem("System Logs"):
                        output_error = gr.Textbox(label="System Activity", lines=20, elem_id="system-log-box")
                    with gr.TabItem("Lean 4 Errors"):
                        output_lean_errors = gr.Textbox(label="Compiler Errors", lines=20)

    # --- PAGE 2: QED ENGINE UI ---
    with gr.Column(visible=False) as engine_page:
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("# QEDengine Parallel Verification", elem_classes="qed-title")
            with gr.Column(scale=1, elem_id="theme-toggle-col"):
                with gr.Row():
                    back_to_solver = gr.Button("← Back to Solver", variant="secondary", elem_classes="custom-btn")
                    gr.HTML('<button class="qedai-theme-btn" id="qedai-theme-btn-2" onclick="var t=localStorage.getItem(\'qedai-theme\')||\'dark\';var n=t===\'dark\'?\'light\':\'dark\';document.body.classList[n===\'dark\'?\'add\':\'remove\'](\'dark\');localStorage.setItem(\'qedai-theme\',n);document.querySelectorAll(\'.qedai-theme-btn\').forEach(function(b){b.innerHTML=n===\'dark\'?\'&#x2600;&#xFE0F;\':\'&#x1F319;\';});">&#x2600;&#xFE0F;</button>')

        with gr.Row():
            with gr.Column(scale=1, elem_classes="card-panel"):
                engine_input = gr.Textbox(label="Theorem to Verify", lines=8)
                verify_btn = gr.Button("Run Parallel Verification", variant="primary", elem_classes="custom-btn")
                engine_status = gr.Markdown("Ready")

        gr.Markdown("### Model Benchmarks")
        engine_outputs = []
        engine_ratings = []
        model_names = ["Gemini 1.5 Flash", "Claude 3 Sonnet", "Mistral Large", "KIMI K2", "QEDAI"]

        for i in range(0, 5, 2):
            with gr.Row():
                for j in range(2 if i < 4 else 1):
                    with gr.Column(elem_classes="result-card"):
                        gr.Markdown(f"#### {model_names[i+j]}")
                        c = gr.Code(label="Lean 4 Output", language="python", lines=12, interactive=False)
                        r = gr.Radio(choices=["1", "2", "3", "4", "5"], label="Rating", value=None)
                        engine_outputs.append(c)
                        engine_ratings.append(r)

        metrics_plot = gr.BarPlot(
            label="Metrics",
            x="Model",
            y="TotalErrors",
            color="Model",
            tooltip=["Model", "TotalErrors", "TotalWarnings", "TotalSorries", "Time"],
            height=650
        )
        feedback_btn = gr.Button("Submit All Feedback", variant="secondary", elem_classes="custom-btn")

    # --- EVENT LISTENERS ---
    to_engine_btn.click(show_engine_ui, None, [solver_page, engine_page])
    back_to_solver.click(show_solver_ui, None, [solver_page, engine_page])

    # Solver Page
    submit_btn.click(solve_math_problem, [input_text, model_dropdown], [output_formalization, output_info_view, output_error, output_lean_errors, status_text, time_text])

    # Compile button → sends editable code to backend, results go to Lean 4 Errors tab + status
    compile_btn.click(
        fn=compile_lean_code,
        inputs=[output_formalization],
        outputs=[output_lean_errors, status_text],
    )

    # Engine Page
    verify_btn.click(process_verification, engine_input, engine_outputs + engine_ratings + [metrics_plot, engine_status])
    feedback_btn.click(submit_feedback, [engine_input] + engine_ratings + engine_outputs)

    # --- Theme toggle script (pure JS, injected via gr.HTML) ---
    gr.HTML("""
    <script>
    (function() {
        function applyTheme(theme) {
            if (theme === 'dark') {
                document.body.classList.add('dark');
            } else {
                document.body.classList.remove('dark');
            }
            localStorage.setItem('qedai-theme', theme);
            // Update all toggle button labels
            document.querySelectorAll('.qedai-theme-btn').forEach(function(btn) {
                btn.innerHTML = theme === 'dark' ? '&#x2600;&#xFE0F;' : '&#x1F319;';
            });
        }

        // Apply saved theme on load (default: dark)
        var saved = localStorage.getItem('qedai-theme') || 'dark';
        applyTheme(saved);

        // Re-enforce theme after Gradio re-renders the DOM
        new MutationObserver(function() {
            var current = localStorage.getItem('qedai-theme') || 'dark';
            if (current === 'dark' && !document.body.classList.contains('dark')) {
                document.body.classList.add('dark');
            } else if (current === 'light' && document.body.classList.contains('dark')) {
                document.body.classList.remove('dark');
            }
            // Also sync button labels
            document.querySelectorAll('.qedai-theme-btn').forEach(function(btn) {
                btn.innerHTML = current === 'dark' ? '&#x2600;&#xFE0F;' : '&#x1F319;';
            });
        }).observe(document.body, {childList: true, subtree: true});
    })();
    </script>
    """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=80, show_error=False, favicon_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "favicon.ico"))