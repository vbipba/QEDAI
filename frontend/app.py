import gradio as gr
import asyncio
import time
import base64
import os
from api_client import QEDAIClient

# Initialize API client
client = QEDAIClient(base_url="http://localhost:7860")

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


async def solve_math_problem(user_input, model_name=None):
    if not user_input or not user_input.strip():
        yield "", "", "Please enter a math problem before generating.", "⚠️ Input Required", "**Response time:** 0s"
        return

    start_time = time.time()
    yield "", "", "", "Initializing...", "**Response time:** 0s"

    # Start the async call
    task = asyncio.create_task(client.solve_problem(user_input, model_name))
    
    while not task.done():
        elapsed = time.time() - start_time
        yield "", "", "", "Running...", f"**Response time:** {int(elapsed)}s"
        await asyncio.sleep(0.5)

    try:
        data = await task
        elapsed = time.time() - start_time
        
        status = data.get("status", "failed")
        formalization = data.get("formalization", "")
        error_log = data.get("error", "No error details.")
        
        import re
        lean_code = formalization
        explanation = ""
        
        lean_match = re.search(r"<formal_lean>\s*(.*?)\s*</formal_lean>", formalization, re.DOTALL)
        if lean_match:
            lean_code = lean_match.group(1)
            
        explain_match = re.search(r"<natural_explanation>\s*(.*?)\s*</natural_explanation>", formalization, re.DOTALL)
        if explain_match:
            explanation = explain_match.group(1).strip()
            if explanation:
                explanation = re.sub(r"(?m)^\s*\d+\.\s*\*\*(.+?)\*\*:\s*$", r"### \1", explanation)
                explanation = "## Formalization Explanation\n\n" + explanation
        
        if not lean_match and not explain_match:
            # Fallback if no tags
            lean_code = formalization
            explanation = "## Formalization Explanation\n\nNo natural explanation provided."
        elif explanation == "":
            explanation = "## Formalization Explanation\n\nNo natural explanation provided."
        
        if status == "success":
            yield lean_code, explanation, error_log, "✅ Success", f"**Response time:** {int(elapsed)}s"
        else:
            yield lean_code, explanation, f"API Error:\n{error_log}", "⚠️ API Issue", f"**Response time:** {int(elapsed)}s"
            
    except Exception as exc:
        elapsed = time.time() - start_time
        yield "", "", str(exc), "❌ Error", f"**Response time:** {int(elapsed)}s"

# --- STYLE CONFIGURATIONS ---
qed_theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="blue",
    neutral_hue="slate",
).set(
    body_background_fill="*neutral_950",
    block_background_fill="*neutral_900",
    block_border_width="1px",
)

# --- CSS FOR SPACING, LOGO, AND CLEANUP ---
logo_path = os.path.join("frontend", "assets", "QEDAI_logo.jpeg")
b64_logo = ""
if os.path.exists(logo_path):
    with open(logo_path, "rb") as image_file:
        b64_logo = base64.b64encode(image_file.read()).decode('utf-8')

css = """
/* 1. Remove space between logo and text */
#header-row { 
    gap: 0px !important; 
}
#logo-col { 
    padding-right: 0px !important; 
    margin-right: 0px !important; 
    max-width: 100px; 
}
#text-col { 
    padding-left: 0px !important; 
    margin-left: -15px !important; /* Pulls text closer to logo */
}

/* 2. Remove all Gradio footers/settings/API links */
footer {visibility: hidden; display: none !important;}
#settings_button {display: none !important;}
.api-link {display: none !important;}
button.icon-button {display: none !important;}
#main-output button.icon-button, 
.result-card button.icon-button,
#info-view-output button.icon-button {
    display: flex !important;
}

/* 3. Font Size Adjustments */
.qed-title h1 { 
    font-size: 34px !important; 
    margin-bottom: 0px !important; 
    text-align: left !important;
}
.qed-subtitle p { 
    font-size: 20px !important; 
    margin-top: -5px !important; 
    text-align: left !important;
    color: #cbd6ff !important;
}
.qed-description p {
    font-size: 16px !important;
    color: #a9b8dd !important;
    line-height: 1.7 !important;
    margin-top: 12px !important;
    margin-bottom: 22px !important;
}

/* 4. Card-style layout */
.card-panel {
    background: rgba(5, 20, 46, 0.95) !important;
    border: 1px solid rgba(58, 104, 174, 0.35) !important;
    border-radius: 24px !important;
    padding: 20px !important;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35) !important;
}

.status-box textarea,
.gradio-textbox textarea,
.gradio-textbox pre,
.gradio-code textarea,
.gradio-code pre {
    background: #08182f !important;
    color: #e9f2ff !important;
    border-color: rgba(88, 145, 224, 0.45) !important;
}

.time-box {
    font-size: 14px !important;
    color: #9bb1de !important;
    margin-top: 12px !important;
    text-align: right !important;
    opacity: 0.88 !important;
}

.gradio-tabs {
    border: 1px solid rgba(83, 130, 210, 0.18) !important;
    border-radius: 20px !important;
    padding: 12px !important;
}

button.custom-btn {
    background: linear-gradient(135deg, #0f2d62 0%, #193f7a 100%) !important;
    color: #ffffff !important;
    border: 1px solid #1f4d8d !important;
    box-shadow: 0 12px 28px rgba(0, 38, 97, 0.28) !important;
    font-weight: 700 !important;
    padding: 14px 24px !important;
    border-radius: 14px !important;
    transition: transform 0.25s ease, box-shadow 0.25s ease !important;
}

button.custom-btn:hover {
    background: linear-gradient(135deg, #143a6f 0%, #1f4f8b 100%) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 16px 30px rgba(0, 54, 124, 0.35) !important;
}

button.custom-btn:focus {
    outline: 2px solid rgba(142, 180, 255, 0.65) !important;
}

/* Supress default duplicate loading indicators on all elements */
.wrap.generating, .wrap.progress, .progress-bar-wrap { 
    display: none !important; 
}

/* Show and CENTER the default Gradio spinner solely on the Code container */
#main-output > .wrap.generating {
    display: flex !important;
    position: absolute !important;
    top: 50% !important;
    left: 50% !important;
    transform: translate(-50%, -50%) !important;
    z-index: 100 !important;
    background: transparent !important;
    border: none !important;
}

/* Custom pulsing logo spinner */
#main-output > .wrap.generating {
    background-image: url('data:image/jpeg;base64,""" + b64_logo + """') !important;
    background-size: contain !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    width: 100px !important;
    height: 70px !important;
    animation: qed-pulse 1.5s infinite ease-in-out !important;
    box-shadow: none !important;
}

/* Hide native Gradio dots and texts */
#main-output > .wrap.generating > * {
    display: none !important;
}

@keyframes qed-pulse {
    0% { transform: translate(-50%, -50%) scale(0.8); opacity: 0.60; }
    50% { transform: translate(-50%, -50%) scale(1.1); opacity: 1; }
    100% { transform: translate(-50%, -50%) scale(0.8); opacity: 0.60; }
}
"""

# --- UI DEFINITION ---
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

with gr.Blocks(title="QEDAI", head=head_js) as demo:
    # Header Section with logo and text
    with gr.Row(elem_id="header-row"):
        with gr.Column(scale=1, elem_id="logo-col"):
            gr.Image(
                logo_path, 
                show_label=False, 
                container=False, 
                width=80,
                interactive=False,
                buttons=[]
            )
        with gr.Column(scale=4, elem_id="text-col"):
            gr.Markdown("# QEDAI", elem_classes="qed-title", container=False)
            gr.Markdown("Transform natural language into **Lean 4** code.", elem_classes="qed-subtitle", container=False)

    with gr.Row():
        with gr.Column(scale=1, min_width=380, elem_classes="card-panel"):
            input_text = gr.Textbox(
                label="Input Problem", 
                placeholder="Describe your math problem here...",
                lines=16,
                show_label=True,
            )
            model_choices = fetch_models_from_backend()
            model_dropdown = gr.Dropdown(
                choices=model_choices,
                value=model_choices[0] if model_choices else None,
                label="Model Selection",
                interactive=True
            )
            submit_btn = gr.Button("Generate Formalization", variant="primary", elem_classes="custom-btn")
            status_text = gr.Textbox(
                label="Job Status",
                value="Ready",
                interactive=False,
                lines=1,
                elem_classes="status-box"
            )
            time_text = gr.Markdown(
                "**Response time:** 0s",
                elem_classes="time-box",
                container=False,
            )

        with gr.Column(scale=2, min_width=520, elem_classes="card-panel"):
            with gr.Tabs():
                with gr.TabItem("Formalization"):
                    with gr.Row():
                        with gr.Column(scale=2, min_width=420):
                            output_formalization = gr.Code(
                                label="Lean Code", 
                                language="lean",
                                lines=100,
                                show_label=True,
                                elem_id="main-output",
                                show_line_numbers=True,
                                container=True
                            )
                        with gr.Column(scale=1, min_width=320):
                            output_explanation = gr.Markdown(
                                "### Proof Explanation\n\nWaiting for formalization output...",
                                elem_id="explanation-output",
                                container=True
                            )
                with gr.TabItem("Error Log / Details"):
                    output_error = gr.Textbox(
                        label="System Output", 
                        lines=20, 
                        interactive=False
                    )
                # New Tab embedding QEDengine UI via iframe
                with gr.TabItem("QED Engine UI"):
                    gr.HTML("<iframe src='http://localhost:8080' style='width:100%;height:800px;border:none;'></iframe>")

    # Event Listener
    submit_btn.click(
        fn=solve_math_problem,
        inputs=[input_text, model_dropdown],
        outputs=[output_formalization, output_explanation, output_error, status_text, time_text]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=80, 
        theme=qed_theme,
        css=css,
        favicon_path=os.path.join("frontend", "assets", "favicon.ico"),
        show_error=False,
        footer_links=[]
    )
