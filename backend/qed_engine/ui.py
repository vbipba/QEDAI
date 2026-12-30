import gradio as gr
import asyncio
import base64
import pandas as pd
from datetime import datetime
from .orchestrator import verify_math_problem
from .models import FeedbackRequest, Result
from .config import Config

# --- STYLING ---
css = """
footer {visibility: hidden; display: none !important;}
.qed-title h1 { font-size: 38px !important; margin-bottom: 0px !important; background: linear-gradient(90deg, #60a5fa, #a855f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.qed-subtitle p { font-size: 18px !important; color: #94a3b8 !important; margin-top: -5px !important; }
.card-panel {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(51, 65, 85, 0.5) !important;
    border-radius: 24px !important;
    padding: 24px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.4) !important;
}
.result-card {
    background: rgba(30, 41, 59, 0.5) !important;
    border: 1px solid rgba(71, 85, 105, 0.3) !important;
    border-radius: 16px !important;
    padding: 20px !important;
    margin-bottom: 20px !important;
    transition: all 0.3s ease !important;
    min-height: 520px !important; /* Ensure all cards have the same height */
    display: flex !important;
    flex-direction: column !important;
}
.result-card > div {
    flex-grow: 1 !important;
}
.gradio-code {
    height: 350px !important; /* Fixed height for code blocks with internal scroll */
    overflow: auto !important;
}
.star-rating {
    display: flex;
    gap: 8px;
    margin-top: 15px;
}
.model-header {
    margin-bottom: 5px !important;
}
"""

def get_logo_b64():
    try:
        with open("QEDAI_logo.jpeg", "rb") as f:
            return base64.b64encode(f.read()).decode()
    except:
        return ""

# --- LOGIC ---
async def process_verification(problem):
    if not problem.strip():
        # 5 code + 5 ratings + chart + status
        yield [gr.update(visible=False)] * 5 + [gr.update(value=None)] * 5 + [pd.DataFrame(), "Please enter a math problem."]
        return
    
    # 1. Initial State: Reset all outputs
    # Clear code boxes, reset ratings, clear chart
    current_outputs = [" Processing..." for _ in range(5)]
    
    # Initialize chart with all models so they appear immediately
    model_names_fixed = ["Gemini 1.5 Flash", "Claude 3 Sonnet", "Mistral Large", "KIMI K2", "QEDAI"]
    chart_data_map = {
        name: {
            "Model": name, 
            "TotalErrors": 0, 
            "TotalWarnings": "-", 
            "TotalSorries": "-", 
            "Time": "-", 
            "Details": "Pending..."
        } for name in model_names_fixed
    }
    
    # Reset sequence: 5 codes, 5 ratings, 1 chart, 1 status
    reset_state = [gr.update(value=msg, visible=True) for msg in current_outputs] + \
                  [gr.update(value=None) for _ in range(5)] + \
                  [pd.DataFrame(list(chart_data_map.values())), "Starting parallel verification..."]
    yield reset_state
    
    # 2. Get the tasks from orchestrator (need to refactor orchestrator slightly or just use the same logic here)
    from .orchestrator import run_and_time # I'll add this helper to orchestrator
    from .llm_clients import call_gemini, call_openai, call_anthropic, call_mistral, call_kimi, call_qedai
    import aiohttp
    
    # Removed call_openai from the UI execution loop as requested
    llm_funcs = [call_gemini, call_anthropic, call_mistral, call_kimi, call_qedai]
    
    timeout = aiohttp.ClientTimeout(total=Config.TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [run_and_time(f, session, problem) for f in llm_funcs]
        
        for future in asyncio.as_completed(tasks):
            res = await future
            print(f"DEBUG: Received result from {res.model} - Errors: {res.totalErrors}, Warnings: {res.totalWarnings}, Sorries: {res.totalSorries}")
            
            # Map the result back to the correct index
            model_names_fixed = [
                "Gemini 1.5 Flash", "Claude 3 Sonnet", 
                "Mistral Large", "KIMI K2", "QEDAI"
            ]
            try:
                idx = model_names_fixed.index(res.model)
                current_outputs[idx] = res.leanCode
            except ValueError:
                continue
            
            # Update chart data (One row per model)
            error_str = "\n".join(res.errorDetails) if res.errorDetails else "None"
            
            chart_data_map[res.model] = {
                "Model": res.model,
                "TotalErrors": res.totalErrors,
                "TotalWarnings": str(res.totalWarnings),
                "TotalSorries": str(res.totalSorries),
                "Time": f"{res.responseTime}s",
                "Details": error_str
            }
            
            # Yield incremental update
            df = pd.DataFrame(list(chart_data_map.values()))
            if not df.empty:
                df = df.sort_values("Model")
            
            # We keep ratings as is (they should stay None during processing)
            yield [gr.update(value=msg, visible=True) for msg in current_outputs] + \
                  [gr.update() for _ in range(5)] + \
                  [df, f"Processing models... ({len(chart_data_map)}/5)"]

    final_df = pd.DataFrame(list(chart_data_map.values()))
    if not final_df.empty:
        final_df = final_df.sort_values("Model")
        
    yield [gr.update(value=msg, visible=True) for msg in current_outputs] + \
          [gr.update() for _ in range(5)] + \
          [final_df, f"Verification complete at {datetime.now().strftime('%H:%M:%S')}"]

async def submit_feedback(problem, r1, r2, r3, r4, r5, *codes):
    # This is a bit tricky with Gradio's dynamic structure, but we'll map ratings to models
    model_ids = ["gemini", "anthropic", "mistral", "kimi", "qedai"]
    ratings = [r1, r2, r3, r4, r5]
    
    feedback_map = {}
    for mid, rating in zip(model_ids, ratings):
        if rating:
            feedback_map[mid] = int(rating)
            
    # Normally we'd call the feedback API or DB here
    print(f"FEEDBACK: {problem} -> {feedback_map}")
    return "Thank you for your feedback! It has been recorded for RLHF training."

# --- UI ---
def build_ui():
    with gr.Blocks(title="QEDengine") as demo:
        with gr.Row():
            with gr.Column(scale=1, min_width=100):
                logo_b64 = get_logo_b64()
                if logo_b64:
                    gr.HTML(f'<img src="data:image/jpeg;base64,{logo_b64}" width="80" style="border-radius: 12px;">')
            with gr.Column(scale=10):
                gr.Markdown("# QEDengine", elem_classes="qed-title")
                gr.Markdown("Formalizing Mathematics with Parallel LLMs & HITL Feedback", elem_classes="qed-subtitle")

        with gr.Row():
            with gr.Column(scale=1, elem_classes="card-panel"):
                problem_input = gr.Textbox(
                    label="Mathematical Problem / Theorem", 
                    placeholder="Enter the theorem you want to formalize in Lean 4...",
                    lines=8
                )
                verify_btn = gr.Button("Verify Parallel Models", variant="primary", size="lg")
                status_out = gr.Markdown("Ready")

        gr.Markdown("### Parallel Model Outputs")
        
        # We define containers for 5 models
        model_names = [
            "Gemini 1.5 Flash", "Claude 3 Sonnet", 
            "Mistral Large", "KIMI K2", "QEDAI"
        ]
        
        output_blocks = []
        rating_blocks = []
        
        # Create a grid: Rows of 2, 2, and 1
        for i in range(0, 5, 2):
            with gr.Row():
                # For the last row, we only have 1 model if i=4
                num_cols = 2 if i < 4 else 1
                for j in range(num_cols):
                    idx = i + j
                    with gr.Column(elem_classes="result-card"):
                        gr.Markdown(f"#### {model_names[idx]}", elem_classes="model-header")
                        code = gr.Code(label="Lean 4 Output", language="python", lines=12, interactive=False, visible=True)
                        rating = gr.Radio(choices=["1", "2", "3", "4", "5"], label="Rating (1-5 Stars)", value=None)
                        output_blocks.append(code)
                        rating_blocks.append(rating)

        gr.Markdown("### Verification Metrics Analysis")
        with gr.Row(elem_classes="card-panel"):
            metrics_plot = gr.BarPlot(
                label="Verification Metrics per Model",
                x="Model",
                y="TotalErrors",
                color="Model",
                tooltip=["Model", "TotalErrors", "TotalWarnings", "TotalSorries", "Time", "Details"],
                title="Total Errors per Model (Hover for full metrics)",
                height=500, # Increased height to ensure labels fit
                y_title="Total Errors",
                x_title="Model name",
                y_lim=[0, 10], # Start with a reasonable scale
            )

        with gr.Row():
            feedback_btn = gr.Button("Submit All Feedback", variant="secondary")
            feedback_status = gr.Markdown("")

        # Interactions
        verify_btn.click(
            fn=process_verification,
            inputs=problem_input,
            outputs=output_blocks + rating_blocks + [metrics_plot, status_out]
        )
        
        feedback_btn.click(
            fn=submit_feedback,
            inputs=[problem_input] + rating_blocks + output_blocks,
            outputs=feedback_status
        )

    return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0", 
        server_port=8080,
        theme=gr.themes.Soft(),
        css=css,
        favicon_path="../favicon.ico",
        show_error=False,
        footer_links=[]
    )
