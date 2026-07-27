"""
app.py

FastAPI backend server for the Prompt Optimization Dashboard.
Exposes endpoints to view dataset, edit prompt templates, trigger pipeline stages
in the background, and retrieve execution logs.
"""

import os
import sys
import json
import threading
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

# Import logic modules
import llm_client
from run_variant import load_dataset, load_prompt_template
import evaluator
import judge
import variance
import optimizer
import main

app = FastAPI(title="Prompt Optimization Dashboard")

# Global variables for status tracking and logging
class GlobalState:
    def __init__(self):
        self.is_running = False
        self.current_task = ""
        self.logs_list = []
        self.lock = threading.Lock()

    def start_task(self, task_name: str):
        with self.lock:
            self.is_running = True
            self.current_task = task_name
            self.logs_list.clear()

    def end_task(self):
        with self.lock:
            self.is_running = False
            self.current_task = ""

    def add_log(self, text: str):
        with self.lock:
            self.logs_list.append(text)
            if len(self.logs_list) > 10000:
                self.logs_list.pop(0)

    def get_logs(self) -> str:
        with self.lock:
            return "".join(self.logs_list)

state = GlobalState()

# Capture stdout and stderr to display in the UI logs panel
class InterceptorStream:
    def __init__(self, original_stream):
        self.original_stream = original_stream

    def write(self, buf):
        self.original_stream.write(buf)
        state.add_log(buf)

    def flush(self):
        self.original_stream.flush()

# Redirect stdout and stderr
sys.stdout = InterceptorStream(sys.stdout)
sys.stderr = InterceptorStream(sys.stderr)


# Pydantic models for request bodies
class ConfigModel(BaseModel):
    dry_run: bool
    model_name: str
    api_key: Optional[str] = None

class SavePromptModel(BaseModel):
    name: str
    content: str

class RunOptimizerModel(BaseModel):
    seed_prompt: str
    iterations: int = 3


# --- API Endpoints ---

@app.get("/api/config")
def get_config():
    return {
        "dry_run": llm_client.DRY_RUN,
        "model_name": llm_client.MODEL_NAME,
        "api_key_set": bool(os.environ.get("ANTHROPIC_API_KEY"))
    }

@app.post("/api/config")
def update_config(config: ConfigModel):
    llm_client.DRY_RUN = config.dry_run
    llm_client.MODEL_NAME = config.model_name
    if config.dry_run:
        os.environ["DRY_RUN"] = "1"
    else:
        os.environ["DRY_RUN"] = "0"

    if config.api_key is not None and config.api_key.strip() != "":
        os.environ["ANTHROPIC_API_KEY"] = config.api_key.strip()
    return {"status": "success", "config": get_config()}

@app.get("/api/dataset")
def get_dataset():
    dataset_path = ROOT_DIR / "data" / "tickets.jsonl"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset tickets.jsonl not found")
    
    tickets = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tickets.append(json.loads(line))
    return tickets

@app.get("/api/prompts")
def list_prompts():
    prompts_dir = ROOT_DIR / "prompts"
    if not prompts_dir.exists():
        return []
    
    prompts = []
    for p in sorted(prompts_dir.glob("*.txt")):
        prompts.append({
            "name": p.name,
            "content": p.read_text(encoding="utf-8")
        })
    return prompts

@app.post("/api/prompts")
def save_prompt(prompt: SavePromptModel):
    prompts_dir = ROOT_DIR / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    
    # Safe validation to prevent directory traversal
    safe_name = Path(prompt.name).name
    if not safe_name.endswith(".txt"):
        safe_name += ".txt"
        
    prompt_path = prompts_dir / safe_name
    prompt_path.write_text(prompt.content, encoding="utf-8")
    return {"status": "success", "name": safe_name}

@app.get("/api/logs")
def get_all_logs():
    logs_dir = ROOT_DIR / "logs"
    res = {}
    
    log_files = [
        "baseline_scoreboard.json",
        "variance_report.json",
        "optimization_history.json",
        "judge_spotcheck.json",
        "optimized_prompt.txt"
    ]
    
    for filename in log_files:
        path = logs_dir / filename
        key = filename.replace(".json", "").replace(".txt", "")
        if path.exists():
            try:
                if filename.endswith(".json"):
                    with open(path, "r", encoding="utf-8") as f:
                        res[key] = json.load(f)
                else:
                    res[key] = path.read_text(encoding="utf-8")
            except Exception as e:
                res[key] = {"error": f"Failed to load: {str(e)}"}
        else:
            res[key] = None
            
    return res

@app.get("/api/status")
def get_status():
    return {
        "is_running": state.is_running,
        "current_task": state.current_task,
        "logs": state.get_logs()
    }


# --- Background Worker Functions ---

def bg_run_baseline():
    try:
        print("\n>>> STARTING BASELINE SCOREBOARD TASK <<<")
        dataset = load_dataset()
        main.run_baseline_scoreboard(dataset)
        print("\n>>> BASELINE SCOREBOARD TASK COMPLETED SUCCESSFULLY <<<")
    except Exception as e:
        print(f"\n[ERROR] Baseline Scoreboard run failed: {str(e)}")
    finally:
        state.end_task()

def bg_run_variance():
    try:
        print("\n>>> STARTING VARIANCE ANALYSIS TASK <<<")
        variance.main(n_runs=3, temperature=0.3)
        print("\n>>> VARIANCE ANALYSIS TASK COMPLETED SUCCESSFULLY <<<")
    except Exception as e:
        print(f"\n[ERROR] Variance analysis run failed: {str(e)}")
    finally:
        state.end_task()

def bg_run_optimizer(seed_prompt: str, iterations: int):
    try:
        print(f"\n>>> STARTING OPTIMIZER LOOP TASK (seed: {seed_prompt}, iterations: {iterations}) <<<")
        optimizer.optimize(seed_prompt, n_iterations=iterations)
        
        # After optimizer runs, we run the judge spot-check on the baseline scoreboard cache if available,
        # or we just trigger the judge spotcheck from logs
        print("\nRunning judge spotcheck audit...")
        dataset = load_dataset()
        _, cache = main.run_baseline_scoreboard(dataset)
        main.run_judge_spotcheck(cache)
        
        print("\n>>> OPTIMIZER LOOP AND JUDGE SPOT-CHECK COMPLETED SUCCESSFULLY <<<")
    except Exception as e:
        print(f"\n[ERROR] Optimizer run failed: {str(e)}")
    finally:
        state.end_task()


# --- Task Triggers ---

@app.post("/api/run-baseline")
def trigger_baseline(background_tasks: BackgroundTasks):
    if state.is_running:
        raise HTTPException(status_code=400, detail="A background task is already running.")
    state.start_task("baseline")
    background_tasks.add_task(bg_run_baseline)
    return {"status": "started", "task": "baseline"}

@app.post("/api/run-variance")
def trigger_variance(background_tasks: BackgroundTasks):
    if state.is_running:
        raise HTTPException(status_code=400, detail="A background task is already running.")
    state.start_task("variance")
    background_tasks.add_task(bg_run_variance)
    return {"status": "started", "task": "variance"}

@app.post("/api/run-optimizer")
def trigger_optimizer(config: RunOptimizerModel, background_tasks: BackgroundTasks):
    if state.is_running:
        raise HTTPException(status_code=400, detail="A background task is already running.")
    state.start_task("optimizer")
    background_tasks.add_task(bg_run_optimizer, config.seed_prompt, config.iterations)
    return {"status": "started", "task": "optimizer"}


# --- Frontend Static Files Serving ---

STATIC_DIR = SRC_DIR / "static"

@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Static files not generated yet</h1>", status_code=404)
    return FileResponse(index_path)

@app.get("/style.css")
def serve_css():
    css_path = STATIC_DIR / "style.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail="CSS file not found")
    return FileResponse(css_path)

@app.get("/app.js")
def serve_js():
    js_path = STATIC_DIR / "app.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="JS file not found")
    return FileResponse(js_path)
