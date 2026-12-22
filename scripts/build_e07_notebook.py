"""Build E07 Real LLM Coaching Notebook for Kaggle (23 Sections)
================================================================
Upgrades the deterministic-only E07 notebook to include:
- S0: Deterministic baseline (preserved)
- S1/S2/S3: Real LLM inference via HuggingFace Transformers
- Claim extraction from actual generated text
- Evidence-based grounding evaluation (no hardcoded metrics)
- Honest reporting (NOT AVAILABLE where needed)
"""

from __future__ import annotations
import json
from pathlib import Path

BASE_DIR = Path(".")
NOTEBOOK_PATH = BASE_DIR / "e07_mlbb_coaching_kaggle.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [line + "\n" for line in source.split("\n")]}


def build_notebook():
    print("Building E07 Real LLM Coaching Notebook (23 sections)...")
    cells = []

    # ── TITLE ──────────────────────────────────────────────────────
    cells.append(md(
        "# Experiment E07: Real LLM Coaching Generation & Evaluation\n"
        "**Research**: Dynamic Meta-Aware AI Coach for MLBB  \n"
        "**Platform**: Kaggle Notebook (GPU recommended)  \n"
        "**Systems**: S0 Deterministic Baseline · S1 Static RAG + LLM · "
        "S2 Dynamic RAG + LLM · S3 Dynamic Meta-Aware + LLM"
    ))

    # ── 1. ENVIRONMENT SETUP ──────────────────────────────────────
    cells.append(md("## 1. Environment Setup"))
    cells.append(code(
        "import os, sys, subprocess\n"
        "\n"
        "required = ['scipy', 'transformers', 'accelerate', 'sentencepiece']\n"
        "for pkg in required:\n"
        "    try:\n"
        "        __import__(pkg)\n"
        "    except ImportError:\n"
        '        print(f"Installing {pkg}...")\n'
        "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
        "\n"
        "try:\n"
        "    import bitsandbytes\n"
        "except ImportError:\n"
        "    try:\n"
        "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes'])\n"
        "    except Exception:\n"
        "        print('bitsandbytes not available (optional for 4-bit quantization)')\n"
        "\n"
        'print("Environment setup complete.")'
    ))

    # ── 2. CONFIGURATION ──────────────────────────────────────────
    cells.append(md("## 2. Configuration\n"
                     "Central configuration for execution mode, model, generation "
                     "parameters, and Kaggle paths."))
    cells.append(code(
        "import os, random\n"
        "import numpy as np\n"
        "\n"
        "SEED = 42\n"
        "random.seed(SEED)\n"
        "np.random.seed(SEED)\n"
        "try:\n"
        "    import torch\n"
        "    torch.manual_seed(SEED)\n"
        "    if torch.cuda.is_available():\n"
        "        torch.cuda.manual_seed_all(SEED)\n"
        "except ImportError:\n"
        "    pass\n"
        "\n"
        "# === EXECUTION FLAGS ===\n"
        "FAST_DEV_MODE = True       # True = 5 cases for quick validation\n"
        "RUN_REAL_LLM = False       # True = load and run real LLM inference\n"
        "RUN_TRAINING = False       # True = run LoRA fine-tuning (requires GPU)\n"
        "RUN_HUMAN_EVAL = False     # True = generate human evaluation forms\n"
        "\n"
        "# === MODEL CONFIGURATION ===\n"
        'MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"\n'
        "TEMPERATURE = 0.2\n"
        "TOP_P = 0.9\n"
        "MAX_NEW_TOKENS = 256\n"
        "DO_SAMPLE = True\n"
        "\n"
        "# === PATH CONFIGURATION ===\n"
        'KAGGLE_INPUT_DIR = "/kaggle/input/mlbb-coaching-dataset"\n'
        'KAGGLE_WORKING_DIR = "/kaggle/working"\n'
        "\n"
        "if os.path.exists(KAGGLE_WORKING_DIR):\n"
        "    WORKING_DIR = KAGGLE_WORKING_DIR\n"
        "else:\n"
        '    WORKING_DIR = "./results"\n'
        "    os.makedirs(WORKING_DIR, exist_ok=True)\n"
        "\n"
        'print("Configuration:")\n'
        'print(f"  SEED: {SEED}")\n'
        'print(f"  FAST_DEV_MODE: {FAST_DEV_MODE}")\n'
        'print(f"  RUN_REAL_LLM: {RUN_REAL_LLM}")\n'
        'print(f"  RUN_TRAINING: {RUN_TRAINING}")\n'
        'print(f"  MODEL_NAME: {MODEL_NAME}")\n'
        'print(f"  TEMPERATURE: {TEMPERATURE}")\n'
        'print(f"  TOP_P: {TOP_P}")\n'
        'print(f"  MAX_NEW_TOKENS: {MAX_NEW_TOKENS}")\n'
        'print(f"  WORKING_DIR: {WORKING_DIR}")'
    ))

    # ── 3. HARDWARE DETECTION ─────────────────────────────────────
    cells.append(md("## 3. Hardware Detection\n"
                     "Detect GPU, VRAM, and library versions."))
    cells.append(code(
        "import torch\n"
        "\n"
        'print("=" * 50)\n'
        'print("HARDWARE DETECTION")\n'
        'print("=" * 50)\n'
        "cuda_available = torch.cuda.is_available()\n"
        'print(f"CUDA available: {cuda_available}")\n'
        "if cuda_available:\n"
        "    gpu_name = torch.cuda.get_device_name(0)\n"
        "    vram_bytes = torch.cuda.get_device_properties(0).total_mem\n"
        "    vram_gb = vram_bytes / (1024**3)\n"
        '    print(f"GPU: {gpu_name}")\n'
        '    print(f"VRAM: {vram_gb:.1f} GB")\n'
        "else:\n"
        '    gpu_name = "None (CPU only)"\n'
        "    vram_gb = 0\n"
        '    print(f"GPU: {gpu_name}")\n'
        '    print("VRAM: N/A")\n'
        "    if RUN_REAL_LLM:\n"
        '        print("WARNING: RUN_REAL_LLM=True but no GPU detected.")\n'
        '        print("Generation will attempt CPU mode (very slow).")\n'
        'print(f"Torch version: {torch.__version__}")\n'
        "import transformers\n"
        'print(f"Transformers version: {transformers.__version__}")\n'
        'print("=" * 50)'
    ))

    # ── 4. DATASET DISCOVERY ──────────────────────────────────────
    cells.append(md("## 4. Dataset Discovery\n"
                     "Auto-resolve dataset from `/kaggle/input/` or local paths."))
    cells.append(code(
        "import zipfile\n"
        "from pathlib import Path\n"
        "\n"
        "def resolve_dataset_root():\n"
        "    if os.path.exists(KAGGLE_INPUT_DIR):\n"
        '        print(f"Found Kaggle dataset: {KAGGLE_INPUT_DIR}")\n'
        "        return Path(KAGGLE_INPUT_DIR)\n"
        '    if os.path.exists("/kaggle/input"):\n'
        '        for root, _, files in os.walk("/kaggle/input"):\n'
        "            for f in files:\n"
        '                if f.endswith(".zip") and "e07" in f.lower():\n'
        "                    zip_p = os.path.join(root, f)\n"
        '                    extract_to = os.path.join(WORKING_DIR, "extracted")\n'
        '                    print(f"Extracting {zip_p}")\n'
        '                    with zipfile.ZipFile(zip_p, "r") as z:\n'
        "                        z.extractall(extract_to)\n"
        '                    return Path(extract_to) / "e07_training_dataset"\n'
        "    for cand in [\n"
        '        Path("./e07_training_dataset"),\n'
        '        Path("./mlbb_dynamic_dataset"),\n'
        '        Path("../e07_training_dataset"),\n'
        "    ]:\n"
        "        if cand.exists():\n"
        '            print(f"Found local dataset: {cand.resolve()}")\n'
        "            return cand\n"
        '    fallback = Path(WORKING_DIR) / "e07_training_dataset"\n'
        "    fallback.mkdir(parents=True, exist_ok=True)\n"
        "    return fallback\n"
        "\n"
        "DATASET_ROOT = resolve_dataset_root()\n"
        'print(f"DATASET_ROOT: {DATASET_ROOT}")'
    ))

    # ── 5. LOAD E06 ARTIFACTS ─────────────────────────────────────
    cells.append(md("## 5. Load E06 Artifacts\n"
                     "Load all 96 benchmark coaching cases with static and dynamic "
                     "retrieved contexts from E06."))
    cells.append(code(
        "import json\n"
        "import pandas as pd\n"
        "\n"
        "all_cases = []\n"
        "loaded_from = None\n"
        "\n"
        "# Primary: full eval cases (96 records)\n"
        "eval_candidates = [\n"
        '    Path("mlbb_dynamic_dataset/processed/e07_coaching_eval_cases.json"),\n'
        '    DATASET_ROOT / "mlbb_dynamic_dataset" / "processed" / "e07_coaching_eval_cases.json",\n'
        "]\n"
        "for cand in eval_candidates:\n"
        "    if cand.exists():\n"
        '        with open(cand, "r", encoding="utf-8") as f:\n'
        "            all_cases = json.load(f)\n"
        "        loaded_from = str(cand)\n"
        "        break\n"
        "\n"
        "# Fallback: merge splits\n"
        "if not all_cases:\n"
        '    for sp_name in ["train", "validation", "test"]:\n'
        '        sp = DATASET_ROOT / sp_name / f"{sp_name}.json"\n'
        "        if sp.exists():\n"
        '            with open(sp, "r", encoding="utf-8") as f:\n'
        "                all_cases.extend(json.load(f))\n"
        "    loaded_from = str(DATASET_ROOT)\n"
        "\n"
        "# Normalize keys\n"
        "for c in all_cases:\n"
        '    if "query_id" in c and "id" not in c:\n'
        '        c["id"] = c["query_id"]\n'
        '    if "dynamic_context" not in c and "context" in c:\n'
        '        c["dynamic_context"] = c["context"]\n'
        '    if "query_type" in c and "category" not in c:\n'
        '        c["category"] = c["query_type"]\n'
        "\n"
        'print(f"Loaded {len(all_cases)} benchmark cases from: {loaded_from}")\n'
        "\n"
        "if FAST_DEV_MODE:\n"
        "    eval_cases = all_cases[:5]\n"
        '    print(f"FAST_DEV_MODE: Using {len(eval_cases)} cases")\n'
        "else:\n"
        "    eval_cases = all_cases\n"
        '    print(f"Full mode: Using all {len(eval_cases)} cases")\n'
        "\n"
        "df_preview = pd.DataFrame([{\n"
        '    "id": c.get("id"), "category": c.get("category"),\n'
        '    "patch": c["target_patch"], "date": c["query_date"],\n'
        '    "n_dyn": len(c.get("dynamic_context", [])),\n'
        '    "n_stat": len(c.get("static_context", [])),\n'
        "} for c in eval_cases])\n"
        "print(df_preview.to_string(index=False))"
    ))

    # ── 6. VALIDATE DATASET ───────────────────────────────────────
    cells.append(md("## 6. Validate Dataset\n"
                     "Quality assertions: zero duplicate IDs, zero missing fields, "
                     "zero temporal leakage in dynamic context."))
    cells.append(code(
        'print("Running Dataset Quality Assertions...")\n'
        "errors = []\n"
        'ids = [c.get("id") for c in eval_cases]\n'
        "if len(ids) != len(set(ids)):\n"
        '    errors.append(f"Duplicate IDs: {len(ids) - len(set(ids))}")\n'
        "for c in eval_cases:\n"
        '    if not c.get("query") or not c.get("target_patch"):\n'
        """        errors.append(f"Missing fields in {c.get('id')}")\n"""
        '    for doc in c.get("dynamic_context", []):\n'
        """        if doc.get("date", "") > c.get("query_date", "9999"):\n"""
        """            errors.append(f"Temporal leak: {c.get('id')}")\n"""
        "if errors:\n"
        "    for e in errors[:5]:\n"
        '        print(f"[FAIL] {e}")\n'
        '    raise AssertionError(f"{len(errors)} quality errors")\n'
        'print(f"[PASS] All {len(eval_cases)} cases passed quality checks")'
    ))

    # ── 7. LOAD DETERMINISTIC BASELINE (S0) ───────────────────────
    cells.append(md("## 7. Load Deterministic Baseline (S0)\n"
                     "S0 is a rule-based template generator. **NOT an LLM.** "
                     "Kept as pipeline validation baseline."))
    cells.append(code(
        "import time\n"
        "\n"
        "class DeterministicCoachingEngine:\n"
        "    def generate(self, query, context_items, target_patch):\n"
        "        if not context_items:\n"
        '            return "Insufficient evidence for the requested patch."\n'
        "        doc_refs = [d.get('document_id', 'unknown') for d in context_items]\n"
        "        snippets = [d.get('text', '')[:100] for d in context_items[:2]]\n"
        "        return (\n"
        '            f"Coaching (Patch {target_patch}): "\n'
        """            f"Based on [{', '.join(doc_refs)}]. "\n"""
        """            f"Evidence: {' | '.join(snippets)}... "\n"""
        '            f"Follow Patch {target_patch} meta dynamics."\n'
        "        )\n"
        "\n"
        "s0_engine = DeterministicCoachingEngine()\n"
        "s0_results = []\n"
        "for case in eval_cases:\n"
        "    cid = case.get('id')\n"
        '    for sys_tag, ctx_key in [("S0_Static", "static_context"), ("S0_Dynamic", "dynamic_context")]:\n'
        "        ctx = case.get(ctx_key, [])\n"
        "        t0 = time.time()\n"
        "        ans = s0_engine.generate(case['query'], ctx, case['target_patch'])\n"
        "        t1 = time.time()\n"
        "        s0_results.append({\n"
        '            "case_id": cid, "system": sys_tag, "answer": ans,\n'
        '            "generation_time": t1 - t0, "model_name": "DeterministicEngine",\n'
        '            "target_patch": case["target_patch"], "query_date": case["query_date"],\n'
        "        })\n"
        "\n"
        'print(f"S0 Baseline: {len(s0_results)} deterministic responses generated")\n'
        'print("NOTE: S0 is NOT an LLM. It is a rule-based template generator.")'
    ))

    # ── 8. LOAD REAL LLM ──────────────────────────────────────────
    cells.append(md("## 8. Load Real LLM\n"
                     "Load `Qwen/Qwen2.5-1.5B-Instruct` via HuggingFace Transformers. "
                     "Requires GPU for practical inference speed."))
    cells.append(code(
        "real_llm_loaded = False\n"
        "tokenizer = None\n"
        "model = None\n"
        "\n"
        "if RUN_REAL_LLM:\n"
        "    try:\n"
        "        from transformers import AutoTokenizer, AutoModelForCausalLM\n"
        '        print(f"Loading tokenizer: {MODEL_NAME}...")\n'
        "        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)\n"
        "        if tokenizer.pad_token is None:\n"
        "            tokenizer.pad_token = tokenizer.eos_token\n"
        "\n"
        '        print(f"Loading model: {MODEL_NAME}...")\n'
        "        load_dtype = torch.float16 if torch.cuda.is_available() else torch.float32\n"
        '        device_map = "auto" if torch.cuda.is_available() else None\n'
        "        model = AutoModelForCausalLM.from_pretrained(\n"
        "            MODEL_NAME, torch_dtype=load_dtype,\n"
        "            device_map=device_map, trust_remote_code=True\n"
        "        )\n"
        "        model.eval()\n"
        "        real_llm_loaded = True\n"
        "        device = next(model.parameters()).device\n"
        "        n_params = sum(p.numel() for p in model.parameters()) / 1e6\n"
        '        print(f"Model loaded on: {device}")\n'
        '        print(f"Parameters: {n_params:.0f}M")\n'
        '        print(f"Dtype: {load_dtype}")\n'
        "    except Exception as e:\n"
        '        print(f"ERROR loading model: {e}")\n'
        '        print("Real LLM generation will be skipped.")\n'
        "        real_llm_loaded = False\n"
        "else:\n"
        '    print("RUN_REAL_LLM = False. Model loading skipped.")\n'
        '    print("Set RUN_REAL_LLM = True to enable real LLM inference.")\n'
        "\n"
        'print(f"\\nReal LLM loaded: {real_llm_loaded}")'
    ))

    # ── 9. BUILD S1 PROMPT ────────────────────────────────────────
    cells.append(md("## 9. Build S1 Prompt (Static RAG + Real LLM)\n"
                     "Standard prompt with unconstrained static context."))
    cells.append(code(
        "S1_SYSTEM = (\n"
        '    "You are an MLBB coaching assistant.\\n"\n'
        '    "\\n"\n'
        '    "Rules:\\n"\n'
        '    "1. Answer the user using the supplied evidence.\\n"\n'
        '    "2. Do not invent facts.\\n"\n'
        '    "3. Provide actionable coaching.\\n"\n'
        '    "4. Cite evidence IDs.\\n"\n'
        '    "5. Keep the answer concise.\\n"\n'
        '    "6. If evidence is insufficient, state uncertainty."\n'
        ")\n"
        "\n"
        "def build_s1_messages(case):\n"
        '    ctx = case.get("static_context", [])\n'
        "    ctx_parts = []\n"
        "    for d in ctx:\n"
        """        ctx_parts.append(f"[{d['document_id']}]: {d['text']}")\n"""
        '    ctx_str = "\\n\\n".join(ctx_parts)\n'
        '    user_msg = f"Query: {case[\'query\']}\\n\\nEvidence:\\n{ctx_str}"\n'
        "    return [\n"
        '        {"role": "system", "content": S1_SYSTEM},\n'
        '        {"role": "user", "content": user_msg}\n'
        "    ]\n"
        "\n"
        "if eval_cases:\n"
        "    s1_msgs = build_s1_messages(eval_cases[0])\n"
        '    print("S1 Prompt Preview (first case):")\n'
        '    print(f"  System: {s1_msgs[0][\'content\'][:80]}...")\n'
        '    print(f"  User (first 200 chars): {s1_msgs[1][\'content\'][:200]}...")'
    ))

    # ── 10. BUILD S2 PROMPT ───────────────────────────────────────
    cells.append(md("## 10. Build S2 Prompt (Dynamic RAG + Real LLM)\n"
                     "Grounded prompt with patch and date constraints using "
                     "dynamic context."))
    cells.append(code(
        "S2_SYSTEM = (\n"
        '    "You are an MLBB coaching assistant with strict temporal and patch constraints.\\n"\n'
        '    "\\n"\n'
        '    "Rules:\\n"\n'
        '    "1. Only use evidence available by the decision date.\\n"\n'
        '    "2. Prioritize target patch evidence.\\n"\n'
        '    "3. Do not use future information.\\n"\n'
        '    "4. Do not invent gameplay facts.\\n"\n'
        '    "5. Cite evidence IDs.\\n"\n'
        '    "6. State uncertainty if evidence is insufficient."\n'
        ")\n"
        "\n"
        "def build_s2_messages(case):\n"
        '    ctx = case.get("dynamic_context", [])\n'
        "    ctx_parts = []\n"
        "    for d in ctx:\n"
        """        ctx_parts.append(f"[{d['document_id']}]: {d['text']}")\n"""
        '    ctx_str = "\\n\\n".join(ctx_parts)\n'
        "    user_msg = (\n"
        """        f"Target Patch: {case['target_patch']}\\n"\n"""
        """        f"Decision Date: {case['query_date']}\\n\\n"\n"""
        """        f"Query: {case['query']}\\n\\n"\n"""
        '        f"Evidence:\\n{ctx_str}"\n'
        "    )\n"
        "    return [\n"
        '        {"role": "system", "content": S2_SYSTEM},\n'
        '        {"role": "user", "content": user_msg}\n'
        "    ]\n"
        "\n"
        "if eval_cases:\n"
        "    s2_msgs = build_s2_messages(eval_cases[0])\n"
        '    print("S2 Prompt Preview (first case):")\n'
        '    print(f"  User (first 200 chars): {s2_msgs[1][\'content\'][:200]}...")'
    ))

    # ── 11. BUILD S3 PROMPT ───────────────────────────────────────
    cells.append(md("## 11. Build S3 Prompt (Dynamic Meta-Aware + Real LLM)\n"
                     "Metadata-aware prompt with per-document provenance tags."))
    cells.append(code(
        "S3_SYSTEM = (\n"
        '    "You are an MLBB coaching assistant with explicit evidence provenance awareness.\\n"\n'
        '    "\\n"\n'
        '    "Rules:\\n"\n'
        '    "1. Evidence after Decision Date is invalid.\\n"\n'
        '    "2. Evidence from another patch should not override target-patch evidence.\\n"\n'
        '    "3. Prefer same-patch evidence.\\n"\n'
        '    "4. Respect evidence provenance.\\n"\n'
        '    "5. Never invent a patch change.\\n"\n'
        '    "6. Cite evidence IDs.\\n"\n'
        '    "7. If evidence conflicts, explain the conflict.\\n"\n'
        '    "8. If evidence is insufficient, say so."\n'
        ")\n"
        "\n"
        "def build_s3_messages(case):\n"
        '    ctx = case.get("dynamic_context", [])\n'
        "    ctx_parts = []\n"
        "    for d in ctx:\n"
        "        header = (\n"
        """            f"[DOCUMENT]\\n"\n"""
        """            f"ID: {d['document_id']}\\n"\n"""
        """            f"Patch: {d.get('patch', 'unknown')}\\n"\n"""
        """            f"Date: {d.get('date', 'unknown')}\\n"\n"""
        """            f"Source: {d.get('source', 'unknown')}\\n"\n"""
        """            f"Source Type: {d.get('source_type', 'unknown')}\\n\\n"\n"""
        """            f"{d['text']}"\n"""
        "        )\n"
        "        ctx_parts.append(header)\n"
        '    ctx_str = "\\n\\n---\\n\\n".join(ctx_parts)\n'
        "    user_msg = (\n"
        '        f"SYSTEM PROVENANCE & PATCH CONSTRAINTS\\n"\n'
        """        f"Target Patch: {case['target_patch']}\\n"\n"""
        """        f"Decision Date: {case['query_date']}\\n\\n"\n"""
        """        f"Query: {case['query']}\\n\\n"\n"""
        '        f"{ctx_str}"\n'
        "    )\n"
        "    return [\n"
        '        {"role": "system", "content": S3_SYSTEM},\n'
        '        {"role": "user", "content": user_msg}\n'
        "    ]\n"
        "\n"
        "if eval_cases:\n"
        "    s3_msgs = build_s3_messages(eval_cases[0])\n"
        '    print("S3 Prompt Preview (first case):")\n'
        '    print(f"  User (first 300 chars): {s3_msgs[1][\'content\'][:300]}...")'
    ))

    # ── 12. REAL LLM GENERATION ───────────────────────────────────
    cells.append(md("## 12. Real LLM Generation\n"
                     "Execute actual `model.generate()` inference for S1, S2, S3 "
                     "across all evaluation cases."))
    cells.append(code(
        "import time\n"
        "\n"
        "real_llm_results = []\n"
        "generation_executed = False\n"
        "\n"
        "if RUN_REAL_LLM and real_llm_loaded:\n"
        '    print("=" * 50)\n'
        '    print("REAL LLM GENERATION")\n'
        '    print("=" * 50)\n'
        "\n"
        "    systems = [\n"
        '        ("S1_Static_RAG", build_s1_messages, "static_context"),\n'
        '        ("S2_Dynamic_RAG", build_s2_messages, "dynamic_context"),\n'
        '        ("S3_Dynamic_Meta_Aware", build_s3_messages, "dynamic_context"),\n'
        "    ]\n"
        "    total_gen = len(eval_cases) * len(systems)\n"
        "    gen_count = 0\n"
        "\n"
        "    for case in eval_cases:\n"
        "        cid = case.get('id')\n"
        "        for sys_name, msg_builder, ctx_key in systems:\n"
        "            gen_count += 1\n"
        "            messages = msg_builder(case)\n"
        "\n"
        "            # Apply chat template\n"
        "            try:\n"
        "                prompt_text = tokenizer.apply_chat_template(\n"
        "                    messages, tokenize=False, add_generation_prompt=True\n"
        "                )\n"
        "            except Exception:\n"
        "                # Fallback: manual concatenation\n"
        '                prompt_text = messages[0]["content"] + "\\n\\n" + messages[1]["content"]\n'
        "\n"
        "            inputs = tokenizer(\n"
        '                [prompt_text], return_tensors="pt",\n'
        "                truncation=True, max_length=2048\n"
        "            )\n"
        "            if torch.cuda.is_available():\n"
        "                inputs = {k: v.to(model.device) for k, v in inputs.items()}\n"
        "\n"
        "            t_start = time.time()\n"
        "            with torch.no_grad():\n"
        "                output_ids = model.generate(\n"
        "                    **inputs,\n"
        "                    max_new_tokens=MAX_NEW_TOKENS,\n"
        "                    temperature=TEMPERATURE,\n"
        "                    top_p=TOP_P,\n"
        "                    do_sample=DO_SAMPLE,\n"
        "                )\n"
        "            t_end = time.time()\n"
        "\n"
        '            input_len = inputs["input_ids"].shape[1]\n'
        "            answer = tokenizer.decode(\n"
        "                output_ids[0][input_len:], skip_special_tokens=True\n"
        "            ).strip()\n"
        "\n"
        "            evidence_ids = [d.get('document_id', '') for d in case.get(ctx_key, [])]\n"
        "            real_llm_results.append({\n"
        '                "case_id": cid,\n'
        '                "system": sys_name,\n'
        '                "query": case["query"],\n'
        '                "target_patch": case["target_patch"],\n'
        '                "query_date": case["query_date"],\n'
        '                "answer": answer,\n'
        '                "prompt": prompt_text[:500],\n'
        '                "evidence_ids": ";".join(evidence_ids),\n'
        '                "model_name": MODEL_NAME,\n'
        '                "temperature": TEMPERATURE,\n'
        '                "top_p": TOP_P,\n'
        '                "max_new_tokens": MAX_NEW_TOKENS,\n'
        '                "generation_time": t_end - t_start,\n'
        "            })\n"
        "\n"
        "            if gen_count <= 3 or gen_count % 10 == 0:\n"
        '                print(f"[{gen_count}/{total_gen}] {sys_name} | {cid} | {t_end - t_start:.1f}s")\n'
        '                print(f"  Answer: {answer[:120]}...")\n'
        "\n"
        "    generation_executed = True\n"
        '    print(f"\\nReal LLM generation complete: {len(real_llm_results)} answers")\n'
        "else:\n"
        '    print("Real LLM generation skipped.")\n'
        '    print("Only S0 deterministic baseline is available.")\n'
        "\n"
        'print(f"\\n{\'=\' * 50}")\n'
        'print("REAL LLM EXECUTION SUMMARY")\n'
        'print(f"{\'=\' * 50}")\n'
        'print(f"Model: {MODEL_NAME if RUN_REAL_LLM else \'N/A\'}")\n'
        'print(f"Device: {str(next(model.parameters()).device) if model else \'N/A\'}")\n'
        'print(f"Cases: {len(eval_cases)}")\n'
        'print(f"Actual model generations: {len(real_llm_results)}")\n'
        'print(f"Deterministic baseline generations: {len(s0_results)}")\n'
        'print(f"Real LLM forward/generation executed: {\'YES\' if generation_executed else \'NO\'}")'
    ))

    # ── 13. SAVE GENERATION RESULTS ───────────────────────────────
    cells.append(md("## 13. Save Generation Results\n"
                     "Export real LLM generation results to CSV and JSONL."))
    cells.append(code(
        "from pathlib import Path\n"
        "import json\n"
        "\n"
        "if real_llm_results:\n"
        "    # CSV\n"
        "    df_gen = pd.DataFrame(real_llm_results)\n"
        '    csv_path = Path(WORKING_DIR) / "e07_real_llm_generation_results.csv"\n'
        "    df_gen.to_csv(csv_path, index=False, encoding='utf-8')\n"
        '    print(f"Saved CSV: {csv_path} ({len(df_gen)} rows)")\n'
        "\n"
        "    # JSONL\n"
        '    jsonl_path = Path(WORKING_DIR) / "e07_real_llm_generation_results.jsonl"\n'
        '    with open(jsonl_path, "w", encoding="utf-8") as f:\n'
        "        for r in real_llm_results:\n"
        "            f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n"
        '    print(f"Saved JSONL: {jsonl_path}")\n'
        "else:\n"
        '    print("No real LLM results to save. Run with RUN_REAL_LLM=True.")'
    ))

    # ── 14. CLAIM EXTRACTION ──────────────────────────────────────
    cells.append(md("## 14. Claim Extraction\n"
                     "Extract atomic claims from generated answers using "
                     "linguistic sentence and numbered-point splitting."))
    cells.append(code(
        "import re\n"
        "\n"
        "def extract_claims(text):\n"
        "    if not text or not text.strip():\n"
        "        return []\n"
        "    claims = []\n"
        "    # Try numbered points (1. ... 2. ... etc.)\n"
        "    numbered = re.split(r'\\n\\s*\\d+[\\.):]\\s*', text)\n"
        "    if len(numbered) >= 2:\n"
        "        for chunk in numbered:\n"
        "            chunk = chunk.strip()\n"
        "            if len(chunk) > 15:\n"
        "                claims.append(chunk)\n"
        "    if not claims:\n"
        "        # Fall back to sentence splitting\n"
        "        sentences = re.split(r'(?<=[.!?])\\s+', text)\n"
        "        for s in sentences:\n"
        "            s = s.strip()\n"
        "            if len(s) > 15:\n"
        "                claims.append(s)\n"
        "    if not claims and len(text.strip()) > 15:\n"
        "        claims = [text.strip()]\n"
        "    return claims\n"
        "\n"
        "# Extract claims from all real LLM results\n"
        "all_claims = []\n"
        "results_to_eval = real_llm_results if real_llm_results else s0_results\n"
        "source_label = 'Real LLM' if real_llm_results else 'S0 Deterministic'\n"
        "\n"
        "for r in results_to_eval:\n"
        "    claims = extract_claims(r['answer'])\n"
        "    for i, claim in enumerate(claims):\n"
        "        all_claims.append({\n"
        "            'case_id': r['case_id'],\n"
        "            'system': r['system'],\n"
        "            'claim_id': f\"{r['case_id']}_{r['system']}_C{i+1:02d}\",\n"
        "            'claim_text': claim,\n"
        "            'target_patch': r['target_patch'],\n"
        "            'query_date': r['query_date'],\n"
        "        })\n"
        "\n"
        "df_claims = pd.DataFrame(all_claims)\n"
        'print(f"Extracted {len(all_claims)} claims from {len(results_to_eval)} answers ({source_label})")\n'
        "if not df_claims.empty:\n"
        "    print(df_claims.groupby('system')['claim_id'].count().to_string())"
    ))

    # ── 15. GROUNDING EVALUATION ──────────────────────────────────
    cells.append(md("## 15. Grounding Evaluation\n"
                     "Compute grounding status per claim via token-overlap "
                     "matching against evidence texts."))
    cells.append(code(
        "import re\n"
        "\n"
        "def tokenize_simple(text):\n"
        "    return set(w.lower() for w in re.findall(r'\\b\\w{3,}\\b', text))\n"
        "\n"
        "def compute_grounding(claim_text, evidence_texts, thr_sup=0.35, thr_part=0.15):\n"
        "    claim_tok = tokenize_simple(claim_text)\n"
        "    if not claim_tok:\n"
        '        return "UNSUPPORTED", 0.0\n'
        "    best = 0.0\n"
        "    for ev in evidence_texts:\n"
        "        ev_tok = tokenize_simple(ev)\n"
        "        if ev_tok:\n"
        "            overlap = len(claim_tok & ev_tok) / len(claim_tok)\n"
        "            best = max(best, overlap)\n"
        "    if best >= thr_sup:\n"
        '        return "SUPPORTED", best\n'
        "    elif best >= thr_part:\n"
        '        return "PARTIALLY_SUPPORTED", best\n'
        "    else:\n"
        '        return "UNSUPPORTED", best\n'
        "\n"
        "# Build case->context lookup\n"
        "case_ctx_map = {}\n"
        "for c in eval_cases:\n"
        "    cid = c.get('id')\n"
        "    case_ctx_map[cid] = {\n"
        "        'static_context': [d.get('text', '') for d in c.get('static_context', [])],\n"
        "        'dynamic_context': [d.get('text', '') for d in c.get('dynamic_context', [])],\n"
        "    }\n"
        "\n"
        "# Evaluate each claim\n"
        "grounding_results = []\n"
        "for _, row in df_claims.iterrows():\n"
        "    cid = row['case_id']\n"
        "    sys_name = row['system']\n"
        "    # Pick correct context based on system\n"
        "    if 'Static' in sys_name or 'S1' in sys_name or 'S0_Static' in sys_name:\n"
        "        ev_texts = case_ctx_map.get(cid, {}).get('static_context', [])\n"
        "    else:\n"
        "        ev_texts = case_ctx_map.get(cid, {}).get('dynamic_context', [])\n"
        "    status, score = compute_grounding(row['claim_text'], ev_texts)\n"
        "    grounding_results.append({\n"
        "        'claim_id': row['claim_id'],\n"
        "        'case_id': cid,\n"
        "        'system': sys_name,\n"
        "        'status': status,\n"
        "        'overlap_score': round(score, 4),\n"
        "    })\n"
        "\n"
        "df_grounding = pd.DataFrame(grounding_results)\n"
        'print("Grounding Evaluation Results:")\n'
        "if not df_grounding.empty:\n"
        "    print(df_grounding.groupby(['system', 'status']).size().unstack(fill_value=0).to_string())"
    ))

    # ── 16. HALLUCINATION EVALUATION ──────────────────────────────
    cells.append(md("## 16. Hallucination Evaluation\n"
                     "Compute hallucination rate = N_unsupported / N_total_claims."))
    cells.append(code(
        "eval_metrics = []\n"
        "\n"
        "if not df_grounding.empty:\n"
        "    for sys_name in df_grounding['system'].unique():\n"
        "        sys_df = df_grounding[df_grounding['system'] == sys_name]\n"
        "        n_total = len(sys_df)\n"
        "        n_sup = len(sys_df[sys_df['status'] == 'SUPPORTED'])\n"
        "        n_part = len(sys_df[sys_df['status'] == 'PARTIALLY_SUPPORTED'])\n"
        "        n_unsup = len(sys_df[sys_df['status'] == 'UNSUPPORTED'])\n"
        "        grounding_ratio = (n_sup + 0.5 * n_part) / n_total if n_total > 0 else 0.0\n"
        "        halluc_ratio = n_unsup / n_total if n_total > 0 else 0.0\n"
        "        eval_metrics.append({\n"
        "            'system': sys_name,\n"
        "            'total_claims': n_total,\n"
        "            'supported': n_sup,\n"
        "            'partially_supported': n_part,\n"
        "            'unsupported': n_unsup,\n"
        "            'grounding_ratio': round(grounding_ratio, 4),\n"
        "            'hallucination_ratio': round(halluc_ratio, 4),\n"
        "        })\n"
        "\n"
        "df_metrics = pd.DataFrame(eval_metrics)\n"
        'print("Grounding & Hallucination Summary:")\n'
        "if not df_metrics.empty:\n"
        "    print(df_metrics.to_string(index=False))\n"
        "else:\n"
        '    print("No evaluation data available.")'
    ))

    # ── 17. PATCH/TEMPORAL EVALUATION ─────────────────────────────
    cells.append(md("## 17. Patch & Temporal Consistency Evaluation\n"
                     "Evaluate from actual generated answers, not retrieval metadata."))
    cells.append(code(
        "import re\n"
        "\n"
        "ALL_PATCHES = ['1.7.44','1.8.20','1.8.30','1.8.44','1.8.84','1.9.20','1.9.32','2.1.88','2.1.95']\n"
        "\n"
        "def eval_patch_consistency(answer, target_patch):\n"
        "    mentioned = [p for p in ALL_PATCHES if p in answer]\n"
        "    if not mentioned:\n"
        "        return 0.5  # Neutral: no patch mentioned\n"
        "    if target_patch in mentioned:\n"
        "        wrong = [p for p in mentioned if p != target_patch]\n"
        "        return 1.0 if not wrong else 0.5\n"
        "    return 0.0  # Only wrong patches\n"
        "\n"
        "def eval_temporal_consistency(answer, query_date):\n"
        "    dates_found = re.findall(r'20\\d{2}-\\d{2}-\\d{2}', answer)\n"
        "    if not dates_found:\n"
        "        return 1.0  # No dates → no violation\n"
        "    future = sum(1 for d in dates_found if d > query_date)\n"
        "    return 1.0 - (future / len(dates_found))\n"
        "\n"
        "# Compute per-case patch/temporal metrics\n"
        "pt_results = []\n"
        "for r in results_to_eval:\n"
        "    patch_cons = eval_patch_consistency(r['answer'], r['target_patch'])\n"
        "    temp_cons = eval_temporal_consistency(r['answer'], r['query_date'])\n"
        "    pt_results.append({\n"
        "        'case_id': r['case_id'],\n"
        "        'system': r['system'],\n"
        "        'patch_consistency': round(patch_cons, 4),\n"
        "        'temporal_consistency': round(temp_cons, 4),\n"
        "    })\n"
        "\n"
        "df_pt = pd.DataFrame(pt_results)\n"
        'print("Patch & Temporal Consistency per System:")\n'
        "if not df_pt.empty:\n"
        "    print(df_pt.groupby('system')[['patch_consistency', 'temporal_consistency']].mean().to_string())"
    ))

    # ── 18. HUMAN EVALUATION TEMPLATE ─────────────────────────────
    cells.append(md("## 18. Human Evaluation Template\n"
                     "Generate evaluation template with actual LLM answers "
                     "for expert human scoring. All scores initialized to "
                     "`NOT YET EVALUATED`."))
    cells.append(code(
        "human_eval_rows = []\n"
        "for r in results_to_eval:\n"
        "    human_eval_rows.append({\n"
        '        "evaluator_id": "NOT_ASSIGNED",\n'
        "        'case_id': r['case_id'],\n"
        "        'system': r['system'],\n"
        "        'query': r.get('query', ''),\n"
        "        'target_patch': r['target_patch'],\n"
        "        'query_date': r['query_date'],\n"
        "        'answer': r['answer'][:500],\n"
        "        'model_name': r.get('model_name', 'N/A'),\n"
        '        "correctness": "NOT YET EVALUATED",\n'
        '        "grounding": "NOT YET EVALUATED",\n'
        '        "usefulness": "NOT YET EVALUATED",\n'
        '        "patch_consistency": "NOT YET EVALUATED",\n'
        '        "temporal_consistency": "NOT YET EVALUATED",\n'
        '        "notes": "",\n'
        "    })\n"
        "\n"
        "df_human = pd.DataFrame(human_eval_rows)\n"
        'human_path = Path(WORKING_DIR) / "e07_human_evaluation_template.csv"\n'
        "df_human.to_csv(human_path, index=False, encoding='utf-8')\n"
        'print(f"Human Evaluation Template: {human_path} ({len(df_human)} rows)")\n'
        'print("Usefulness: NOT YET EVALUATED (requires human evaluation panel)")'
    ))

    # ── 19. STATISTICAL ANALYSIS ──────────────────────────────────
    cells.append(md("## 19. Statistical Analysis\n"
                     "Paired Wilcoxon signed-rank tests on metrics with real "
                     "observations only."))
    cells.append(code(
        "from scipy.stats import wilcoxon\n"
        "\n"
        "stat_results = []\n"
        "\n"
        "if not df_grounding.empty and generation_executed:\n"
        "    # Compute per-case grounding ratio for each system\n"
        "    per_case_grounding = df_grounding.copy()\n"
        "    per_case_grounding['is_supported'] = per_case_grounding['status'].isin(['SUPPORTED', 'PARTIALLY_SUPPORTED']).astype(float)\n"
        "    case_sys_grounding = per_case_grounding.groupby(['case_id', 'system'])['is_supported'].mean().reset_index()\n"
        "    case_sys_grounding.columns = ['case_id', 'system', 'grounding_ratio']\n"
        "\n"
        "    # Pivot for paired comparison\n"
        "    pivot = case_sys_grounding.pivot(index='case_id', columns='system', values='grounding_ratio').dropna()\n"
        "\n"
        "    comparisons = [\n"
        "        ('S1_Static_RAG', 'S2_Dynamic_RAG', 'Grounding: S2 vs S1'),\n"
        "        ('S2_Dynamic_RAG', 'S3_Dynamic_Meta_Aware', 'Grounding: S3 vs S2'),\n"
        "    ]\n"
        "    for col_a, col_b, label in comparisons:\n"
        "        if col_a in pivot.columns and col_b in pivot.columns:\n"
        "            a_vals = pivot[col_a].values\n"
        "            b_vals = pivot[col_b].values\n"
        "            diff = b_vals - a_vals\n"
        "            if not np.all(diff == 0) and len(diff) >= 5:\n"
        "                try:\n"
        "                    res = wilcoxon(b_vals, a_vals, alternative='greater')\n"
        "                    stat_results.append({\n"
        "                        'comparison': label,\n"
        "                        'n_pairs': len(diff),\n"
        "                        'statistic': round(res.statistic, 4),\n"
        "                        'p_value': round(res.pvalue, 6),\n"
        "                        'significant': res.pvalue < 0.05,\n"
        "                    })\n"
        "                except Exception as e:\n"
        '                    print(f"Wilcoxon error for {label}: {e}")\n'
        "            else:\n"
        '                print(f"Skipping {label}: insufficient variance or pairs ({len(diff)} pairs)")\n'
        "\n"
        "    # Patch consistency test\n"
        "    if not df_pt.empty:\n"
        "        pt_pivot = df_pt.pivot(index='case_id', columns='system', values='patch_consistency').dropna()\n"
        "        for col_a, col_b, label in [\n"
        "            ('S1_Static_RAG', 'S2_Dynamic_RAG', 'Patch Consistency: S2 vs S1'),\n"
        "        ]:\n"
        "            if col_a in pt_pivot.columns and col_b in pt_pivot.columns:\n"
        "                a = pt_pivot[col_a].values\n"
        "                b = pt_pivot[col_b].values\n"
        "                diff = b - a\n"
        "                if not np.all(diff == 0) and len(diff) >= 5:\n"
        "                    try:\n"
        "                        res = wilcoxon(b, a, alternative='greater')\n"
        "                        stat_results.append({\n"
        "                            'comparison': label,\n"
        "                            'n_pairs': len(diff),\n"
        "                            'statistic': round(res.statistic, 4),\n"
        "                            'p_value': round(res.pvalue, 6),\n"
        "                            'significant': res.pvalue < 0.05,\n"
        "                        })\n"
        "                    except Exception as e:\n"
        '                        print(f"Wilcoxon error: {e}")\n'
        "\n"
        "df_stat = pd.DataFrame(stat_results)\n"
        'print("Statistical Significance Results:")\n'
        "if not df_stat.empty:\n"
        "    print(df_stat.to_string(index=False))\n"
        "else:\n"
        '    print("No statistical tests could be run (insufficient data or no real LLM results).")\n'
        '    print("NOTE: Usefulness significance test requires human evaluation data.")'
    ))

    # ── 20. LATENCY ANALYSIS ──────────────────────────────────────
    cells.append(md("## 20. Latency Analysis\n"
                     "Benchmark generation latency across systems."))
    cells.append(code(
        "if real_llm_results:\n"
        "    df_lat = pd.DataFrame(real_llm_results)\n"
        "    lat_summary = df_lat.groupby('system')['generation_time'].agg(\n"
        "        ['mean', 'median', 'std', 'count']\n"
        "    ).round(3).reset_index()\n"
        "    lat_summary.columns = ['system', 'mean_sec', 'median_sec', 'std_sec', 'count']\n"
        '    print("Latency Benchmark (Real LLM):")\n'
        "    print(lat_summary.to_string(index=False))\n"
        "else:\n"
        '    print("Latency: N/A (no real LLM results)")'
    ))

    # ── 21. VISUALIZATION ─────────────────────────────────────────
    cells.append(md("## 21. Visualization\n"
                     "Comparative charts (Matplotlib only — no seaborn)."))
    cells.append(code(
        "import matplotlib.pyplot as plt\n"
        "\n"
        "fig, axes = plt.subplots(1, 3, figsize=(16, 5))\n"
        "\n"
        "# Data preparation\n"
        "if not df_metrics.empty:\n"
        "    systems = df_metrics['system'].values\n"
        "    grounding = df_metrics['grounding_ratio'].values\n"
        "    halluc = df_metrics['hallucination_ratio'].values\n"
        "else:\n"
        '    systems = ["No Data"]\n'
        "    grounding = [0]\n"
        "    halluc = [0]\n"
        "\n"
        "# Plot 1: Grounding & Hallucination\n"
        "ax1 = axes[0]\n"
        "x = np.arange(len(systems))\n"
        "w = 0.35\n"
        "ax1.bar(x - w/2, grounding, w, label='Grounding', color='#27ae60')\n"
        "ax1.bar(x + w/2, halluc, w, label='Hallucination', color='#e74c3c')\n"
        "ax1.set_xticks(x)\n"
        "ax1.set_xticklabels(systems, rotation=20, ha='right', fontsize=8)\n"
        "ax1.set_ylim(0, 1.15)\n"
        "ax1.set_title('Grounding & Hallucination', fontweight='bold')\n"
        "ax1.legend(fontsize=8)\n"
        "\n"
        "# Plot 2: Patch & Temporal Consistency\n"
        "ax2 = axes[1]\n"
        "if not df_pt.empty:\n"
        "    pt_means = df_pt.groupby('system')[['patch_consistency', 'temporal_consistency']].mean()\n"
        "    pt_sys = pt_means.index.values\n"
        "    x2 = np.arange(len(pt_sys))\n"
        "    ax2.bar(x2 - w/2, pt_means['patch_consistency'].values, w, label='Patch', color='#3498db')\n"
        "    ax2.bar(x2 + w/2, pt_means['temporal_consistency'].values, w, label='Temporal', color='#2ecc71')\n"
        "    ax2.set_xticks(x2)\n"
        "    ax2.set_xticklabels(pt_sys, rotation=20, ha='right', fontsize=8)\n"
        "ax2.set_ylim(0, 1.15)\n"
        "ax2.set_title('Patch & Temporal Consistency', fontweight='bold')\n"
        "ax2.legend(fontsize=8)\n"
        "\n"
        "# Plot 3: Claims Distribution\n"
        "ax3 = axes[2]\n"
        "if not df_metrics.empty:\n"
        "    bottom = np.zeros(len(df_metrics))\n"
        "    for status, color in [('supported', '#27ae60'), ('partially_supported', '#f39c12'), ('unsupported', '#e74c3c')]:\n"
        "        vals = df_metrics[status].values\n"
        "        ax3.bar(x, vals, 0.5, bottom=bottom, label=status.replace('_', ' ').title(), color=color)\n"
        "        bottom += vals\n"
        "    ax3.set_xticks(x)\n"
        "    ax3.set_xticklabels(systems, rotation=20, ha='right', fontsize=8)\n"
        "ax3.set_title('Claim Attribution Breakdown', fontweight='bold')\n"
        "ax3.legend(fontsize=7)\n"
        "\n"
        "plt.tight_layout()\n"
        "fig_path = Path(WORKING_DIR) / 'e07_real_llm_evaluation.png'\n"
        "plt.savefig(fig_path, dpi=300)\n"
        "plt.show()\n"
        'print(f"Saved: {fig_path}")'
    ))

    # ── 22. FINAL REPORT ──────────────────────────────────────────
    cells.append(md("## 22. Final Report\n"
                     "Structured synthesis with honest reporting."))
    cells.append(code(
        'print("=" * 60)\n'
        'print("E07 REAL LLM COACHING EXPERIMENT")\n'
        'print("=" * 60)\n'
        'print(f"Platform: Kaggle")\n'
        'print(f"Model: {MODEL_NAME}")\n'
        'print(f"Device: {str(next(model.parameters()).device) if model else \'N/A\'}")\n'
        'print(f"Cases: {len(eval_cases)}")\n'
        'print(f"REAL LLM GENERATION: {\'YES\' if generation_executed else \'NO\'}")\n'
        'print()\n'
        "\n"
        "# S0 Baseline\n"
        'print("--- S0 DETERMINISTIC BASELINE ---")\n'
        'print(f"Type: Rule-based template (NOT LLM)")\n'
        'print(f"Responses: {len(s0_results)}")\n'
        'print()\n'
        "\n"
        "# Per-system metrics from real evaluation\n"
        "if not df_metrics.empty:\n"
        "    for _, row in df_metrics.iterrows():\n"
        "        sys_name = row['system']\n"
        '        print(f"--- {sys_name} ---")\n'
        "        print(f\"  Grounding: {row['grounding_ratio']:.1%}\")\n"
        "        print(f\"  Hallucination: {row['hallucination_ratio']:.1%}\")\n"
        '        print(f"  Total Claims: {row[\'total_claims\']}")\n'
        "        print(f\"  Supported: {row['supported']}\")\n"
        "        print(f\"  Partially Supported: {row['partially_supported']}\")\n"
        "        print(f\"  Unsupported: {row['unsupported']}\")\n"
        "\n"
        "        # Get patch/temporal for this system\n"
        "        if not df_pt.empty:\n"
        "            pt_sys = df_pt[df_pt['system'] == sys_name]\n"
        "            if not pt_sys.empty:\n"
        "                print(f\"  Patch Consistency: {pt_sys['patch_consistency'].mean():.1%}\")\n"
        "                print(f\"  Temporal Consistency: {pt_sys['temporal_consistency'].mean():.1%}\")\n"
        "\n"
        '        print(f"  Usefulness: NOT YET EVALUATED (requires human panel)")\n'
        "        print()\n"
        "else:\n"
        '    print("No evaluation metrics available (real LLM not executed).")\n'
        '    print()\n'
        "\n"
        "# Statistical results\n"
        'print("--- STATISTICAL RESULTS ---")\n'
        "if not df_stat.empty:\n"
        "    for _, row in df_stat.iterrows():\n"
        "        sig = 'SIGNIFICANT' if row['significant'] else 'NOT SIGNIFICANT'\n"
        "        print(f\"  {row['comparison']}: p={row['p_value']:.6f} ({sig})\")\n"
        "else:\n"
        '    print("  No statistical tests completed.")\n'
        'print()\n'
        "\n"
        'print("--- HUMAN EVALUATION ---")\n'
        'print("Status: NOT YET EVALUATED")\n'
        'print("Template generated. Requires expert panel scoring.")\n'
        'print()\n'
        "\n"
        'print("--- HYPOTHESIS ---")\n'
        'print("H0: Dynamic retrieval does not improve downstream answer quality.")\n'
        'print("H1: Dynamic retrieval improves grounded MLBB coaching quality.")\n'
        "if generation_executed and not df_stat.empty:\n"
        "    any_sig = any(r['significant'] for _, r in df_stat.iterrows())\n"
        "    if any_sig:\n"
        '        print("STATUS: PARTIALLY SUPPORTED (automated metrics only, pending human eval)")\n'
        "    else:\n"
        '        print("STATUS: NOT YET TESTABLE (no significant differences found)")\n'
        "else:\n"
        '    print("STATUS: NOT YET TESTABLE (real LLM generation required)")\n'
        'print()\n'
        'print("READY FOR E08: PENDING (requires human evaluation completion)")\n'
        'print("=" * 60)\n'
        "\n"
        "# Save report\n"
        "report_lines = []\n"
        "report_lines.append('E07 Real LLM Coaching Experiment Report')\n"
        "report_lines.append(f'Model: {MODEL_NAME}')\n"
        "report_lines.append(f'Cases: {len(eval_cases)}')\n"
        "report_lines.append(f'Real LLM Executed: {generation_executed}')\n"
        "if not df_metrics.empty:\n"
        "    for _, row in df_metrics.iterrows():\n"
        "        report_lines.append(f\"{row['system']}: Grounding={row['grounding_ratio']:.1%}, Hallucination={row['hallucination_ratio']:.1%}\")\n"
        "report_lines.append('Usefulness: NOT YET EVALUATED')\n"
        'report_path = Path(WORKING_DIR) / "e07_real_llm_report.md"\n'
        "report_path.write_text('\\n'.join(report_lines), encoding='utf-8')\n"
        'print(f"Report saved: {report_path}")'
    ))

    # ── 23. EXPORT ARTIFACTS ──────────────────────────────────────
    cells.append(md("## 23. Export Artifacts\n"
                     "Export all final CSVs, JSONLs, templates, and figures."))
    cells.append(code(
        "out = Path(WORKING_DIR)\n"
        "\n"
        "# Claim evaluation\n"
        "if not df_grounding.empty:\n"
        "    df_grounding.to_csv(out / 'e07_claim_evaluation.csv', index=False)\n"
        '    print(f"Saved: e07_claim_evaluation.csv ({len(df_grounding)} rows)")\n'
        "\n"
        "# Main metrics\n"
        "if not df_metrics.empty:\n"
        "    df_metrics.to_csv(out / 'e07_real_llm_results.csv', index=False)\n"
        '    print(f"Saved: e07_real_llm_results.csv")\n'
        "\n"
        "# Statistical comparison\n"
        "if not df_stat.empty:\n"
        "    df_stat.to_csv(out / 'e07_statistical_comparison.csv', index=False)\n"
        '    print(f"Saved: e07_statistical_comparison.csv")\n'
        "\n"
        "# Patch/temporal metrics\n"
        "if not df_pt.empty:\n"
        "    df_pt.to_csv(out / 'e07_patch_temporal_evaluation.csv', index=False)\n"
        '    print(f"Saved: e07_patch_temporal_evaluation.csv ({len(df_pt)} rows)")\n'
        "\n"
        "# Training warning\n"
        "if RUN_TRAINING:\n"
        '    print("\\nWARNING: Current SFT targets are deterministic scaffolding targets,")\n'
        '    print("not human expert gold responses. Fine-tuning results should be")\n'
        '    print("interpreted with this limitation in mind.")\n'
        "\n"
        'print(f"\\nAll artifacts exported to: {out}")\n'
        'print("Experiment E07 notebook execution complete.")'
    ))

    # ── ASSEMBLE NOTEBOOK ─────────────────────────────────────────
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

    n_cells = len(cells)
    size_kb = NOTEBOOK_PATH.stat().st_size / 1024
    print(f"Generated {NOTEBOOK_PATH} ({n_cells} cells, {size_kb:.1f} KB)")


if __name__ == "__main__":
    build_notebook()
