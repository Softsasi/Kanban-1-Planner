# Experiment & Research Technical Report: `Softsasi/Kanban-1-Planner` (Qwen3-14B QLoRA via FSDP2 on 2× Tesla T4)

> **Experiment ID:** `job_20261129_222603_d154cb08` · **Date:** November 29–30, 2026  
> **Organization:** [Softsasi](https://huggingface.co/Softsasi) · **Target Application:** [Softsasi Workspace Kanban (`account.html`)](https://www.softsasi.com/account#kanban)  
> **Published Model (HF):** [`Softsasi/Kanban-1-Planner`](https://huggingface.co/Softsasi/Kanban-1-Planner) · **Dataset (HF):** [`Softsasi/Kanban-1-Planner-Dataset`](https://huggingface.co/datasets/Softsasi/Kanban-1-Planner-Dataset)

---

## 1. Abstract & Executive Summary

We fine-tuned **`unsloth/Qwen3-14B-unsloth-bnb-4bit`** using **QLoRA** (4-bit NF4, LoRA rank `r=32`, `alpha=32`) distributed via **FSDP2** across **2× NVIDIA Tesla T4 GPUs (`15 GiB` VRAM each)** inside Unsloth Studio for a schema-strict enterprise JSON task: generating and modifying **Softsasi Workspace Kanban Export v1** boards (`_softsasi_kanban_export: true`, `version: 1`) across English (`en`), Bangla (`bn`), and Romanized Banglish (`banglish`).

Across **60 optimizer steps (`1.72` epochs, `3,623,968` packed tokens, `2h 53m 5s`)**, training loss dropped by **`92.03%`** from **`0.393446`** (Step 1, peak `0.487745` at Step 2) to **`0.031368`** at Step 60 (minimum `0.026285` at Step 59), while gradient norms remained tightly bounded (`0.03736`–`0.12289`). Validation loss on `80` held-out out-of-domain boards (`cybersecurity` and `logistics_ops`) reached **`0.17946`** at **Step 30 (`Epoch ~0.86`)** before increasing to **`0.2255`** at **Step 60**, revealing a clear generalization-vs-memorization inflection past ~1 epoch. Side-by-side live inference ablations (`~10.0 tok/s`) demonstrate both the necessity of full schema system-prompt conditioning and how synthetic description boilerplate induces task-prior drift on unconstrained prompts even by Step 30.

---

## 2. Dataset Design & Schema Grounding (`Softsasi/Kanban-1-Planner-Dataset`)

### 2.1 Application Schema & Firebase Grounding
Dataset structure and validation rules were extracted directly from `account.html` (`exportAllTasks()`, `previewImportData()`, `importTasks()`, `renderTaskCard()`, `renderTaskListView()`, `migrateChecklistData()`, `addNewColumn()`, `hexToRGBA()`) and structural patterns observed across three non-PII Firebase collections:
- `firexport_basic_1795988178266.json` (`100` task records: statuses, labels, descriptions, grouped vs. legacy flat checklists)
- `firexport_basic_1795988150835.json` (`66` board settings records: column layouts and hex color assignments)
- `firexport_basic_1795988195050.json` (`51` board metadata records)

All generated data is **100% synthetic and zero-PII** (strictly verified against regex filters blocking emails, tokens, phone numbers, and real user names).

### 2.2 Enforced Output Contract
Every assistant turn emits raw, un-fenced JSON passing strict `json.loads()` and schema assertions (`validate_kanban_board()` in [`generate_kanban_dataset.py`](file:///c:/Users/softs/Documents/Unsloth/generate_kanban_dataset.py)):
- **Top-level keys:** `_softsasi_kanban_export: true`, `version: 1`, `exportedAt` (ISO 8601 UTC), `boardName`, `columns`, `tasks`.
- **Hex Columns (`columns`):** Slug `id` (`[a-z0-9]+(?:-[a-z0-9]+)*`), `name`, and 6-digit hex `color` drawn from Softsasi's palette (`#6b7280`, `#3b82f6`, `#10b981`, `#f97316`, `#a855f7`, `#ef4444`, `#eab308`, `#06b6d4`, `#ec4899`) required by `hexToRGBA()`.
- **Priority Mapping via `labels`:** Strictly constrained to `["red", "orange", "yellow", "green", "blue", "purple"]` matching `#vt-labels-row` (`red` → high priority, `orange`/`yellow` → medium, `green` → low, `blue`/`purple` → category tags).
- **Grouped Checklists (`checklists`):** `[{"name": str, "assignedMembers": [], "items": [{"text": str, "isCompleted": bool, "assignedMembers": []}]}]`.
- **Hygiene & Ordering:** Plain-text descriptions with `\n` (zero `<p>`/`<br>`/`<div>` HTML tags), per-column `order` spacing (`1000`, `2000`, ...), optional ISO 8601 UTC `dueDate` (`YYYY-MM-DDTHH:MM:SS.000Z`), and `task.status` strictly referencing an existing `columns[i].id`.

### 2.3 Split Statistics & Held-Out Domain Isolation

| Metric | Train (`softsasi_kanban_train.jsonl`) | Held-Out Eval (`softsasi_kanban_eval.jsonl`) |
| :--- | :---: | :---: |
| **Examples (Rows)** | `1,000` (`500` Generate / `500` Modify) | `80` (`40` Generate / `40` Modify) |
| **Domains** | `8` (`ecommerce` 145, `training_ops` 144, `marketing` 138, `erp_saas` 133, `web_dev` 129, `game_dev` 125, `ai_ml` 111, `bilingual` 75) | `2` completely unseen (`logistics_ops` 44, `cybersecurity` 36) |
| **Client Entities** | `12` training organizations | `4` held-out organizations (`0` overlap) |
| **Columns / Avg per Board** | `4,369` (`4.37`) | `338` (`4.22`) |
| **Total Tasks / Unique Titles** | `3,788` / `1,034` | `313` / `125` |
| **Tasks w/ `dueDate`** | `3,113` (`82.2%`) | `262` (`83.7%`) |
| **Checklist Groups / Items** | `4,219` / `10,509` | `347` / `850` |
| **Languages (`en` / `banglish` / `bn`)** | `886` / `58` / `56` | `78` / `1` / `1` |
| **Prompt & Assistant Chars (Min / Med / P95 / Max)** | `4,228` / `7,668` / `11,656` / `11,996` | `4,742` / `7,758` / `11,466` / `11,937` |
| **Disk Size** | `8,868,751` bytes (`8.46 MiB`) | `713,158` bytes (`696.4 KiB`) |

---

## 3. Model Selection & Hardware Feasibility Analysis

Training ran inside Kaggle's free **2× NVIDIA Tesla T4** (`15 GiB` VRAM per GPU, Turing SM 7.5, FP16 compute) runtime via Unsloth Studio. Because 4-bit QLoRA dequantization buffers, optimizer states (`adamw_8bit`), activation checkpoints, and `4096`-token packed sequence tensors must fit per rank:

| Candidate Architecture | Parallel Mode | Outcome on 2× T4 (`15 GiB`) | Selection Rationale |
| :--- | :--- | :--- | :--- |
| **`unsloth/Qwen3.8-27B-unsloth-bnb-4bit`** | FSDP2 (`2` GPUs) | **FAILED (CUDA OOM)** | Rank 1 hit `14.42 GiB / 14.56 GiB` total and failed allocating `208.00 MiB` (`140.75 MiB` free) despite Studio estimating `~13.1 GB/GPU` (`lora_r=16`, `max_seq_length=4096`). |
| DeepSeek Flash variants (`763.2B+`) | N/A | **Infeasible** | Exceeds dual-T4 (`30 GiB` combined) and host RAM capacity by >20×. |
| MoE candidates (`gemma-4-26B`, `gpt-oss-20b`) | FSDP2 (`2` GPUs) | **Not selected** | Triggered FSDP2 Mixture-of-Experts throughput slowdown warnings and tighter VRAM margins. |
| **`unsloth/Qwen3-14B-unsloth-bnb-4bit`** | **FSDP2 (`dp=2, fsdp=1`)** | **PASSED (`10.85 GiB` peak)** | Studio estimated `~8.2 GB/GPU` sharded; actual observed peak was **`10.852 GiB` allocated (`11,651,824,640` B)** and **`10.859 GiB` reserved (`11,660,165,120` B)**, leaving `~3.7 GiB` safety headroom on each T4 (`12.534 GiB` host RSS). |

---

## 4. Selected Hyperparameters & Engineering Rationale

All training parameters were persisted in Studio native YAML format ([`softsasi_kanban_qwen3_14b_backup_config.yaml`](file:///c:/Users/softs/Documents/Unsloth/softsasi_kanban_qwen3_14b_backup_config.yaml)):

| Parameter | Selected Value | Justification |
| :--- | :--- | :--- |
| `max_seq_length` | `4096` | Covers `100%` of train/eval rows (`max = 11,996` chars ≈ `3,332` tokens) without truncating multi-task JSON payloads during Modify mode (`input_board + output_board`). |
| `packing` | `true` | Concatenates variable-length examples inside 4K windows, delivering `3,623,968` effective tokens (`~60,400` tokens/step) in `60` steps (`~2h 53m` wall clock — safely inside Kaggle interactive session limits). |
| `train_on_completions` | `true` | Masks system/user tokens (`~1,480` prompt tokens) so cross-entropy loss optimizes exclusively over the assistant JSON output (`~900`–`1,000` tokens), preventing loss dilution on long Modify prompts. |
| `batch_size` / `grad_accum` | `1` / `8` | Minimal per-step activation footprint (`batch=1`) with effective batch size `8` per GPU step; total `1.72` epochs in `60` optimizer steps (`~28.7` packed sequences per step / `~1.72` passes over `1,000` examples). |
| `learning_rate` / `warmup_steps` / `scheduler` | `0.00015` / `6` / `linear` | Increased from 27B's `1e-4` to `1.5e-4` for faster 14B LoRA adaptation within `60` steps; `6` warmup steps (`10%` of schedule) stabilize early gradient norms (`0.12289 -> 0.03736`), followed by smooth linear decay to `2.78e-6` (`weight_decay: 0.001`). |
| `optim` | `adamw_8bit` | Cuts Adam momentum/variance VRAM by ~75% while preserving stable LoRA convergence (`host_peak_rss = 12.53 GiB`). |
| `lora_r` / `lora_alpha` | `32` / `32` (`scaling=1.0`) | Doubled LoRA rank relative to the aborted `27B` config (`r=16 -> r=32`) to give 14B extra representational capacity for nested checklists, hex palettes, and trilingual Modify edits without exhausting T4 headroom (`adapter_model.safetensors = 514 MB`). |
| `target_modules` | `q,k,v,o,gate,up,down_proj` | Adapts all 7 linear attention + SwiGLU MLP projections (crucial for structured syntax + schema mapping). |
| `finetune_vision_layers` | `false` | Disables unused vision encoder LoRA weights/gradients for this text-only JSON task. |
| `gradient_checkpointing` | `unsloth` | Trades minimal compute overhead for ~30% activation VRAM savings on 4K packed batches. |
| `eval_steps` / `save_steps` | `30` / `30` | Captures mid-run (`Step 30`, ~`0.86` epoch) and end-of-run (`Step 60`, `1.72` epoch) checkpoints and validation losses, enabling direct empirical comparison of overfitting vs. underfitting. |

---

## 5. Training Dynamics & Complete 60-Step Telemetry

### 5.1 Loss & Gradient Norm Progression (`Step 1` – `Step 60`)

```mermaid
xychart-beta
    title "Training Loss vs Eval Loss across 60 Steps (Qwen3-14B QLoRA)"
    x-axis [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    y-axis "Cross-Entropy Loss" 0.0 --> 0.52
    line "Train Loss" [0.3934, 0.3581, 0.3577, 0.2558, 0.1838, 0.1283, 0.1467, 0.0825, 0.0531, 0.0537, 0.0363, 0.0293, 0.0314]
```

```mermaid
xychart-beta
    title "Gradient Norm & Learning Rate (1e-4 units) across 60 Steps"
    x-axis [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    y-axis "Value" 0.0 --> 1.6
    line "LR (x1e-4)" [0.0, 1.0, 1.4167, 1.2778, 1.1389, 1.0, 0.8611, 0.7222, 0.5833, 0.4444, 0.3056, 0.1667, 0.0278]
    line "Grad Norm" [0.1118, 0.0685, 0.0575, 0.0626, 0.0675, 0.0596, 0.0783, 0.0692, 0.0591, 0.0681, 0.0532, 0.0453, 0.0469]
```

### 5.2 Key Training Milestones
- **Step 1 (`LR = 0.0`):** `Loss = 0.393446`, `Grad Norm = 0.11181`
- **Step 2 (`LR = 2.50e-5`):** Peak Training Loss **`0.487745`** & Peak Gradient Norm **`0.12289`**
- **Step 7 (`LR = 1.50e-4`, end of warmup):** Peak Learning Rate **`0.00015`**, Min Gradient Norm **`0.03736`**, `Loss = 0.254715`
- **Step 30 (`Epoch ~0.86`, `LR = 8.61e-5`):** Saved `checkpoint-30` — `Train Loss = 0.146663`, **Best Validation Loss = `0.17946`**
- **Step 59 (`LR = 5.56e-6`):** Minimum Training Loss **`0.026285`**, `Grad Norm = 0.04366`
- **Step 60 (`Epoch 1.72`, `LR = 2.78e-6`):** Final Training Loss **`0.031368`** (`-92.03%` vs Step 1), `Grad Norm = 0.04691`, **Final Validation Loss = `0.2255`**

### 5.3 Full Step-by-Step Metrics Log (`Steps 1–60`)
> *Provenance:* `Loss` values are exact IEEE-754 floats from Studio `/api/train/metrics` & `/api/train/status`. `Learning Rate` steps `1–38` & `60` are exact API floats; steps `39–59` are 4-sig-fig UI chart tooltips matching the exact linear formula within `4.44e-9`. `Gradient Norm` values (`5` decimals) and `Eval Loss` checkpoints were captured from Studio's Recharts telemetry charts (`Current Run`). Complete raw JSON is stored in [`kanban_training_metrics.json`](file:///c:/Users/softs/Documents/Unsloth/kanban_training_metrics.json).

| Step | Training Loss | Learning Rate | Gradient Norm | Eval Loss |
| :---: | :---: | :---: | :---: | :---: |
| 1 | `0.393446` | `0.000000e+00` | `0.11181` | — |
| 2 | `0.487745` | `2.500000e-05` | `0.12289` | — |
| 3 | `0.348064` | `5.000000e-05` | `0.08562` | — |
| 4 | `0.352751` | `7.500000e-05` | `0.08830` | — |
| 5 | `0.358063` | `1.000000e-04` | `0.06845` | — |
| 6 | `0.387266` | `1.250000e-04` | `0.05583` | — |
| 7 | `0.254715` | `1.500000e-04` | `0.03736` | — |
| 8 | `0.375783` | `1.472222e-04` | `0.06060` | — |
| 9 | `0.325806` | `1.444444e-04` | `0.04890` | — |
| 10 | `0.357744` | `1.416667e-04` | `0.05745` | — |
| 11 | `0.324150` | `1.388889e-04` | `0.06072` | — |
| 12 | `0.288558` | `1.361111e-04` | `0.05966` | — |
| 13 | `0.251868` | `1.333333e-04` | `0.05240` | — |
| 14 | `0.297472` | `1.305556e-04` | `0.06909` | — |
| 15 | `0.255781` | `1.277778e-04` | `0.06259` | — |
| 16 | `0.270771` | `1.250000e-04` | `0.06378` | — |
| 17 | `0.217972` | `1.222222e-04` | `0.06743` | — |
| 18 | `0.218207` | `1.194444e-04` | `0.07210` | — |
| 19 | `0.179844` | `1.166667e-04` | `0.06200` | — |
| 20 | `0.183773` | `1.138889e-04` | `0.06745` | — |
| 21 | `0.138288` | `1.111111e-04` | `0.06430` | — |
| 22 | `0.147991` | `1.083333e-04` | `0.05299` | — |
| 23 | `0.168357` | `1.055556e-04` | `0.06775` | — |
| 24 | `0.147508` | `1.027778e-04` | `0.05620` | — |
| 25 | `0.128312` | `1.000000e-04` | `0.05959` | — |
| 26 | `0.109257` | `9.722222e-05` | `0.05436` | — |
| 27 | `0.156761` | `9.444444e-05` | `0.06198` | — |
| 28 | `0.149184` | `9.166667e-05` | `0.06438` | — |
| 29 | `0.122592` | `8.888889e-05` | `0.06121` | — |
| 30 | `0.146663` | `8.611111e-05` | `0.07826` | **0.17946** |
| 31 | `0.118020` | `8.333333e-05` | `0.06598` | — |
| 32 | `0.129990` | `8.055556e-05` | `0.07796` | — |
| 33 | `0.108614` | `7.777778e-05` | `0.07723` | — |
| 34 | `0.111795` | `7.500000e-05` | `0.07315` | — |
| 35 | `0.082461` | `7.222222e-05` | `0.06915` | — |
| 36 | `0.078049` | `6.944444e-05` | `0.06751` | — |
| 37 | `0.081053` | `6.666667e-05` | `0.08261` | — |
| 38 | `0.065342` | `6.388889e-05` | `0.06137` | — |
| 39 | `0.077598` | `6.111000e-05` | `0.06755` | — |
| 40 | `0.053126` | `5.833000e-05` | `0.05906` | — |
| 41 | `0.073918` | `5.556000e-05` | `0.07630` | — |
| 42 | `0.050769` | `5.278000e-05` | `0.06082` | — |
| 43 | `0.049223` | `5.000000e-05` | `0.05044` | — |
| 44 | `0.044513` | `4.722000e-05` | `0.06828` | — |
| 45 | `0.053675` | `4.444000e-05` | `0.06809` | — |
| 46 | `0.044587` | `4.167000e-05` | `0.06361` | — |
| 47 | `0.035157` | `3.889000e-05` | `0.05702` | — |
| 48 | `0.038300` | `3.611000e-05` | `0.05506` | — |
| 49 | `0.048412` | `3.333000e-05` | `0.06373` | — |
| 50 | `0.036334` | `3.056000e-05` | `0.05323` | — |
| 51 | `0.064443` | `2.778000e-05` | `0.07447` | — |
| 52 | `0.061834` | `2.500000e-05` | `0.08665` | — |
| 53 | `0.039863` | `2.222000e-05` | `0.05319` | — |
| 54 | `0.043307` | `1.944000e-05` | `0.06525` | — |
| 55 | `0.029325` | `1.667000e-05` | `0.04528` | — |
| 56 | `0.050730` | `1.389000e-05` | `0.05731` | — |
| 57 | `0.028060` | `1.111000e-05` | `0.04558` | — |
| 58 | `0.033743` | `8.333000e-06` | `0.04440` | — |
| 59 | `0.026285` | `5.556000e-06` | `0.04366` | — |
| 60 | `0.031368` | `2.777778e-06` | `0.04691` | **0.2255** |

---

## 6. Inference Ablations & Generalization Analysis

We evaluated **Base `Qwen3-14B`**, **`checkpoint-30`** (`Epoch ~0.86`, `eval_loss = 0.17946`), and **Step 60** (`Epoch 1.72`, `eval_loss = 0.2255`) live on the `2× T4` runtime (`Thinking = OFF`, `Temperature = 0.15`, `Top P = 0.8`, `Top K = 20`) on an unseen synthetic board request:
> *"Create a Softsasi Kanban board named 'Horizon Telemetry — Sprint 4' with 3 columns (Backlog, In Progress, Released) and 3 actionable tasks with priority labels, grouped checklists, and ISO due dates starting 2027-03-01."*

| Model Variant | System Prompt | `JSON.parse()` | Softsasi Hex Palette | Priority Label Vocab | `1000`-Spaced `order` | Grouped `checklists` | On-Topic Domain Grounding | Decode Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen3-14B`** | Short (260 chars) | ✅ Pass | ❌ (`#FFA500`, `#008000`) | ❌ (`["High Priority"]`) | ❌ (`1, 2, 3`) | ✅ Pass | ✅ Yes (Sensors/Dashboard) | `10.7 tok/s` |
| **Fine-Tuned Step 60** | Short (260 chars) | ✅ Pass | ❌ (`#808080`, `#007acc`) | ❌ (`["backend","pipeline"]`) | ❌ (`1, 1, 2`) | ✅ Pass | ❌ Generic DevOps/SEO | `10.22 tok/s` |
| **`checkpoint-30`** (`eval 0.1795`) | Exact (1,314 chars) | ✅ Pass | ✅ `#6b7280/#3b82f6/#10b981` | ✅ `red/orange/green` + tags | ✅ `1000` | ✅ Pass | ❌ Generic Infra/CI | `9.88 tok/s` |
| **Step 60** (`eval 0.2255`) | Exact (1,314 chars) | ✅ Pass | ✅ `#6b7280/#3b82f6/#10b981` | ✅ `red/orange/green` + tags | ✅ `1000` | ✅ Pass | ❌ Generic CI/QA | `10.02 tok/s` |

### Key Scientific Takeaways for Future Iterations (`v2.1`)
1. **Exact System Prompt Conditioning Is Crucial:** Supplying the full `1,314`-char schema System Prompt instantly shifted fine-tuned outputs from generic web defaults (`#808080`, `["backend","pipeline"]`, `order: 1`) to **100% Softsasi schema accuracy** (`#6b7280/#3b82f6/#10b981`, `red`/`orange`/`green` priority mapping, `order: 1000`, grouped `checklists`).
2. **Validation Loss Rising Past ~0.9 Epochs (`0.17946 -> 0.2255`):** Training beyond 1 epoch on `1,000` boards (`r=32`) pushed training loss near zero (`0.0314`) while hurting held-out out-of-domain generalization.
3. **Root Cause of Domain Drift & Boilerplate Memorization:** Inspection of [`generate_kanban_dataset.py`](file:///c:/Users/softs/Documents/Unsloth/generate_kanban_dataset.py#L832-L864) shows `synthesize_diverse_task()` generated unique task titles combinatorially (`1,034` unique titles) but shared an invariant two-sentence description template (*"...to meet sprint quality and schema requirements.\nVerify edge cases, error handling, and downstream integration prior to sign-off."*) across synthesized rows, while `bp["tasks"]` seeds (like *On-Page SEO*, appearing `131` times in train completions) dominated task-prior logits even by Step 30.
4. **Actionable Dataset Improvements (`v2.1`):**
   - Replace `synthesize_diverse_task()`'s shared boilerplate description & checklist strings with diverse, prompt-coupled domain descriptions and user prompts that explicitly name desired topics/tasks.
   - Stop near `0.8`–`1.0` epochs (or add `lora_dropout: 0.05` and lower rank `r=16` on `14B`) paired with cosine decay to minimize held-out `eval_loss`.

---

## 7. Published Artifacts & Reproducibility Workspace

- **Hugging Face Model (`Softsasi/Kanban-1-Planner`, `525 MB` LoRA Adapter):** https://huggingface.co/Softsasi/Kanban-1-Planner
- **Hugging Face LoRA GGUF (`Q8_0`, `137 MB`):** https://huggingface.co/Softsasi/Kanban-1-Planner-Q8_0-GGUF
- **Hugging Face LoRA GGUF (`F16`, `257 MB`):** https://huggingface.co/Softsasi/Kanban-1-Planner-F16-GGUF
- **Hugging Face Interactive Static Space (`Running`):** https://huggingface.co/spaces/Softsasi/Kanban-1-Planner-Demo (Direct: https://softsasi-kanban-1-planner-demo.static.hf.space)
- **Hugging Face Dataset (`Softsasi/Kanban-1-Planner-Dataset`, `1,080` ChatML rows):** https://huggingface.co/datasets/Softsasi/Kanban-1-Planner-Dataset
- **Hugging Face Collection (`Softsasi Enterprise AI Suite`):** https://huggingface.co/collections/Softsasi/softsasi-enterprise-ai-suite
- **Kaggle Model (`10.00 / 10` Usability, `Transformers` / `qwen3-14b-lora`):** https://www.kaggle.com/models/shakilanowersamrat/kanban-1-planner
- **Kaggle Dataset (`10.00 / 10` Usability):** https://www.kaggle.com/datasets/shakilanowersamrat/kanban-1-planner-dataset-structured-json-and-edits
- **Kaggle Public Quickstart Notebook:** https://www.kaggle.com/code/shakilanowersamrat/kanban-1-planner-quickstart
- **Kaggle Public `Q4_K_M` GGUF Merge & Push Notebook:** https://www.kaggle.com/code/shakilanowersamrat/kanban-1-planner-q4-k-m-gguf-merge-push
- **Kaggle Collection (`Softsasi Enterprise AI Suite`):** https://www.kaggle.com/work/collections/19710065
- **Local Workspace Artifacts:**
  - Generator Script: [`generate_kanban_dataset.py`](file:///c:/Users/softs/Documents/Unsloth/generate_kanban_dataset.py)
  - Train / Eval JSONL: [`softsasi_kanban_train.jsonl`](file:///c:/Users/softs/Documents/Unsloth/softsasi_kanban_train.jsonl) / [`softsasi_kanban_eval.jsonl`](file:///c:/Users/softs/Documents/Unsloth/softsasi_kanban_eval.jsonl)
  - Unsloth YAML Configs: [`softsasi_kanban_qwen3_14b_backup_config.yaml`](file:///c:/Users/softs/Documents/Unsloth/softsasi_kanban_qwen3_14b_backup_config.yaml) (active run) / [`softsasi_kanban_qwen3.8_27b_config.yaml`](file:///c:/Users/softs/Documents/Unsloth/softsasi_kanban_qwen3.8_27b_config.yaml) (27B OOM baseline)
  - Raw Metrics Archive: [`kanban_training_metrics.json`](file:///c:/Users/softs/Documents/Unsloth/kanban_training_metrics.json)
  - Hugging Face Cards: [`kanban_1_planner_README.md`](file:///c:/Users/softs/Documents/Unsloth/hf_cards/kanban_1_planner_README.md) · [`kanban_1_planner_q8_gguf_README.md`](file:///c:/Users/softs/Documents/Unsloth/hf_cards/kanban_1_planner_q8_gguf_README.md) · [`kanban_1_planner_f16_gguf_README.md`](file:///c:/Users/softs/Documents/Unsloth/hf_cards/kanban_1_planner_f16_gguf_README.md)
  - Static Space Files: [`hf_kanban_static_space/README.md`](file:///c:/Users/softs/Documents/Unsloth/hf_kanban_static_space/README.md) · [`hf_kanban_static_space/index.html`](file:///c:/Users/softs/Documents/Unsloth/hf_kanban_static_space/index.html)
  - Kaggle Notebooks: [`Softsasi_Kanban_Model_Export.ipynb`](file:///c:/Users/softs/Documents/Unsloth/Softsasi_Kanban_Model_Export.ipynb) · [`Kanban_1_Planner_Quickstart.ipynb`](file:///c:/Users/softs/Documents/Unsloth/Kanban_1_Planner_Quickstart.ipynb) · [`Softsasi_Kanban_GGUF_Merge_Push.ipynb`](file:///c:/Users/softs/Documents/Unsloth/Softsasi_Kanban_GGUF_Merge_Push.ipynb)
