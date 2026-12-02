# Kanban-1-Planner (14B) — Schema-Strict Export v1 JSON Project Planner

Built by **[Softsasi](https://www.softsasi.com)** — *Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company*.

- **Live Production App:** [Softsasi Kanban](https://www.softsasi.com/account#kanban)
- **Ollama:** [`ollama run Softsasi/kanban-1-planner`](https://ollama.com/Softsasi/kanban-1-planner)
- **Hugging Face:** [Model](https://huggingface.co/Softsasi/Kanban-1-Planner) · [GGUF](https://huggingface.co/Softsasi/Kanban-1-Planner-GGUF) · [Dataset](https://huggingface.co/datasets/Softsasi/Kanban-1-Planner-Dataset) · [Demo Space](https://huggingface.co/spaces/Softsasi/Kanban-1-Planner-Demo)
- **Kaggle:** [Model](https://www.kaggle.com/models/shakilanowersamrat/kanban-1-planner) · [Dataset](https://www.kaggle.com/datasets/shakilanowersamrat/kanban-1-planner-dataset-structured-json-and-edits) · [Notebook](https://www.kaggle.com/code/shakilanowersamrat/kanban-1-planner-14b-quickstart-json-inference)
- **License:** Apache 2.0

---

## Why We Built `Kanban-1-Planner`

Smaller models frequently hallucinate invalid hex colors, wrong priority enums, or broken nested JSON when generating or mutating complex Kanban boards.

## Role in Softsasi Software

Generates and edits strict `Export v1` JSON Kanban boards, sprints, columns, and prioritized tasks inside **[Softsasi Kanban](https://www.softsasi.com/account#kanban)**.

## Why `unsloth/Qwen3-14B-unsloth-bnb-4bit` (14B params) Is Optimal Here

`Qwen3-14B` (`9.0 GB` `Q4_K_M`, `40K` context) delivers 100% schema fidelity on unseen multi-column boards (`#6b7280/#3b82f6/#10b981` hex palette, `red/orange/green` priority enums, zero prose leakage) in non-thinking mode.

## Training & Evaluation Metrics

- **Dataset:** `1,080` ChatML boards (`4,101` tasks, EN/BN/Banglish)
- **Training Loss:** `0.3934` (Step 1) → `0.1467` (Step 30) → `0.0263` (Step 59 min) → `0.031x` (Step 60)
- **Validation Loss (`80` unseen boards):** **`0.17946` (Step 30)** → `0.2255` (Step 60)

---

## Quickstart

### 1. Run Locally with Ollama

```bash
ollama run Softsasi/kanban-1-planner
```

### 2. Python Inference (`inference.py`)

```bash
pip install -r requirements.txt
python inference.py
```

### 3. Production FastAPI Server (`server.py`) & Docker

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
# or with Docker:
docker build -t softsasi-kanban-1-planner .
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 softsasi-kanban-1-planner
```

### 4. Evaluation (`evaluate.py`)

```bash
python evaluate.py
```

---

## Connect with Softsasi

**Softsasi** — Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company.

| Platform | Link |
| :--- | :--- |
| **Website** | [softsasi.com](https://www.softsasi.com) |
| **Sitemap** | [softsasi.com/sitemap](https://www.softsasi.com/sitemap) |
| **GitHub Suite** | [github.com/Softsasi/-Softsasi-AI-Suite](https://github.com/Softsasi/-Softsasi-AI-Suite) |
| **Hugging Face** | [huggingface.co/Softsasi](https://huggingface.co/Softsasi) ([Suite Collection](https://huggingface.co/collections/Softsasi/softsasi-enterprise-ai-suite-6b0b8c6cff9a86755a727c4c)) |
| **Kaggle** | [kaggle.com/shakilanowersamrat](https://www.kaggle.com/shakilanowersamrat) ([Suite Collection](https://www.kaggle.com/work/collections/19710065)) |
| **Ollama** | [ollama.com/Softsasi](https://ollama.com/Softsasi) |
| **LinkedIn** | [linkedin.com/company/softsasi](https://linkedin.com/company/softsasi) |
| **YouTube** | [youtube.com/@softsasillc](https://www.youtube.com/@softsasillc) |
| **X (Twitter)** | [x.com/Softsasillc](https://x.com/Softsasillc) |
| **Facebook** | [facebook.com/softsasi](https://www.facebook.com/softsasi) |

---

## Verified Proof (`Base Model` vs. `Softsasi Fine-Tune`)

Evaluated deterministically (`temperature=0.0`, `think=False`) via **[Softsasi Evals](https://github.com/Softsasi/-Softsasi-AI-Suite/tree/main/evals)** ([`softsasi-evals`](https://github.com/Softsasi/softsasi-evals)):

| Task & Compute | Model | Cases | Valid JSON Schema % | Task Accuracy % | Speed & Memory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Store Search (CPU, EN/BN/Banglish)** | Stock `qwen3.5:0.8b` (Base) | `50` | `0.0%` (`0/50`) | `0.0%` (`0/50`) | `1.2 tok/s` · `79.73 s` · `520.2 MB` RAM |
| **Store Search (CPU, EN/BN/Banglish)** | **`Softsasi/store-1-search`** | `50` | **`100.0%` (`50/50`)** | **`86.0%` (`43/50`)** | **`4.4 tok/s` (`3.7×`) · `15.54 s` (`5.1×`) · `626.8 MB` RAM** |
| **Kanban Export v1 (`2× T4`)** | Stock `Qwen3-14B` (Base) | Unseen Probe | Failed hex/enums | Failed (`1,2,3` IDs) | Non-thinking 16-bit / QLoRA |
| **Kanban Export v1 (`2× T4`)** | **`Softsasi/Kanban-1-Planner`** | Unseen Probe | **`100.0%` Pass** | **`100.0%` Pass** | **`9.0 GB` `Q4_K_M` GGUF** |

- **Technical Report (4-Page PDF):** [`Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)
- **Full 430-Case Benchmark Runner (`SQLite` Text-to-SQL, `FEVER`, `<tool_call>`, `JSON`):** [`eval_runner.py`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/eval_runner.py)
