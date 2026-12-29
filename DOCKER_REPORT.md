# PakBuild — Docker Containerization Final Report

## 1. Project Overview
**PakBuild** is an AI-driven e-commerce platform for cement and steel sales built with **Python Flask**, **SQLite**, **Bootstrap**, **Sentence Transformers + FAISS (RAG)**, a **LoRA fine-tuned model (`HuggingFaceTB/SmolLM2-135M-Instruct`)**, a **tool-calling order agent**, and a **Delivery Department Dashboard**.

## 2. Purpose of Containerization
Containerizing PakBuild with **Docker** and **Docker Compose** packages the application, dependencies, system libraries (`libgomp1`, `curl`), knowledge base, LoRA adapter, and pre-cached AI models into a single portable image so it runs consistently on Windows with Docker Desktop without manual Python setup, while persisting SQLite order data across container restarts and recreation.

## 3. Environment & Tools
- **Host OS**: Windows with Docker Desktop
- **Docker Engine**: `29.10.1`
- **Docker Compose**: `v5.8.1`
- **Base Image**: `python:3.11-slim`
- **Image Built**: `pakbuild-ecommerce:latest` (`ID: 30453e1d8441`, `Size: 3.38GB`)
- **Container Name**: `pakbuild-app`
- **Persistent Volume**: `cementsteel_pakbuild_data` (`local`, mounted to `/app/data`)

## 4. Configuration Files Added / Updated
| File | Purpose |
| :--- | :--- |
| `Dockerfile` | Defines the `python:3.11-slim` image, installs `libgomp1` and `curl` over HTTPS, installs CPU-only PyTorch and `requirements.txt`, pre-caches `all-MiniLM-L6-v2` and `SmolLM2-135M-Instruct`, copies app files, exposes port `5000`, and starts Flask (`app:app`). |
| `.dockerignore` | Excludes `venv/`, `__pycache__/`, `.git`, `.env`, `*.docx`, caches, and temporary files while preserving `knowledge_base/`, `training/lora_adapter/`, `templates/`, `static/`, and `database/`. |
| `.env.example` | Safe environment-variable template (`SECRET_KEY`, `DELIVERY_STAFF_USERNAME`, `DELIVERY_STAFF_PASSWORD`, AI model names, and optional cloud API keys). No real secrets are baked into the image. |
| `docker-compose.yml` | Defines the single `pakbuild` service, port mapping `5000:5000`, env loading, named persistent volume `pakbuild_data:/app/data`, `restart: unless-stopped`, and health check polling `/api/system/status`. |
| `config.py` | Loads `.env` via `python-dotenv` and supports `DATABASE_PATH` and `VECTOR_STORE_DIR` environment overrides while keeping local defaults unchanged. |

## 5. Image Build & Container Execution
- **Build command**: `docker compose build` &rarr; Built `pakbuild-ecommerce:latest` (`30453e1d8441`, `3.38GB`).
- **Start command**: `docker compose up -d` &rarr; Created network `cementsteel_default`, volume `cementsteel_pakbuild_data`, and container `pakbuild-app`.
- **Container status**: `Up (healthy)` on `0.0.0.0:5000->5000/tcp`.
- **Verified files inside container**:
  - `/app/data/store.db` (`32,768` bytes)
  - `/app/data/vector_store/faiss.index` (`38,445` bytes) & `chunks.json` (`14,222` bytes)
  - `/app/knowledge_base/`: `business_info.txt`, `delivery_policy.txt`, `faq.txt`, `products.csv`
  - `/app/training/lora_adapter/`: `adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`, `training_metrics.json`, `evaluation_report.json`

## 6. Issues Encountered & Solutions
| Issue | Cause | Solution |
| :--- | :--- | :--- |
| Docker Desktop daemon unreachable (Phase 5) | `com.docker.service` was stopped on Windows | Started Docker Desktop interactively until engine reported `29.10.1`. |
| `apt-get update` failed with `403 Forbidden` | Plain HTTP (`:80`) to Debian repositories was blocked | Switched apt source lists to `https://` in `Dockerfile` (`sed -i 's\|http://\|https://\|g' /etc/apt/sources.list.d/*`). |
| Large Linux PyTorch download risk | Default PyPI `torch` on Linux pulls multi-GB CUDA wheels | Installed CPU-only `torch` from `https://download.pytorch.org/whl/cpu` before `requirements.txt`. |
| Offline LoRA base model requirement | `ai/fine_tuned_model.py` uses `local_files_only=True` | Pre-cached both `all-MiniLM-L6-v2` and `HuggingFaceTB/SmolLM2-135M-Instruct` into `/app/.cache/huggingface` during image build. |
| PowerShell `&&` operator error (Phase 7) | Legacy PowerShell rejects `&&` | Used `;` (`docker compose down; docker compose up -d`). |

## 7. Phase 7 Container Test Summary (All PASS)
| Area | Result | Evidence |
| :--- | :---: | :--- |
| Website & Navigation (`/`, `/products`, `/product/1`, `/chat`, `/demo`, `/order/track`) | **PASS** | All HTTP `200` |
| Static Files (`style.css`, `chat_widget.js`) | **PASS** | Both HTTP `200` |
| Products & Fixed Prices | **PASS** | Falcon `2500.0`, Lucky `2300.0`, Amreli `285.0`, Naveena `280.0` |
| Cart (add & update quantities) | **PASS** | 2 bags (`5,000.00`) &rarr; 4 bags (`10,000.00`) |
| Checkout & SQLite Order Save | **PASS** | `#ORD-0001` (`Docker Test User`, `PKR 10,000.00`) |
| AI Chatbot (pricing, calculation, delivery) | **PASS** | `2,500`/`2,300`, 40 Lucky = `92,000.00`, 24–48 hr delivery |
| RAG Retrieval (FAISS) | **PASS** | 25 chunks indexed; retrieved `products.csv`, `business_info.txt` |
| Fine-Tuned LoRA Model | **PASS** | `adapter_available: true`; answered RCC columns/beams query |
| Delivery Dashboard (auth redirect, login, order view) | **PASS** | Unauth HTTP `302`, login `delivery` / `pakbuild2026`, `#ORD-0001` visible |
| SQLite Persistence Across Recreation | **PASS** | After `docker compose down; docker compose up -d`, `GET /api/orders/1` returned `#ORD-0001` intact |

## 8. Useful Docker Commands (Windows PowerShell)
| Command | Purpose |
| :--- | :--- |
| `docker --version` | Check installed Docker version |
| `docker compose version` | Check Docker Compose availability |
| `docker compose build` | Build the `pakbuild-ecommerce:latest` image |
| `docker compose up -d` | Start PakBuild in the background |
| `docker compose ps` | Check container status and health |
| `docker compose logs -f` | Follow live container logs |
| `docker compose down` | Stop and remove container/network (**retains persistent volume `cementsteel_pakbuild_data`**) |

> **Warning**: Never run `docker compose down -v` unless you have backed up your database and intentionally want to delete all stored orders and vector data.

## 9. Recommended Screenshots for Submission
1. **Docker Desktop &rarr; Images**: showing `pakbuild-ecommerce:latest` (`3.38GB`).
2. **Docker Desktop &rarr; Containers**: showing `pakbuild-app` running (`healthy`) on port `5000:5000`.
3. **Docker Desktop &rarr; Volumes**: showing `cementsteel_pakbuild_data`.
4. **Browser**: `http://127.0.0.1:5000/` (home page), `/chat` (AI chatbot + RAG sources), `/demo` (CCP Demo Hub), `/order/track` (Order `#1`), and `/delivery` (Delivery Dashboard showing `#ORD-0001`).
