# AI-Driven E-Commerce Platform for Cement & Steel Sales

## Phase 1 — Basic E-commerce Website (Foundation)

### Overview
Phase 1 builds the non-AI store foundation for selling cement and steel products with fixed demo pricing, shopping cart mechanics, customer checkout, and SQLite database order storage.

---

### Product Catalog & Fixed Prices
| Product | Category | Unit | Demo Price |
| :--- | :--- | :--- | :--- |
| **Falcon Cement** | Cement | 50 kg bag | **PKR 2,500** per bag |
| **Lucky Cement** | Cement | 50 kg bag | **PKR 2,300** per bag |
| **Amreli Steel (60-grade)** | Steel | kg | **PKR 285** per kg |
| **Naveena Steel (60-grade)** | Steel | kg | **PKR 280** per kg |

---

### Features Completed in Phase 1
1. **Home Page (`/`)**:
   - Hero banner with construction theme & live fixed rate sheet.
   - 4-product showcase cards with direct quantity selector and "Add to Cart" button.
   - Value propositions (ASTM A615 Certified, Site-Direct Logistics, Cash on Delivery).
2. **Product Catalog Page (`/products`)**:
   - Filter by category (`All`, `Cement`, `Steel`).
   - Detailed product descriptions and specs.
3. **Product Detail Page (`/product/<id>`)**:
   - Live interactive price calculator (calculates total as quantity changes).
   - In-depth product specifications and grading.
4. **Shopping Cart (`/cart`)**:
   - Quantity increment / decrement / custom numeric input.
   - Dynamic item subtotals and grand total calculation.
   - Remove individual items or clear entire cart.
5. **Checkout Page (`/checkout`)**:
   - Form collecting Customer Name, Active Phone Number, Complete Site Delivery Address, and Site Notes.
   - Cash on Delivery (COD) payment method.
   - Order review with real-time totals.
6. **Order Receipt & Confirmation (`/order/success/<id>`)**:
   - Unique order reference ID (`#ORD-0001`).
   - Breakdown of ordered items, rates, quantities, and total amount.
   - Status initialized to `Confirmed`.
   - Print invoice support.
7. **Order Tracking Page (`/order/track`)**:
   - Customers can look up any order by ID to inspect items and live status.
8. **SQLite Database Storage (`database/store.db`)**:
   - Tables: `products`, `customers`, `orders`, `order_items`.
   - Foreign key integrity and persistent storage.

---

## Phase 2 — Integration of a Pre-trained LLM

### Overview
Phase 2 integrates an AI language model chatbot into the e-commerce store. It handles customer conversations, answers questions about products, specifications, fixed prices, calculates quantities and totals, and guides users on how to place orders.

---

### Features Completed in Phase 2
1. **Chatbot Interface Options**:
   - **Floating Interactive Widget**: Always accessible on the bottom-right corner of every page (`Home`, `Products`, `Cart`, `Checkout`, `Tracking`). Features expandable chat, quick suggestion chips, typing indicator, and smooth auto-scrolling.
   - **Dedicated Chat Page (`/chat`)**: Full-screen conversation interface with catalog live rate sheet, one-click prompts, and clear chat controls.
2. **Pre-trained LLM Integration & System Prompt**:
   - Comprehensive domain system prompt configured in `ai/prompts.py` covering business identity, full product catalog, demo prices, units, and customer guidelines.
   - Multi-provider support in `ai/llm.py`:
     - **Google Gemini API** (via `GEMINI_API_KEY`)
     - **OpenAI GPT-4o-mini** (via `OPENAI_API_KEY`)
     - **Groq LLaMA3** (via `GROQ_API_KEY`)
     - **Local Ollama** (via `OLLAMA_URL`)
     - **Built-in Pre-trained Domain Engine**: Works immediately out of the box with zero external setup, offline or in sandbox!
3. **Session Chat History (`/api/chat`)**:
   - Context-aware conversation history stored in session.
   - Endpoints: `POST /api/chat`, `GET /api/chat/history`, and `POST /api/chat/clear`.
4. **Automated Test Suite**:
   - 8 dedicated unit and integration tests in `tests/test_phase2.py` verifying pricing queries, calculations, ordering guidance, and session management.

---

### How to Run and Test the Application

#### 1. Start the Flask Server
Open PowerShell or your terminal in this directory and run:
```bash
python app.py
```
Open your browser at:
```
http://127.0.0.1:5000
```

#### 2. Test the Floating Chatbot Widget
- Click the golden chat circle icon on the bottom-right corner of any page.
- Try quick chip prompts or ask:
  - *"What are your cement prices?"*
  - *"Tell me about Naveena Steel"*
  - *"Calculate price for 50 bags of Falcon Cement"*
  - *"How do I place an order?"*

#### 3. Test the Dedicated Chat Page
- Click **AI Assistant** in the top navigation bar or go directly to:
  ```
  http://127.0.0.1:5000/chat
  ```

#### 4. (Optional) Connect to Live Cloud LLM API
Create a `.env` file or set the environment variable:
```bash
# For Google Gemini
$env:GEMINI_API_KEY="your-gemini-api-key"

# OR for OpenAI
$env:OPENAI_API_KEY="your-openai-api-key"
```
*(If no key is set, the built-in domain engine handles all inquiries automatically without error!)*

#### 5. Run the Automated Tests
```bash
python -m unittest discover tests
```

---

## Phase 3 — Retrieval-Augmented Generation (RAG)

### Overview
Phase 3 grounds the AI chatbot in PakBuild's own verified business documents using **Sentence Transformers** (`all-MiniLM-L6-v2`) and a local **FAISS** vector store.

### Knowledge Base (`knowledge_base/`)
- `products.csv`: Product specifications, demo prices, structural applications, and site storage guidelines.
- `business_info.txt`: Headquarters, regional warehouse depots (Karachi, Lahore, Islamabad), helpline, email, quality certifications (MTC, ASTM A615, weighbridge), and payment terms.
- `delivery_policy.txt`: Turnaround times, express cutoff (11:00 AM), unloading requirements, damaged/torn bag replacement, and cancellation rules.
- `faq.txt`: Frequently asked questions on cement/steel comparisons, Grade 40 vs Grade 60, concrete mix ratios, slab estimations, and order tracking.

### RAG Architecture (`ai/embeddings.py`, `ai/rag.py`, `ai/llm.py`)
1. **Chunking & Embeddings**: `DocumentLoader` splits CSV rows, FAQ entries, and policy sections into clean semantic chunks and embeds them with `all-MiniLM-L6-v2` (L2-normalized).
2. **Local Vector Database**: Stored at `database/vector_store/faiss.index` (`IndexFlatIP`) alongside `chunks.json`.
3. **Retrieval & Grounding**: Each query retrieves top-3 passages via cosine similarity (`min_score=0.22`), sends them as `[Retrieved Knowledge Base Context]` to the LLM, and displays source badges in the chat UI.
4. **Endpoints**: `GET /api/rag/status` and `POST /api/rag/rebuild`.

---

## Phase 4 — Fine-Tuning (LoRA Domain Adaptation)

### Overview
Phase 4 customizes conversational style, Pakistani construction sales terminology, intent alignment, and proactive follow-up questions using **LoRA (Low-Rank Adaptation)** on `HuggingFaceTB/SmolLM2-135M-Instruct`, while continuing to use **RAG (FAISS)** and database lookups for live prices and policies.

### Dataset & Training (`training/`)
- `training/build_dataset.py` & `training/dataset.jsonl`: **130 curated customer-sales JSONL examples** spanning greetings, product/price inquiries, brand comparisons, quantity calculations, construction mix/curing advice, delivery/payment policies, Roman Urdu queries, and out-of-scope handling.
- `training/fine_tuning.py`: Trains a PEFT LoRA adapter (`r=8, lora_alpha=16`, `q_proj/k_proj/v_proj/o_proj`) on an 85/15 train/eval split and evaluates base vs. fine-tuned responses across customer intent, sales tone, domain terminology, and follow-up questions.
- `ai/fine_tuned_model.py`: Loads the persisted LoRA adapter (`training/lora_adapter/`) and runs RAG-grounded inference.

### Usage & Endpoints
- Toggle **"Use Fine-Tuned LoRA Model"** in the `/chat` sidebar to route replies through the LoRA adapter + FAISS context.
- Inspect training and behavioral evaluation metrics via `GET /api/fine-tune/status` and `GET /api/fine-tune/evaluate`.

---

## Phase 5 — Agentic AI for Order Processing

### Overview
Phase 5 introduces a single tool-calling **AI Order Processing Agent** (`ai/agent.py`) backed by deterministic SQLite tools (`ai/tools.py`).

### Agent Workflow & Tools
1. **Order Intent Detection**: Identifies purchase intent (or continues an active session draft) while leaving informational/FAQ queries to the RAG pipeline.
2. **Product Lookup Tool (`lookup_product`)**: Fetches live product names, units, and PKR prices directly from SQLite (`products` table).
3. **Deterministic Calculator (`calculate_order_totals`)**: Computes line-item subtotals and grand totals accurately (including metric ton to kg conversion).
4. **Missing Detail Collection**: Prompts for any missing required fields (`customer_name`, `customer_phone`, `delivery_address`) across turns.
5. **Explicit Confirmation Gate**: Presents a complete **Final Order Summary** and never writes to the database until the customer explicitly confirms (`Confirm` / `Yes, confirm`).
6. **Order Creation & Delivery Forwarding (`create_order_tool`, `forward_to_delivery_tool`)**: Saves the order with `source='AI Agent'` and `status='Confirmed'`, queues a dispatch record in `delivery_dispatch_log` with vehicle sizing, and returns an instant `#ORD-xxxx` receipt link.

---

## Phase 6 — Delivery Department Dashboard

### Overview
Phase 6 provides a staff-authenticated operations portal (`routes/delivery.py`, `templates/delivery_dashboard.html`) for managing confirmed Web Store and AI Agent orders.

### Features
1. **Staff Login (`/delivery/login`)**: Basic staff authentication (`delivery` / `pakbuild2026`).
2. **Dashboard Overview (`/delivery`)**: Live KPI counters (`Total`, `Confirmed`, `Pending Delivery`, `Dispatched`, `Delivered`), status filter tabs, and search by Order ID, customer name, phone, or address.
3. **Full Order Details**: Displays Order Reference (`#ORD-xxxx`), source (`AI Agent` vs `Web Store`), recommended vehicle, customer contact info, delivery address, line items, quantities, and total amount.
4. **Status Workflow Updates**: Update statuses across `Confirmed`, `Pending Delivery`, `Dispatched`, and `Delivered` via dropdown or one-click advance buttons (synced with customer **Track Order**).
5. **Delivery API Endpoints**: `GET /api/delivery/orders` and `POST /api/delivery/orders/<id>/status`.

---

## Phase 7 — Integration, Testing & CCP Demonstration

### Overview
Phase 7 connects every module into one unified Flask platform and provides an interactive **CCP Demo & System Status Hub (`/demo`)**, public order lookup (`GET /api/orders/<id>`), system diagnostics (`GET /api/system/status`), and full end-to-end verification tests (`tests/test_phase7_e2e.py`).

### CCP Requirements Checklist
| Requirement | Implementation | Verified By |
| :--- | :--- | :--- |
| **Web Store & SQLite** | Flask + Bootstrap store (`/` `/products` `/cart` `/checkout`) | `tests/test_phase1.py` |
| **Pre-trained LLM** | Floating widget & `/chat` with system prompt & API logging | `tests/test_phase2.py` |
| **RAG (FAISS)** | Sentence Transformers (`all-MiniLM-L6-v2`) + local FAISS index | `tests/test_phase3.py` |
| **Fine-tuning (LoRA)** | `SmolLM2-135M-Instruct` LoRA adapter on 130 JSONL examples | `tests/test_phase4.py` |
| **Agentic AI** | Tool-calling order agent with deterministic math & confirmation gate | `tests/test_phase5.py` |
| **Delivery Dashboard** | Staff portal (`/delivery`) with `Confirmed` &rarr; `Delivered` workflow | `tests/test_phase6.py` |
| **End-to-End Integration** | Full customer-to-delivery pipeline & demo hub (`/demo`) | `tests/test_phase7_e2e.py` |

### Running the Complete Verification Suite
```bash
python -m unittest discover tests -v
```

---

## Docker Containerization (Windows / Docker Desktop)

See [DOCKER_REPORT.md](DOCKER_REPORT.md) for the complete containerization report, architecture, troubleshooting notes, and test results.

### Quick Start Commands (PowerShell)
```powershell
# (Optional) Create local .env from template
Copy-Item .env.example .env

# Build the Docker image
docker compose build

# Start PakBuild in the background
docker compose up -d

# Check status and logs
docker compose ps
docker compose logs -f

# Stop container while preserving SQLite database volume
docker compose down
```

> **Note**: Do **not** run `docker compose down -v` unless you intentionally want to erase the persistent `cementsteel_pakbuild_data` volume.
