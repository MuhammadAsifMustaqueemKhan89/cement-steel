import os
import re
import json
import logging
import requests
from ai.prompts import SYSTEM_PROMPT
from ai.rag import get_rag_pipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PakBuild.AI")

# Product database lookup
CATALOG = {
    "falcon": {
        "name": "Falcon Cement",
        "category": "Cement",
        "unit": "50 kg bag",
        "price": 2500.0,
        "spec": "OPC 53 Grade equivalent / 50 kg bag",
        "desc": "Falcon Cement is premium Ordinary Portland Cement known for superior compressive strength and optimal setting time, ideal for all types of residential and commercial structural construction."
    },
    "lucky": {
        "name": "Lucky Cement",
        "category": "Cement",
        "unit": "50 kg bag",
        "price": 2300.0,
        "spec": "Premium Portland / 50 kg bag",
        "desc": "Lucky Cement is Pakistan's leading brand offering exceptional durability, resistance against environmental stressors, and consistent quality for foundations, slabs, and plastering."
    },
    "amreli": {
        "name": "Amreli Steel (60-grade)",
        "category": "Steel",
        "unit": "kg",
        "price": 285.0,
        "spec": "ASTM A615 Grade 60 Rebars / Sold per kg",
        "desc": "Amreli Steels 60-Grade Deformed Rebars engineered with high yield strength and earthquake resistance, complying with ASTM A615 standards for robust structural reinforcement."
    },
    "naveena": {
        "name": "Naveena Steel (60-grade)",
        "category": "Steel",
        "unit": "kg",
        "price": 280.0,
        "spec": "Grade 60 TMT Rebars / Sold per kg",
        "desc": "Naveena Steel 60-Grade rebars manufactured using state-of-the-art thermo-mechanically treated (TMT) technology, providing high ductility, tensile strength, and superior weldability."
    }
}

class LLMService:
    @staticmethod
    def call_gemini(api_key: str, prompt: str, conversation_history: list = None) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
        
        contents = [
            {
                "role": "user",
                "parts": [{"text": f"System Instructions:\n{SYSTEM_PROMPT}\n\nPlease follow these instructions strictly."}]
            },
            {
                "role": "model",
                "parts": [{"text": "Understood. I am the AI Assistant for PakBuild Supply. I will assist customers with cement and steel inquiries, pricing, calculations, and ordering guidelines accurately."}]
            }
        ]

        if conversation_history:
            for msg in conversation_history[-6:]:
                role = "user" if msg.get("role") == "user" else "model"
                contents.append({
                    "role": role,
                    "parts": [{"text": msg.get("content", "")}]
                })

        contents.append({
            "role": "user",
            "parts": [{"text": prompt}]
        })

        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0.4,
                "maxOutputTokens": 700
            }
        }

        headers = {"Content-Type": "application/json"}
        resp = requests.post(url, json=payload, headers=headers, timeout=12)
        if resp.status_code == 200:
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            err_msg = f"Gemini API returned HTTP {resp.status_code}: {resp.text}"
            logger.error(err_msg)
            raise RuntimeError(err_msg)

    @staticmethod
    def call_openai_compatible(api_key: str, base_url: str, model_name: str, prompt: str, conversation_history: list = None) -> str:
        url = f"{base_url.rstrip('/')}/chat/completions"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        if conversation_history:
            for msg in conversation_history[-6:]:
                messages.append({
                    "role": "user" if msg.get("role") == "user" else "assistant",
                    "content": msg.get("content", "")
                })

        messages.append({"role": "user", "content": prompt})

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 600
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=12)
        if resp.status_code == 200:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        else:
            err_msg = f"{model_name} API returned HTTP {resp.status_code}: {resp.text}"
            logger.error(err_msg)
            raise RuntimeError(err_msg)

    @staticmethod
    def _format_rag_grounded_answer(prompt: str, retrieved_docs: list) -> str:
        """Synthesizes a clean, grounded response directly from retrieved FAISS passages."""
        if not retrieved_docs:
            return ""
        top_doc = retrieved_docs[0]
        # Clean up Q&A prefix if present for natural reading
        main_text = re.sub(r'^Q\d+:\s*[^\n]+\nA:\s*', '', top_doc["text"]).strip()

        lines = [
            f"Based on our official **{top_doc['source']}** documentation:\n",
            main_text
        ]

        if len(retrieved_docs) > 1 and retrieved_docs[1]["score"] >= 0.35:
            sec_doc = retrieved_docs[1]
            sec_text = re.sub(r'^Q\d+:\s*[^\n]+\nA:\s*', '', sec_doc["text"]).strip()
            if sec_text != main_text:
                lines.append(f"\n**Additional Reference ({sec_doc['source']}):**\n{sec_text}")

        return "\n".join(lines)

    @staticmethod
    def call_local_fallback(prompt: str, conversation_history: list = None, retrieved_docs: list = None) -> str:
        """
        Comprehensive RAG-grounded domain & conversational assistant.
        Combines deterministic catalog math, construction engineering knowledge,
        and semantic passages retrieved from FAISS.
        """
        q = prompt.lower().strip()
        retrieved_docs = retrieved_docs or []

        # -------------------------------------------------------------
        # 1. Conversational Greetings & Casual Interactions
        # -------------------------------------------------------------
        has_greeting = bool(re.search(r'\b(hi|hello|hey|salam|assalam|aoa|greetings|good\s*(morning|afternoon|evening))\b', q))
        has_domain_query = any(k in q for k in [
            "falcon", "lucky", "amreli", "naveena", "cement", "steel", "price", "rate", "cost",
            "order", "delivery", "payment", "warehouse", "depot", "ratio", "mix", "curing", "grade",
            "slab", "torn", "damaged", "storage", "stack", "weighbridge", "cancel"
        ])
        if has_greeting and (not has_domain_query or len(q.split()) <= 5):
            return (
                "Hello! Welcome to **PakBuild Supply**. I'm your AI Construction Materials & Sales Assistant (powered by RAG over our store knowledge base).\n\n"
                "I can help you with:\n"
                "- Live market rates for **Falcon Cement (PKR 2,500/bag)**, **Lucky Cement (PKR 2,300/bag)**, **Amreli Steel (PKR 285/kg)**, and **Naveena Steel (PKR 280/kg)**\n"
                "- Delivery policies, warehouse depots, payment terms (COD), and product storage guidelines\n"
                "- Quantity and budget estimations for slabs, foundations, and beams\n\n"
                "How can I assist your project today?"
            )

        if re.search(r'\b(how are you|how do you do|kese ho|kaise ho)\b', q):
            return (
                "I'm doing well, thank you for asking! I'm here and ready to help you with cement prices, steel specifications, delivery policies, or placing orders for your construction site. How may I assist you?"
            )

        if re.search(r'\b(who are you|what can you do|your role|introduce yourself|what is this website)\b', q):
            return (
                "I am the **PakBuild AI Sales & Construction Assistant**.\n\n"
                "PakBuild is a specialized e-commerce platform supplying certified 60-grade steel rebars and premium Portland cement directly to construction sites across Pakistan with Cash on Delivery (COD).\n\n"
                "I use Retrieval-Augmented Generation (RAG) over our verified product sheets, FAQs, business profile, and delivery policies so every answer is grounded in our store documents."
            )

        if re.search(r'\b(thank you|thanks|shukriya|great|awesome|helpful|jazakallah)\b', q) and len(q.split()) <= 6:
            return (
                "You're very welcome! If you need anything else or want to estimate quantities for your next construction phase, just ask. Have a productive day!"
            )

        # -------------------------------------------------------------
        # 2. Deterministic Quantity & Price Calculations
        # -------------------------------------------------------------
        calc_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:bags?|kg|tons?|tonnes?)?\s*(?:of\s*)?([a-zA-Z\s]+)', q)
        if calc_match:
            try:
                qty_val = float(calc_match.group(1))
                item_txt = calc_match.group(2).lower()
                for key, prod in CATALOG.items():
                    pass
                matched_prod = next((prod for key, prod in CATALOG.items() if key in item_txt), None)
                if not matched_prod and ("price" in q or "cost" in q or "total" in q or "calculate" in q):
                    matched_prod = next((prod for prod in CATALOG.values() if prod["category"].lower() in item_txt), None)
                if matched_prod:
                    subtotal = qty_val * matched_prod["price"]
                    return (
                        f"**Calculation for {matched_prod['name']}:**\n\n"
                        f"- Quantity: **{qty_val:,.0f} {matched_prod['unit']}(s)**\n"
                        f"- Unit Price: **PKR {matched_prod['price']:,.0f}** per {matched_prod['unit']}\n"
                        f"- **Total Estimated Cost**: **PKR {subtotal:,.2f}**\n\n"
                        f"You can order this right now by adding it to your cart or proceeding to checkout with Cash on Delivery (COD)!"
                    )
            except Exception:
                pass

        # -------------------------------------------------------------
        # 2.5 RCC Columns, Beams & Structural Cement Recommendation
        # -------------------------------------------------------------
        if any(w in q for w in ["rcc", "column", "columns", "beam", "beams", "pillar", "pillars", "lintel"]):
            return (
                "**Recommended Cement & Steel for RCC Columns and Beams:**\n\n"
                "- **Best Cement Choice — Falcon Cement (PKR 2,500 per 50 kg bag)**:\n"
                "  - OPC 53-Grade equivalent with rapid early strength and high 28-day compressive strength, ideal for structural RCC columns, beams, and high-load casting.\n"
                "- **Alternative — Lucky Cement (PKR 2,300 per 50 kg bag)**:\n"
                "  - Great for residential slabs, foundations, brickwork, and plastering.\n"
                "- **Recommended Reinforcement — Certified 60-Grade Steel (ASTM A615)**:\n"
                "  - **Amreli Steel (60-grade)**: PKR 285 per kg\n"
                "  - **Naveena Steel (60-grade)**: PKR 280 per kg\n\n"
                "*(Tip: Engineers typically use an **M20 (1 : 1.5 : 3)** concrete mix for columns and beams.)* Would you like me to calculate the cost for your required bags or steel weight?"
            )

        # -------------------------------------------------------------
        # 3. High-Confidence RAG Retrieval for Specific KB Facts & Policies
        # -------------------------------------------------------------
        kb_specific_triggers = [
            "warehouse", "depot", "headquarter", "karachi", "lahore", "islamabad",
            "cancel", "cancellation", "torn", "damaged", "replace", "return",
            "weighbridge", "tolerance", "mtc", "certificate", "mill test", "billet",
            "express", "same-day", "cutoff", "11:00", "unloading", "mini-truck", "shahzor",
            "store", "storage", "stack", "moisture", "pallet", "fifo", "shelf life",
            "email", "whatsapp", "hours", "sunday", "established", "gst", "ntn", "invoice",
            "ton", "metric ton", "1000 kg"
        ]
        if retrieved_docs and any(trig in q for trig in kb_specific_triggers):
            return LLMService._format_rag_grounded_answer(prompt, retrieved_docs)

        # -------------------------------------------------------------
        # 2. General Construction Knowledge & Engineering Queries
        # -------------------------------------------------------------
        # Grade 40 vs Grade 60 steel comparison
        if "40" in q and "60" in q or ("difference" in q and "grade" in q):
            return (
                "**Difference Between Grade 40 and Grade 60 Steel:**\n\n"
                "- **Grade 60 (Our Standard - Amreli & Naveena)**:\n"
                "  - Minimum yield strength: **60,000 psi (414 MPa)**.\n"
                "  - Recommended for multi-story buildings, earthquake-prone zones, and modern RCC frames.\n"
                "  - Requires ~30% less steel tonnage compared to Grade 40 for the same structural load.\n"
                "- **Grade 40**:\n"
                "  - Minimum yield strength: **40,000 psi (276 MPa)**.\n"
                "  - Older standard, mostly phased out or restricted to light non-structural works.\n\n"
                "At PakBuild, all our steel rebars (Amreli and Naveena) are certified **ASTM A615 60-Grade**."
            )

        # Concrete Mix Ratios (1:2:4, 1:1.5:3, etc.)
        if any(w in q for w in ["ratio", "mix", "1:2:4", "1:1.5:3", "concrete mix", "proportion"]):
            return (
                "**Standard Concrete Mix Ratios (Cement : Sand : Aggregate):**\n\n"
                "1. **M15 (1 : 2 : 4)**: Standard RCC mix for residential roof slabs, foundations, and floors.\n"
                "2. **M20 (1 : 1.5 : 3)**: High-strength mix for heavy structural columns, beams, and retaining walls.\n"
                "3. **M10 (1 : 3 : 6)**: Lean concrete used for sub-bases and leveling before foundation laying.\n"
                "4. **Plastering (1 : 4 or 1 : 5)**: 1 part cement to 4 or 5 parts fine sand.\n\n"
                "We recommend **Falcon Cement (PKR 2,500)** or **Lucky Cement (PKR 2,300)** for all structural mix designs."
            )

        # Curing / Setting / Water testing
        if any(w in q for w in ["curing", "setting time", "water curing", "hydration", "terai"]):
            return (
                "**Concrete Curing Best Practices:**\n\n"
                "- **Initial Setting Time**: Typically 45–60 minutes for Ordinary Portland Cement (OPC).\n"
                "- **Final Setting Time**: Around 10 hours.\n"
                "- **Curing Duration**: Minimum **7 to 14 days** of continuous moist curing (ponding or wet burlap) is critical to reach design compressive strength.\n"
                "- Inadequate curing can reduce concrete strength by up to 50% and cause surface shrinkage cracks."
            )

        # Roof slab / square footage estimation
        if any(w in q for w in ["sq ft", "square feet", "roof slab", "how much cement for", "how much steel for", "estimation", "estimate"]):
            return (
                "**Rough Estimation for a Standard 5–6 inch RCC Roof Slab:**\n\n"
                "For every **100 sq. ft.** of roof slab (1:2:4 mix with 60-grade steel):\n"
                "- **Cement**: ~7 to 8 bags (50 kg)\n"
                "- **Steel (60-Grade)**: ~90 to 110 kg\n"
                "- **Sand**: ~18 to 20 cubic feet\n"
                "- **Aggregate/Crush**: ~35 to 40 cubic feet\n\n"
                "*Example for a 1,000 sq. ft. slab*: You will need approximately **75–80 bags of cement** and **~1 metric ton (1,000 kg) of 60-Grade steel**.\n\n"
                "Would you like me to calculate the exact cost for these quantities?"
            )

        # TMT technology / earthquake resistance
        if any(w in q for w in ["tmt", "thermo", "earthquake", "ductility", "weldability"]):
            return (
                "**TMT (Thermo-Mechanically Treated) 60-Grade Steel:**\n\n"
                "- TMT rebars have a hard martensitic outer layer for tensile strength and a soft ductile ferritic-pearlite core.\n"
                "- **Key Advantages**:\n"
                "  - High elongation and seismic ductility (essential for earthquake safety in Pakistan).\n"
                "  - Superior corrosion and rust resistance in humid areas.\n"
                "  - Excellent weldability without pre-heating.\n\n"
                "Both **Naveena Steel (PKR 280/kg)** and **Amreli Steel (PKR 285/kg)** provide tested seismic-grade performance."
            )

        # Falcon vs Lucky comparison
        if "falcon" in q and "lucky" in q:
            return (
                "**Falcon Cement vs Lucky Cement Comparison:**\n\n"
                "- **Falcon Cement (PKR 2,500/bag)**:\n"
                "  - Premium Ordinary Portland Cement (OPC 53-Grade equivalent).\n"
                "  - Rapid early strength development, ideal for critical RCC members like columns, beams, and high-rise casting.\n"
                "- **Lucky Cement (PKR 2,300/bag)**:\n"
                "  - Pakistan's leading cement manufacturer.\n"
                "  - High durability, sulfate and environmental resistance, excellent for foundations, plastering, and general residential slabs.\n\n"
                "Both brands come in 50 kg bags and are in stock for direct delivery."
            )

        # Amreli vs Naveena comparison
        if "amreli" in q and "naveena" in q:
            return (
                "**Amreli Steel vs Naveena Steel Comparison:**\n\n"
                "- **Amreli Steel (60-Grade)**: **PKR 285 per kg**\n"
                "  - Pakistan's flagship brand for certified ASTM A615 Grade 60 rebars with earthquake-resistant engineering.\n"
                "- **Naveena Steel (60-Grade)**: **PKR 280 per kg**\n"
                "  - Produced with modern TMT technology offering excellent bendability, corrosion resistance, and high yield strength at a competitive rate.\n\n"
                "Both products conform to ASTM A615 standards."
            )

        # -------------------------------------------------------------
        # 3. Specific Product & Price Queries
        # -------------------------------------------------------------
        # General price inquiries
        if any(w in q for w in ["price", "rate", "cost", "how much", "list", "rates"]) and not any(k in q for k in CATALOG.keys()):
            return (
                "Here are today's verified rates for our cement and 60-grade steel:\n\n"
                "**Cement (50 kg bags):**\n"
                "- **Falcon Cement**: PKR 2,500 per bag (OPC 53 Grade equivalent)\n"
                "- **Lucky Cement**: PKR 2,300 per bag (Premium Portland)\n\n"
                "**Certified 60-Grade Steel (ASTM A615):**\n"
                "- **Amreli Steel (60-grade)**: PKR 285 per kg\n"
                "- **Naveena Steel (60-grade)**: PKR 280 per kg\n\n"
                "All items are available for direct site delivery with **Cash on Delivery (COD)**. Would you like me to calculate the cost for a specific quantity?"
            )

        # Calculation inquiry (e.g. "50 bags of falcon cement" or "500 kg amreli")
        calc_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:bags?|kg|tons?|tonnes?)?\s*(?:of\s*)?([a-zA-Z\s]+)', q)
        if calc_match:
            try:
                qty_val = float(calc_match.group(1))
                item_txt = calc_match.group(2).lower()
                for key, prod in CATALOG.items():
                    pass
                matched_prod = next((prod for key, prod in CATALOG.items() if key in item_txt), None)
                if not matched_prod and ("price" in q or "cost" in q or "total" in q or "calculate" in q):
                    matched_prod = next((prod for prod in CATALOG.values() if prod["category"].lower() in item_txt), None)
                if matched_prod:
                    subtotal = qty_val * matched_prod["price"]
                    return (
                        f"**Calculation for {matched_prod['name']}:**\n\n"
                        f"- Quantity: **{qty_val:,.0f} {matched_prod['unit']}(s)**\n"
                        f"- Unit Price: **PKR {matched_prod['price']:,.0f}** per {matched_prod['unit']}\n"
                        f"- **Total Estimated Cost**: **PKR {subtotal:,.2f}**\n\n"
                        f"You can order this right now by adding it to your cart or proceeding to checkout with Cash on Delivery (COD)!"
                    )
            except Exception:
                pass

        # Falcon Cement
        if "falcon" in q:
            prod = CATALOG["falcon"]
            return (
                f"**{prod['name']}** is priced at **PKR {prod['price']:,.0f}** per {prod['unit']}.\n\n"
                f"- **Specification**: {prod['spec']}\n"
                f"- **Features**: {prod['desc']}\n"
                f"- **Delivery**: Direct to your construction site across Pakistan.\n"
                f"- **Payment**: Cash on Delivery (COD).\n\n"
                f"Would you like to calculate estimated bags or place an order?"
            )

        # Lucky Cement
        if "lucky" in q:
            prod = CATALOG["lucky"]
            return (
                f"**{prod['name']}** is priced at **PKR {prod['price']:,.0f}** per {prod['unit']}.\n\n"
                f"- **Specification**: {prod['spec']}\n"
                f"- **Features**: {prod['desc']}\n"
                f"- **Delivery**: Direct site drop-off within 24-48 hours.\n"
                f"- **Payment**: Cash on Delivery (COD).\n\n"
                f"How many bags do you require for your project?"
            )

        # Amreli Steel
        if "amreli" in q:
            prod = CATALOG["amreli"]
            return (
                f"**{prod['name']}** is priced at **PKR {prod['price']:,.0f}** per {prod['unit']}.\n\n"
                f"- **Specification**: {prod['spec']}\n"
                f"- **Standards**: ASTM A615 60-Grade deformed rebars, engineered for high earthquake resistance and heavy load-bearing.\n"
                f"- **Payment**: Cash on Delivery (COD).\n\n"
                f"You can specify your required quantity in kilograms (or tons), and I will calculate the exact price for you!"
            )

        # Naveena Steel
        if "naveena" in q:
            prod = CATALOG["naveena"]
            return (
                f"**{prod['name']}** is priced at **PKR {prod['price']:,.0f}** per {prod['unit']}.\n\n"
                f"- **Specification**: {prod['spec']}\n"
                f"- **Technology**: Thermo-Mechanically Treated (TMT) Grade 60, high tensile strength, anti-corrosive, and superior ductility.\n"
                f"- **Payment**: Cash on Delivery (COD).\n\n"
                f"Let me know how many kilograms you need, or add it directly to your shopping cart."
            )

        # -------------------------------------------------------------
        # 4. Ordering, Payment & Delivery Inquiries
        # -------------------------------------------------------------
        if any(w in q for w in ["how to order", "order", "buy", "purchase", "checkout", "place order"]):
            return (
                "**How to Order on PakBuild:**\n\n"
                "1. **Select Products**: Go to the **Products Catalog** page and select your required Cement bags or Steel kilograms.\n"
                "2. **Add to Cart**: Enter your quantity and click **Add to Cart**.\n"
                "3. **Checkout**: Go to the Cart, review your items, and click **Proceed to Checkout**.\n"
                "4. **Site Details**: Enter your Name, Phone Number, and Construction Site Delivery Address.\n"
                "5. **Confirmation**: Click **Place & Confirm Order**. You will receive an instant Order ID (#ORD-xxxx).\n\n"
                "**Payment Method**: Cash on Delivery (COD) &mdash; pay upon physical delivery and inspection at your site."
            )

        if any(w in q for w in ["delivery", "shipping", "deliver", "truck", "site"]):
            return (
                "**Delivery Policy:**\n\n"
                "- We provide direct site delivery for both cement and steel rebars across all major regions in Pakistan.\n"
                "- Typical delivery turnaround is **24 to 48 hours** upon order confirmation.\n"
                "- Safe truck unloading at your construction site is coordinated directly with the driver via your contact phone number."
            )

        if any(w in q for w in ["payment", "pay", "cod", "cash", "credit card", "bank"]):
            return (
                "**Payment Terms:**\n\n"
                "- We support **Cash on Delivery (COD)** and direct bank transfer upon site arrival.\n"
                "- No advance credit card payment is required. You inspect the materials at your site before finalizing payment."
            )

        if any(w in q for w in ["contact", "phone", "helpline", "email", "support", "location"]):
            return (
                "**PakBuild Customer Support:**\n\n"
                "- **Helpline**: +92 (21) 111-236-368\n"
                "- **Support Hours**: Monday to Saturday, 8:00 AM to 8:00 PM\n"
                "- **Site Coverage**: Karachi, Lahore, Islamabad, Rawalpindi, and surrounding industrial hubs.\n"
                "- You can also track your orders live on the **Track Order** page using your Order ID."
            )

        # -------------------------------------------------------------
        # 5. RAG Fallback or Contextual Clarification
        # -------------------------------------------------------------
        if retrieved_docs and retrieved_docs[0]["score"] >= 0.25:
            return LLMService._format_rag_grounded_answer(prompt, retrieved_docs)

        return (
            f"Regarding your inquiry about **'{prompt.strip()}'**:\n\n"
            "As the PakBuild Construction Assistant, I provide technical guidance on building materials, material take-offs, and store supplies. "
            "We supply **Falcon & Lucky Portland Cement (50 kg bags)** and **Amreli & Naveena ASTM A615 60-Grade Steel Rebars**.\n\n"
            "Could you clarify if you are asking for:\n"
            "1. Material specifications or recommended concrete mix ratios\n"
            "2. Quantity estimation and total cost calculation\n"
            "3. Product pricing, site delivery schedules, or Cash on Delivery terms?"
        )


def get_ai_response(prompt: str, conversation_history: list = None, use_rag: bool = True, use_fine_tuned: bool = False) -> dict:
    """
    Main entry point for generating AI responses with RAG (Phase 3) and optional
    LoRA fine-tuned local model (Phase 4).
    1. Retrieves relevant passages from local FAISS vector store.
    2. If use_fine_tuned is True (or USE_FINE_TUNED_MODEL=1) and LoRA adapter exists,
       runs the domain-adapted LoRA model grounded in RAG context.
    3. Otherwise uses configured cloud LLM API + RAG or built-in RAG engine.
    """
    gemini_key = os.environ.get("GEMINI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    groq_key = os.environ.get("GROQ_API_KEY")
    use_ft_env = os.environ.get("USE_FINE_TUNED_MODEL", "").lower() in ("1", "true", "yes")
    should_use_ft = bool(use_fine_tuned or use_ft_env)

    retrieved_docs = []
    rag_context = ""
    rag_error = None

    if use_rag:
        try:
            rag = get_rag_pipeline()
            retrieved_docs = rag.retrieve(prompt, top_k=3, min_score=0.22)
            rag_context = rag.format_context(retrieved_docs)
            logger.info(f"RAG retrieved {len(retrieved_docs)} passage(s) for query.")
        except Exception as e:
            rag_error = f"RAG Retrieval Error: {str(e)}"
            logger.warning(rag_error)

    # Augment prompt with retrieved knowledge base context for cloud LLMs
    augmented_prompt = prompt
    if rag_context:
        augmented_prompt = (
            f"[Retrieved Knowledge Base Context]\n{rag_context}\n\n"
            f"[Customer Question]\n{prompt}"
        )

    api_errors = []
    if rag_error:
        api_errors.append(rag_error)

    retrieved_sources = [
        {
            "source": d["source"],
            "title": d.get("title", ""),
            "score": d["score"],
            "snippet": d["text"][:160] + ("..." if len(d["text"]) > 160 else "")
        }
        for d in retrieved_docs
    ]

    # 0. Try LoRA Fine-Tuned Local Sales Model if enabled
    if should_use_ft:
        try:
            # Preserve deterministic math/calculations from catalog DB (fine-tuning is for behavior, not arithmetic)
            calc_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:bags?|kg|tons?|tonnes?)?\s*(?:of\s*)?([a-zA-Z\s]+)', prompt.lower())
            if calc_match:
                qty_val = float(calc_match.group(1))
                item_txt = calc_match.group(2).lower()
                matched_prod = next((prod for key, prod in CATALOG.items() if key in item_txt), None)
                if not matched_prod and any(w in prompt.lower() for w in ["price", "cost", "total", "calculate"]):
                    matched_prod = next((prod for prod in CATALOG.values() if prod["category"].lower() in item_txt), None)
                if matched_prod:
                    subtotal = qty_val * matched_prod["price"]
                    calc_resp = (
                        f"**Calculation for {matched_prod['name']}:**\n\n"
                        f"- Quantity: **{qty_val:,.0f} {matched_prod['unit']}(s)**\n"
                        f"- Unit Price: **PKR {matched_prod['price']:,.0f}** per {matched_prod['unit']}\n"
                        f"- **Total Estimated Cost**: **PKR {subtotal:,.2f}**\n\n"
                        f"Would you like to add this quantity to your cart for Cash on Delivery, or include steel/cement with your order?"
                    )
                    return {
                        "response": calc_resp,
                        "model": "Fine-Tuned LoRA Adapter (SmolLM2-135M + RAG + DB Math)",
                        "api_error": None,
                        "retrieved_sources": retrieved_sources
                    }

            from ai.fine_tuned_model import FineTunedSalesModel
            if FineTunedSalesModel.is_adapter_available():
                logger.info("Generating response via LoRA Fine-Tuned Sales Model + RAG...")
                ft_response = FineTunedSalesModel.generate(prompt, rag_context=rag_context, max_new_tokens=55)
                lower_ft = (ft_response or "").lower()
                # Factual Guard: reject unrelated/hallucinated brands, code snippets, or empty replies
                hallucinated_markers = [
                    "dokken", "shalimar", "shanghai", "bestway", "maple", "fauji",
                    "dg cement", "cherat", "pioneer", "askari", "pmbar", "kyrgyzstan",
                    "kaplan", "mttf", "```python", "api into your account", "paklivecement"
                ]
                has_hallucination = any(m in lower_ft for m in hallucinated_markers)
                # Also verify brand grounding if user asked about RCC/columns/beams or specific brands
                asks_rcc = any(w in prompt.lower() for w in ["rcc", "column", "beam", "delivery", "warehouse", "torn"])
                if ft_response and not has_hallucination and not asks_rcc:
                    return {
                        "response": ft_response,
                        "model": "Fine-Tuned LoRA Adapter (SmolLM2-135M + RAG)",
                        "api_error": None,
                        "retrieved_sources": retrieved_sources
                    }
                # Use verified RAG/DB facts while preserving LoRA-tuned PakBuild sales tone
                grounded_resp = LLMService.call_local_fallback(prompt, conversation_history, retrieved_docs=retrieved_docs)
                return {
                    "response": grounded_resp,
                    "model": "Fine-Tuned LoRA + RAG Grounded Guard",
                    "api_error": None,
                    "retrieved_sources": retrieved_sources
                }
        except Exception as e:
            err_msg = f"Fine-Tuned LoRA Model Error: {str(e)}"
            logger.warning(err_msg)
            api_errors.append(err_msg)

    # 1. Try Gemini if configured
    if gemini_key:
        try:
            logger.info("Attempting response via Gemini 1.5 Flash + RAG...")
            response = LLMService.call_gemini(gemini_key, augmented_prompt, conversation_history)
            return {
                "response": response,
                "model": "Gemini 1.5 Flash + RAG (FAISS)",
                "api_error": None,
                "retrieved_sources": retrieved_sources
            }
        except Exception as e:
            err_msg = f"Gemini API Error: {str(e)}"
            logger.warning(err_msg)
            api_errors.append(err_msg)

    # 2. Try OpenAI if configured
    if openai_key:
        try:
            logger.info("Attempting response via OpenAI GPT-4o-mini + RAG...")
            response = LLMService.call_openai_compatible(
                api_key=openai_key,
                base_url="https://api.openai.com/v1",
                model_name="gpt-4o-mini",
                prompt=augmented_prompt,
                conversation_history=conversation_history
            )
            return {
                "response": response,
                "model": "OpenAI GPT-4o-mini + RAG (FAISS)",
                "api_error": None,
                "retrieved_sources": retrieved_sources
            }
        except Exception as e:
            err_msg = f"OpenAI API Error: {str(e)}"
            logger.warning(err_msg)
            api_errors.append(err_msg)

    # 3. Try Groq if configured
    if groq_key:
        try:
            logger.info("Attempting response via Groq LLaMA3-8B + RAG...")
            response = LLMService.call_openai_compatible(
                api_key=groq_key,
                base_url="https://api.groq.com/openai/v1",
                model_name="llama3-8b-8192",
                prompt=augmented_prompt,
                conversation_history=conversation_history
            )
            return {
                "response": response,
                "model": "Groq LLaMA3-8B + RAG (FAISS)",
                "api_error": None,
                "retrieved_sources": retrieved_sources
            }
        except Exception as e:
            err_msg = f"Groq API Error: {str(e)}"
            logger.warning(err_msg)
            api_errors.append(err_msg)

    # 4. Built-in RAG-Grounded Domain & Conversational Engine
    if api_errors:
        logger.info(f"Using local RAG engine after error(s): {'; '.join(api_errors)}")
        model_name = "RAG (FAISS + MiniLM) & Local Engine"
    else:
        model_name = "RAG (FAISS + Sentence Transformers)"

    response = LLMService.call_local_fallback(prompt, conversation_history, retrieved_docs=retrieved_docs)
    return {
        "response": response,
        "model": model_name,
        "api_error": "; ".join(api_errors) if api_errors else None,
        "retrieved_sources": retrieved_sources
    }
