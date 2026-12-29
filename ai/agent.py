"""
Single Tool-Calling AI Agent for Cement & Steel Order Processing (Phase 5).

Workflow:
1. Identify order intent from conversation (while letting informational/FAQ questions go to RAG/LLM).
2. Look up product names, prices, and units via `lookup_product`.
3. Calculate quantities and totals via deterministic `calculate_order_totals`.
4. Collect missing customer details (name, phone, delivery address) with strict validation.
5. Present a complete Final Order Summary and wait for EXPLICIT customer confirmation.
6. Upon explicit confirmation, call `create_order_tool` + `forward_to_delivery_tool`.
"""
import re
import copy
import logging
from typing import Dict, List, Optional, Tuple
from ai.tools import (
    lookup_product,
    calculate_order_totals,
    create_order_tool,
    forward_to_delivery_tool,
)

logger = logging.getLogger("PakBuild.OrderAgent")

EMPTY_DRAFT = {
    "active": False,
    "items": [],           # [{"product_id": int, "quantity": float}]
    "customer_name": None,
    "customer_phone": None,
    "delivery_address": None,
    "notes": "",
    "awaiting_confirmation": False,
    "last_requested_field": None,
}

NON_NAME_WORDS = {
    "deliver", "delivery", "construction", "site", "cement", "steel", "sarya",
    "price", "prices", "cost", "rate", "rates", "order", "orders", "bag", "bags",
    "kg", "ton", "tons", "what", "which", "how", "when", "where", "why", "who",
    "can", "could", "do", "does", "did", "is", "are", "was", "were", "will",
    "would", "should", "tell", "explain", "compare", "difference", "recommend",
    "best", "good", "rcc", "column", "columns", "beam", "beams", "slab", "slabs",
    "foundation", "plaster", "plastering", "mix", "ratio", "curing", "hello", "hi",
    "hey", "salam", "thanks", "thank", "yes", "no", "confirm", "cancel", "help",
    "falcon", "lucky", "amreli", "naveena", "building", "house", "home", "material",
    "materials", "address", "phone", "number", "please", "about", "process"
}

GENERIC_NON_ADDRESSES = {
    "a construction site", "construction site", "the construction site",
    "my construction site", "site", "my site", "a site", "home", "my home",
    "house", "my house", "here", "there", "delivery", "construction"
}


class OrderProcessingAgent:
    """Stateful single-agent orchestrator using deterministic store tools."""

    @staticmethod
    def new_draft() -> Dict:
        return copy.deepcopy(EMPTY_DRAFT)

    @staticmethod
    def is_confirmation_message(text: str) -> bool:
        q = text.lower().strip()
        if "?" in q:
            return False
        if any(neg in q for neg in ["not yet", "wait", "maybe", "don't", "do not", "cancel", "change", "modify", "no", "hold on"]):
            return False
        confirm_patterns = [
            r'^\s*(yes|yep|yeah|confirm|confirmed|submit|proceed|approved?|ok|okay|haan|ji)\s*[!.]*$',
            r'\b(yes,?\s*confirm|confirm\s*(?:my|the)?\s*order|place\s*(?:my|the)?\s*order|submit\s*(?:my|the)?\s*order|go\s*ahead|yes\s*place\s*it|ji\s*confirm|haan\s*confirm)\b',
        ]
        return any(re.search(pat, q) for pat in confirm_patterns)

    @staticmethod
    def is_cancellation_message(text: str) -> bool:
        q = text.lower().strip()
        return bool(re.search(r'\b(cancel|abort|nevermind|never\s*mind|discard|stop\s*order|forget\s*it|reset\s*(?:order|draft))\b', q))

    @staticmethod
    def is_informational_question(text: str) -> bool:
        """
        Detects questions or informational queries so they are NEVER misinterpreted
        as a new order, customer name, or delivery address.
        """
        q = text.lower().strip()
        # If user explicitly used labeled fields like "Name: ..." or "Address: ..." it's data, not a question
        if re.search(r'\b(name|phone|address)\s*[:=]', q):
            return False

        # Explicit order action with quantity is an order, not informational
        if re.search(r'\b(?:order|buy|book|purchase)\s+\d+', q) or re.search(r'\bi\s+want\s+to\s+(?:order|buy|book)\b', q):
            return False

        # Question mark or clear interrogative phrasing
        if "?" in q:
            return True

        interrogative_starters = (
            r'^\s*(?:how|what|which|when|where|why|who|do\s+you|can\s+you|could\s+you|'
            r'will\s+you|would\s+you|are\s+you|is\s+there|are\s+there|tell\s+me|explain|'
            r'compare|suggest|recommend|which\s+cement|which\s+steel)\b'
        )
        if re.search(interrogative_starters, q):
            return True

        # Topic queries about delivery process, recommendations, RCC, specs
        if re.search(r'\b(delivery\s+process|how\s+delivery|about\s+delivery|deliver\s+to\s+(?:a\s+)?construction\s+site|rcc\s+columns?|beams?|curing|mix\s+ratio|grade\s+40)\b', q):
            return True

        return False

    @staticmethod
    def is_valid_customer_name(candidate: str) -> bool:
        """Validates that a string looks like a real person/company name, not a question or sentence."""
        if not candidate:
            return False
        s = candidate.strip()
        if "?" in s or len(s) < 2 or len(s) > 55:
            return False
        if any(ch.isdigit() for ch in s):
            return False
        words = [w.strip(".,'-").lower() for w in s.split() if w.strip(".,'-")]
        if not words or len(words) > 5:
            return False
        if any(w in NON_NAME_WORDS for w in words):
            return False
        return bool(re.match(r"^[A-Za-z][A-Za-z\s.'&-]+$", s))

    @staticmethod
    def is_valid_delivery_address(candidate: str) -> bool:
        """Validates that a string is a concrete delivery address rather than a question or generic phrase."""
        if not candidate:
            return False
        s = candidate.strip(" .,")
        lower = s.lower()
        if "?" in s or len(s) < 6:
            return False
        if lower in GENERIC_NON_ADDRESSES:
            return False
        if re.search(r'^\s*(?:how|what|which|when|where|why|do\s+you|can\s+you|is\s+there|are\s+you|tell\s+me|explain)\b', lower):
            return False
        # Must contain at least 2 meaningful words (e.g., "Gulberg Lahore", "Plot 42 Karachi")
        words = [w for w in re.split(r'[\s,]+', s) if w]
        if len(words) < 2:
            return False
        return True

    @staticmethod
    def is_fresh_new_order(text: str) -> bool:
        """Detects when the customer is initiating a fresh new order (vs modifying an existing draft)."""
        q = text.lower().strip()
        is_modification = bool(re.search(r'\b(also|add|plus|change|update|modify|instead|make\s+it|include)\b', q))
        if is_modification:
            return False
        return bool(re.search(
            r'\b(new\s+order|start\s+over|i\s+want\s+to\s+(?:order|buy|book)|i\'d\s+like\s+to\s+(?:order|buy)|place\s+(?:an?\s+)?order\s+for|order\s+\d+|buy\s+\d+|book\s+\d+)\b',
            q
        ))

    @staticmethod
    def detect_order_intent(text: str, draft: Dict) -> bool:
        """Determines whether the message starts or continues an order workflow."""
        q = text.lower().strip()

        # Never hijack informational/technical/delivery questions
        if OrderProcessingAgent.is_informational_question(text):
            return False

        # If an order draft is active, handle cancellations, confirmations, item updates, or detail inputs
        if draft and draft.get("active"):
            return True

        # Explicit order triggers for starting a new draft
        order_triggers = [
            r'\b(i\s+want\s+to\s+(?:order|buy|purchase|book)|i\'d\s+like\s+to\s+(?:order|buy)|please\s+(?:order|book)|place\s+(?:an?\s+)?order|make\s+(?:an?\s+)?order|book\s+(?:an?\s+)?order|start\s+(?:an?\s+)?order)\b',
            r'\b(?:order|buy|book|purchase)\s+\d+',
            r'\b(?:send|deliver)\s+\d+\s*(?:bags?|kg|tons?|tonnes?)\b',
            r'\b(mangwan[ai]|mangwana\s+hai|order\s+karna|kharidna\s+hai)\b',
        ]
        return any(re.search(pat, q) for pat in order_triggers)

    @staticmethod
    def extract_phone(text: str) -> Optional[str]:
        """Extracts a Pakistani or standard numeric phone number (>= 7 digits)."""
        patterns = [
            r'(?:\+?92[\s-]?|0)3\d{2}[\s-]?\d{7}\b',
            r'(?:\+?92[\s-]?|0)\d{2,3}[\s-]?\d{7,8}\b',
            r'\b\d{4}[\s-]?\d{7}\b',
        ]
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                return m.group(0).strip()

        m_lbl = re.search(r'(?:phone|mobile|cell|contact|tel|number)\s*[:=\-]?\s*([+\d\s\-()]{7,18})', text, re.I)
        if m_lbl:
            digits = "".join(c for c in m_lbl.group(1) if c.isdigit())
            if len(digits) >= 7:
                return m_lbl.group(1).strip()
        return None

    @staticmethod
    def extract_items_from_message(text: str, existing_items: List[Dict], tools_used: List[str]) -> Tuple[List[Dict], bool]:
        """
        Extracts product quantities from the message using `lookup_product`.
        Returns (updated_items_list, items_changed_flag).
        """
        cleaned = re.sub(r'(?:\+?92[\s-]?|0)\d{2,3}[\s-]?\d{7,8}', ' ', text)

        found_updates: Dict[int, float] = {}
        pattern_qty_first = re.compile(
            r'(\d+(?:\.\d+)?)\s*(bags?|bori(?:yan)?|kgs?|kilograms?|tons?|tonnes?)?\s*(?:of\s+)?'
            r'(falcon(?:\s+cement)?|lucky(?:\s+cement)?|amreli(?:\s+steel)?|naveena(?:\s+steel)?)',
            re.I,
        )
        pattern_brand_first = re.compile(
            r'(falcon(?:\s+cement)?|lucky(?:\s+cement)?|amreli(?:\s+steel)?|naveena(?:\s+steel)?)'
            r'(?:\s*\([^)]*\))?\s*(?:to|=|:|for|x)?\s*(\d+(?:\.\d+)?)\s*(bags?|bori(?:yan)?|kgs?|kilograms?|tons?|tonnes?)?',
            re.I,
        )

        for m in pattern_qty_first.finditer(cleaned):
            qty = float(m.group(1))
            unit_txt = (m.group(2) or "").lower()
            brand_txt = m.group(3).lower().split()[0]
            if "ton" in unit_txt:
                qty = qty * 1000.0
            prods = lookup_product(brand_txt)
            if "lookup_product" not in tools_used:
                tools_used.append("lookup_product")
            if prods and qty > 0:
                found_updates[prods[0]["id"]] = qty

        if not found_updates:
            for m in pattern_brand_first.finditer(cleaned):
                brand_txt = m.group(1).lower().split()[0]
                qty = float(m.group(2))
                unit_txt = (m.group(3) or "").lower()
                if "ton" in unit_txt:
                    qty = qty * 1000.0
                prods = lookup_product(brand_txt)
                if "lookup_product" not in tools_used:
                    tools_used.append("lookup_product")
                if prods and qty > 0:
                    found_updates[prods[0]["id"]] = qty

        if not found_updates and len(existing_items) == 1:
            m_chg = re.search(r'\b(?:change|update|make\s+it|set)\s+(?:quantity\s+)?(?:to\s+)?(\d+(?:\.\d+)?)\s*(bags?|kgs?|tons?|tonnes?)?', cleaned, re.I)
            if m_chg:
                qty = float(m_chg.group(1))
                unit_txt = (m_chg.group(2) or "").lower()
                if "ton" in unit_txt:
                    qty *= 1000.0
                if qty > 0:
                    found_updates[existing_items[0]["product_id"]] = qty

        if not found_updates:
            return existing_items, False

        merged_map = {item["product_id"]: item["quantity"] for item in existing_items}
        for pid, qty in found_updates.items():
            merged_map[pid] = qty

        updated_list = [{"product_id": pid, "quantity": q} for pid, q in merged_map.items()]
        return updated_list, True

    @staticmethod
    def extract_customer_details(text: str, draft: Dict) -> Tuple[Dict, bool]:
        """Extracts and validates customer_name, customer_phone, and delivery_address."""
        updated = False
        last_req = draft.get("last_requested_field")

        # 1. Phone extraction
        phone = OrderProcessingAgent.extract_phone(text)
        if phone:
            draft["customer_phone"] = phone
            updated = True

        # 2. Labeled Name extraction
        m_name = re.search(
            r'(?:my\s+name\s+is|i\s+am|name\s*[:=\-])\s*([A-Za-z][A-Za-z\s.\'-]{1,45}?)(?=\s*(?:,|;|\n|\bphone\b|\bmobile\b|\baddress\b|\bdeliver\b|\b03|\+92|\d{5}|$))',
            text,
            re.I,
        )
        if m_name:
            cand_name = m_name.group(1).strip(" ,.;:")
            if OrderProcessingAgent.is_valid_customer_name(cand_name):
                draft["customer_name"] = cand_name
                updated = True

        # 3. Labeled / Natural Address extraction (strictly validated)
        m_addr = re.search(
            r'(?:delivery\s+address\s*(?:is|[:=\-])?|\baddress\s*(?:is|[:=\-])?|deliver\s+(?:it\s+)?to|site\s+(?:is\s+)?(?:at|address)\s*[:=\-]?)\s+'
            r'([^\n]+?)(?=\s*(?:[,;]?\s*\b(?:my\s+name\s+is|name|phone|mobile|cell|contact|notes?|instructions?)\s*[:=\-]?|$))',
            text,
            re.I,
        )
        if not m_addr:
            m_addr = re.search(
                r'\bdeliver\b.+?\bto\s+([A-Za-z0-9][^\n]+?)(?=\s*(?:[,;]?\s*\b(?:my\s+name\s+is|name|phone|mobile|cell|notes?)\s*[:=\-]?|$))',
                text,
                re.I,
            )
        if m_addr:
            cand_addr = m_addr.group(1).strip(" ,.")
            if phone and phone in cand_addr:
                cand_addr = cand_addr.replace(phone, "").strip(" ,.-")
            if OrderProcessingAgent.is_valid_delivery_address(cand_addr):
                draft["delivery_address"] = cand_addr
                updated = True

        # 4. Comma-separated multi-field line: e.g. "Ali Khan, 0300-1234567, Plot 42 DHA Phase 6 Karachi"
        if "," in text and (not draft.get("customer_name") or not draft.get("delivery_address")):
            parts = [p.strip() for p in text.split(",") if p.strip()]
            if len(parts) >= 3 and phone:
                non_phone_parts = [p for p in parts if phone not in p and not re.search(r'^\+?\d[\d\s-]{6,}$', p)]
                if non_phone_parts and not draft.get("customer_name"):
                    first_clean = re.sub(r'^(?:name\s*[:=\-]?\s*)', '', non_phone_parts[0], flags=re.I).strip()
                    if OrderProcessingAgent.is_valid_customer_name(first_clean):
                        draft["customer_name"] = first_clean
                        updated = True
                        non_phone_parts = non_phone_parts[1:]
                if non_phone_parts and not draft.get("delivery_address"):
                    addr_join = ", ".join(non_phone_parts)
                    addr_join = re.sub(r'^(?:address\s*[:=\-]?\s*)', '', addr_join, flags=re.I).strip()
                    if OrderProcessingAgent.is_valid_delivery_address(addr_join) and not re.search(r'\b(order|falcon|lucky|amreli|naveena)\b', addr_join, re.I):
                        draft["delivery_address"] = addr_join
                        updated = True

        # 5. Direct single-field answer when agent asked for a specific missing field
        stripped = text.strip()
        is_command = bool(re.search(r'^\s*(?:cancel|confirm|yes|no)\b', stripped.lower()))
        if not is_command and "?" not in stripped and last_req:
            if last_req == "customer_name" and not draft.get("customer_name") and not phone:
                if OrderProcessingAgent.is_valid_customer_name(stripped):
                    draft["customer_name"] = stripped
                    updated = True
            elif last_req == "delivery_address" and not draft.get("delivery_address"):
                cand_addr = stripped
                if phone and phone in cand_addr:
                    cand_addr = cand_addr.replace(phone, "").strip(" ,.-")
                if OrderProcessingAgent.is_valid_delivery_address(cand_addr):
                    draft["delivery_address"] = cand_addr
                    updated = True

        # 6. Extract optional notes if mentioned
        m_notes = re.search(r'(?:notes?|instructions?)\s*[:=\-]\s*([^\n]+)', text, re.I)
        if m_notes:
            draft["notes"] = m_notes.group(1).strip()

        return draft, updated

    @staticmethod
    def _format_summary(calc: Dict, draft: Dict) -> str:
        lines = ["**Final Order Summary (Awaiting Your Confirmation):**\n"]
        lines.append("**Items:**")
        for item in calc["items"]:
            qty_disp = int(item["quantity"]) if float(item["quantity"]).is_integer() else item["quantity"]
            lines.append(
                f"- **{item['product_name']}**: {qty_disp} {item['unit']}(s) x "
                f"PKR {item['unit_price']:,.0f} = **PKR {item['subtotal']:,.2f}**"
            )
        lines.append(f"\n**Grand Total:** **PKR {calc['total_amount']:,.2f}** (Cash on Delivery)")
        lines.append("\n**Customer & Delivery Details:**")
        lines.append(f"- **Name:** {draft['customer_name']}")
        lines.append(f"- **Phone:** {draft['customer_phone']}")
        lines.append(f"- **Delivery Address:** {draft['delivery_address']}")
        if draft.get("notes"):
            lines.append(f"- **Site Notes:** {draft['notes']}")
        lines.append(
            "\nPlease reply **Confirm** (or **Yes, place order**) to submit this order and forward it "
            "to our Delivery Department, or let me know if you want to make any changes or cancel."
        )
        return "\n".join(lines)

    @classmethod
    def process_message(cls, message: str, session_state: Optional[Dict] = None) -> Dict:
        """
        Main entry point for the AI Order Agent.
        Returns handled=False for informational questions so RAG/LLM answers them directly.
        """
        draft = copy.deepcopy(session_state) if session_state else cls.new_draft()
        if not cls.detect_order_intent(message, draft):
            return {
                "handled": False,
                "response": "",
                "model": "",
                "tools_used": [],
                "order_draft": draft,
                "submitted_order": None,
                "dispatch_info": None,
            }

        # Prevent stale customer details from an earlier abandoned order from leaking into a fresh order
        if draft.get("active") and cls.is_fresh_new_order(message):
            logger.info("Detected fresh new order request; resetting previous draft details.")
            draft = cls.new_draft()

        draft["active"] = True
        tools_used: List[str] = []

        # 1. Handle explicit cancellation
        if cls.is_cancellation_message(message):
            return {
                "handled": True,
                "response": "Your draft order has been cancelled and nothing was submitted. Let me know anytime if you'd like to start a new order or ask about our products!",
                "model": "AI Order Processing Agent (Phase 5)",
                "tools_used": tools_used,
                "order_draft": cls.new_draft(),
                "submitted_order": None,
                "dispatch_info": None,
            }

        # 2. Extract item additions/updates & customer details
        updated_items, items_changed = cls.extract_items_from_message(message, draft.get("items", []), tools_used)
        if items_changed:
            draft["items"] = updated_items
            draft["awaiting_confirmation"] = False

        draft, details_changed = cls.extract_customer_details(message, draft)

        # 3. Check if no products selected yet
        if not draft["items"]:
            all_products = lookup_product("")
            if "lookup_product" not in tools_used:
                tools_used.append("lookup_product")
            catalog_lines = "\n".join(
                f"- **{p['name']}**: PKR {p['price']:,.0f} per {p['unit']}"
                for p in all_products
            )
            draft["last_requested_field"] = "items"
            return {
                "handled": True,
                "response": (
                    "I'd be happy to help you place an order! Here are our available products:\n\n"
                    f"{catalog_lines}\n\n"
                    "Which product(s) and quantity (bags or kg) would you like to order?"
                ),
                "model": "AI Order Processing Agent (Phase 5)",
                "tools_used": tools_used,
                "order_draft": draft,
                "submitted_order": None,
                "dispatch_info": None,
            }

        # 4. Deterministic total calculation via tool
        calc = calculate_order_totals(draft["items"])
        tools_used.append("calculate_order_totals")
        if not calc["valid"]:
            return {
                "handled": True,
                "response": f"There was an issue with the order items: {calc['error']}. Please specify a valid product and quantity.",
                "model": "AI Order Processing Agent (Phase 5)",
                "tools_used": tools_used,
                "order_draft": draft,
                "submitted_order": None,
                "dispatch_info": None,
            }

        # 5. If awaiting explicit confirmation and user explicitly confirmed -> submit & forward!
        if (
            draft.get("awaiting_confirmation")
            and not items_changed
            and cls.is_confirmation_message(message)
        ):
            order_res = create_order_tool(
                customer_name=draft["customer_name"],
                customer_phone=draft["customer_phone"],
                delivery_address=draft["delivery_address"],
                line_items=draft["items"],
                notes=draft.get("notes", ""),
            )
            tools_used.append("create_order_tool")

            if not order_res.get("success"):
                return {
                    "handled": True,
                    "response": f"Could not submit order: {order_res.get('error')}. Please check your details and try again.",
                    "model": "AI Order Processing Agent (Phase 5)",
                    "tools_used": tools_used,
                    "order_draft": draft,
                    "submitted_order": None,
                    "dispatch_info": None,
                }

            dispatch_res = forward_to_delivery_tool(order_res["order_id"])
            tools_used.append("forward_to_delivery_tool")

            return {
                "handled": True,
                "response": (
                    f"**Order Confirmed & Submitted!**\n\n"
                    f"- **Order Reference:** **{order_res['order_ref']}**\n"
                    f"- **Total Payable (COD):** **PKR {order_res['total_amount']:,.2f}**\n"
                    f"- **Status:** Confirmed\n"
                    f"- **Delivery Dispatch:** {dispatch_res['message']}\n\n"
                    f"You can track this order anytime on the **Track Order** page using Order ID `{order_res['order_id']}`."
                ),
                "model": "AI Order Processing Agent (Phase 5)",
                "tools_used": tools_used,
                "order_draft": cls.new_draft(),
                "submitted_order": order_res,
                "dispatch_info": dispatch_res,
            }

        # 6. Collect any missing customer details (name, phone, delivery_address)
        missing_fields = []
        if not draft.get("customer_name"):
            missing_fields.append(("customer_name", "your **full name** (or company name)"))
        if not draft.get("customer_phone"):
            missing_fields.append(("customer_phone", "your **active phone number**"))
        if not draft.get("delivery_address"):
            missing_fields.append(("delivery_address", "your **complete site delivery address**"))

        items_summary_str = ", ".join(
            f"{int(i['quantity']) if float(i['quantity']).is_integer() else i['quantity']} {i['unit']}(s) {i['product_name']}"
            for i in calc["items"]
        )

        if missing_fields:
            draft["awaiting_confirmation"] = False
            draft["last_requested_field"] = missing_fields[0][0]
            missing_prompt = ", ".join(desc for _, desc in missing_fields)

            collected_parts = []
            if draft.get("customer_name"):
                collected_parts.append(f"Name: **{draft['customer_name']}**")
            if draft.get("customer_phone"):
                collected_parts.append(f"Phone: **{draft['customer_phone']}**")
            if draft.get("delivery_address"):
                collected_parts.append(f"Address: **{draft['delivery_address']}**")

            collected_note = ("\nRecorded so far: " + " | ".join(collected_parts)) if collected_parts else ""
            phone_hint = ""
            if missing_fields[0][0] == "customer_phone" and any(ch.isdigit() for ch in message) and not items_changed:
                phone_hint = "\n*(Please enter a valid phone number with at least 7 digits, e.g. `0300-1234567`.)*"

            example_line = ""
            if len(missing_fields) >= 2:
                example_line = "\n*(Example: `Name: Ali Khan, Phone: 0300-1234567, Address: Plot 42, DHA Phase 6, Karachi`)*"

            return {
                "handled": True,
                "response": (
                    f"I've prepared your order calculation:\n"
                    f"- **Items:** {items_summary_str}\n"
                    f"- **Calculated Total:** **PKR {calc['total_amount']:,.2f}** (Cash on Delivery)"
                    f"{collected_note}{phone_hint}\n\n"
                    f"To proceed, please provide {missing_prompt}.{example_line}"
                ),
                "model": "AI Order Processing Agent (Phase 5)",
                "tools_used": tools_used,
                "order_draft": draft,
                "submitted_order": None,
                "dispatch_info": None,
            }

        # 7. All details present -> present Final Order Summary & wait for EXPLICIT confirmation
        draft["awaiting_confirmation"] = True
        draft["last_requested_field"] = "confirmation"
        summary_text = cls._format_summary(calc, draft)
        return {
            "handled": True,
            "response": summary_text,
            "model": "AI Order Processing Agent (Phase 5)",
            "tools_used": tools_used,
            "order_draft": draft,
            "submitted_order": None,
            "dispatch_info": None,
        }
