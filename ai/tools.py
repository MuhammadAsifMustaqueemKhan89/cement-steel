"""
Deterministic Tools for the PakBuild Order Processing AI Agent (Phase 5).
All product prices, units, calculations, order creation, and delivery forwarding
execute deterministically against SQLite rather than relying on LLM memory.
"""
import logging
from typing import List, Dict, Optional
from database.db import get_db_connection
from models.products import ProductModel
from models.orders import OrderModel

logger = logging.getLogger("PakBuild.AgentTools")


def lookup_product(query: str = "") -> List[Dict]:
    """
    Tool: Look up product names, categories, units, and live prices from SQLite.
    If query is empty, returns all active products.
    """
    products = ProductModel.get_all()
    if not query or not query.strip():
        return products

    q = query.lower().strip()
    aliases = {
        "sarya": "steel",
        "saria": "steel",
        "rebar": "steel",
        "rebars": "steel",
        "60-grade": "steel",
        "60 grade": "steel",
        "bag": "cement",
        "bags": "cement",
        "bori": "cement",
        "boriyan": "cement",
    }
    normalized_q = aliases.get(q, q)

    matches = []
    for p in products:
        name_l = p["name"].lower()
        cat_l = p["category"].lower()
        if normalized_q in name_l or normalized_q in cat_l or any(tok in name_l for tok in normalized_q.split() if len(tok) > 2):
            matches.append(p)
    return matches


def get_product_by_id(product_id: int) -> Optional[Dict]:
    """Tool: Fetch a single product record by ID from SQLite."""
    return ProductModel.get_by_id(product_id)


def calculate_order_totals(line_items: List[Dict]) -> Dict:
    """
    Tool: Deterministic order calculator.
    Input line_items: list of {"product_id": int, "quantity": float}
                      (or {"product_name": str, "quantity": float}).
    Always fetches live unit prices and units from SQLite products table.
    Returns structured breakdown with item subtotals and grand total.
    """
    if not line_items:
        return {"valid": False, "error": "No items provided for calculation.", "items": [], "total_amount": 0.0}

    calculated_items = []
    total_amount = 0.0

    for entry in line_items:
        qty = entry.get("quantity")
        try:
            qty_val = float(qty)
        except (TypeError, ValueError):
            return {"valid": False, "error": f"Invalid quantity: {qty}", "items": [], "total_amount": 0.0}

        if qty_val <= 0:
            return {"valid": False, "error": "Quantity must be greater than zero.", "items": [], "total_amount": 0.0}

        product = None
        if entry.get("product_id") is not None:
            product = ProductModel.get_by_id(int(entry["product_id"]))
        elif entry.get("product_name"):
            matches = lookup_product(entry["product_name"])
            if matches:
                product = matches[0]

        if not product:
            return {
                "valid": False,
                "error": f"Product not found: {entry.get('product_name') or entry.get('product_id')}",
                "items": [],
                "total_amount": 0.0,
            }

        unit_price = float(product["price"])
        subtotal = round(unit_price * qty_val, 2)
        total_amount += subtotal

        calculated_items.append({
            "product_id": product["id"],
            "product_name": product["name"],
            "category": product["category"],
            "unit": product["unit"],
            "unit_price": unit_price,
            "quantity": qty_val,
            "subtotal": subtotal,
        })

    return {
        "valid": True,
        "items": calculated_items,
        "total_amount": round(total_amount, 2),
    }


def create_order_tool(
    customer_name: str,
    customer_phone: str,
    delivery_address: str,
    line_items: List[Dict],
    notes: str = "",
) -> Dict:
    """
    Tool: Validates details, recalculates totals deterministically, and saves
    the confirmed order to SQLite with source='AI Agent'.
    """
    if not customer_name or not customer_name.strip():
        return {"success": False, "error": "Customer name is required."}
    if not customer_phone or len("".join(c for c in customer_phone if c.isdigit())) < 7:
        return {"success": False, "error": "A valid customer phone number is required."}
    if not delivery_address or len(delivery_address.strip()) < 5:
        return {"success": False, "error": "Complete delivery address is required."}

    calc = calculate_order_totals(line_items)
    if not calc["valid"]:
        return {"success": False, "error": calc["error"]}

    order_id = OrderModel.create_order(
        customer_name=customer_name.strip(),
        customer_phone=customer_phone.strip(),
        delivery_address=delivery_address.strip(),
        items=calc["items"],
        notes=notes.strip() if notes else "",
        source="AI Agent",
    )
    logger.info(f"AI Agent created Order #{order_id} (Total: PKR {calc['total_amount']:,.2f})")
    return {
        "success": True,
        "order_id": order_id,
        "order_ref": f"#ORD-{order_id:04d}",
        "total_amount": calc["total_amount"],
        "items": calc["items"],
        "status": "Confirmed",
    }


def forward_to_delivery_tool(order_id: int, total_items_summary: str = "") -> Dict:
    """
    Tool: Forwards a confirmed order to the Delivery Department queue
    by logging a dispatch entry in `delivery_dispatch_log`.
    """
    order = OrderModel.get_order_by_id(order_id)
    if not order:
        return {"success": False, "error": f"Order #{order_id} does not exist."}

    # Choose vehicle recommendation based on order quantities
    total_bags = sum(i["quantity"] for i in order["items"] if "bag" in i["unit"].lower())
    total_kg = sum(i["quantity"] for i in order["items"] if i["unit"].lower() == "kg")
    if total_bags > 50 or total_kg > 1000:
        vehicle = "10-Wheeler Flatbed Truck"
    elif total_bags > 20 or total_kg > 500:
        vehicle = "Shahzor Medium Truck"
    else:
        vehicle = "Suzuki Pickup / Mini-Truck"

    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS delivery_dispatch_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER NOT NULL UNIQUE,
            dispatch_status TEXT DEFAULT 'Queued for Delivery',
            assigned_vehicle TEXT DEFAULT 'Pending Assignment',
            forwarded_by TEXT DEFAULT 'AI Order Agent',
            forwarded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO delivery_dispatch_log (order_id, dispatch_status, assigned_vehicle, forwarded_by)
        VALUES (?, 'Queued for Delivery', ?, 'AI Order Agent')
        """,
        (order_id, vehicle),
    )
    conn.commit()
    conn.close()

    logger.info(f"Forwarded Order #{order_id} to Delivery Department ({vehicle})")
    return {
        "success": True,
        "order_id": order_id,
        "order_ref": f"#ORD-{order_id:04d}",
        "dispatch_status": "Queued for Delivery",
        "recommended_vehicle": vehicle,
        "message": f"Order #ORD-{order_id:04d} forwarded to Delivery Department ({vehicle}).",
    }


def get_delivery_dispatch_record(order_id: int) -> Optional[Dict]:
    """Helper to inspect delivery dispatch forwarding status for an order."""
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT * FROM delivery_dispatch_log WHERE order_id = ?", (order_id,)
        ).fetchone()
        return dict(row) if row else None
    except Exception:
        return None
    finally:
        conn.close()
