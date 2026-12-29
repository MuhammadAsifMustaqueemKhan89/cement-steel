from flask import Blueprint, jsonify, render_template
from models.products import ProductModel
from models.orders import OrderModel, VALID_DELIVERY_STATUSES
from ai.rag import get_rag_pipeline
from ai.fine_tuned_model import FineTunedSalesModel

orders_bp = Blueprint('orders', __name__)


def collect_system_status() -> dict:
    """Collects live integration status across all 6 core CCP modules."""
    products = ProductModel.get_all()
    order_counts = OrderModel.get_status_counts()

    rag_status = {"indexed": False, "total_chunks": 0, "sources": {}}
    try:
        rag_status = get_rag_pipeline().get_status()
    except Exception as e:
        rag_status["error"] = str(e)

    ft_available = FineTunedSalesModel.is_adapter_available()
    ft_metrics = FineTunedSalesModel.get_metrics() if ft_available else {}

    return {
        "storefront": {
            "status": "ready",
            "products_count": len(products),
            "products": [
                {"id": p["id"], "name": p["name"], "unit": p["unit"], "price": p["price"]}
                for p in products
            ],
        },
        "database": {
            "status": "ready",
            "orders_total": order_counts["total"],
            "ai_agent_orders": order_counts["ai_agent_count"],
            "status_counts": {s: order_counts[s] for s in VALID_DELIVERY_STATUSES},
        },
        "rag": rag_status,
        "fine_tuned_model": {
            "adapter_available": ft_available,
            "base_model": ft_metrics.get("base_model", "HuggingFaceTB/SmolLM2-135M-Instruct"),
            "trainable_pct": ft_metrics.get("trainable_pct"),
            "final_train_loss": ft_metrics.get("final_train_loss"),
            "final_eval_loss": ft_metrics.get("final_eval_loss"),
            "avg_base_behavior_score": ft_metrics.get("avg_base_behavior_score"),
            "avg_tuned_behavior_score": ft_metrics.get("avg_tuned_behavior_score"),
        },
        "agent": {
            "status": "ready",
            "tools": [
                "lookup_product",
                "calculate_order_totals",
                "create_order_tool",
                "forward_to_delivery_tool",
            ],
            "confirmation_gate": "Explicit confirmation required before DB persistence",
        },
        "delivery_dashboard": {
            "status": "ready",
            "login_url": "/delivery/login",
            "dashboard_url": "/delivery",
            "supported_statuses": VALID_DELIVERY_STATUSES,
        },
    }


@orders_bp.route('/api/orders/<int:order_id>', methods=['GET'])
def api_get_order(order_id):
    order = OrderModel.get_order_by_id(order_id)
    if not order:
        return jsonify({'status': 'error', 'message': f'Order #{order_id} not found'}), 404
    return jsonify({
        'status': 'success',
        'order': {
            'id': order['id'],
            'order_ref': f"#ORD-{order['id']:04d}",
            'customer_name': order['customer_name'],
            'status': order['status'],
            'source': order['source'],
            'total_amount': order['total_amount'],
            'assigned_vehicle': order.get('assigned_vehicle'),
            'items': order['order_items'],
            'created_at': order['created_at'],
        }
    })


@orders_bp.route('/api/system/status', methods=['GET'])
def api_system_status():
    return jsonify({'status': 'success', 'modules': collect_system_status()})


@orders_bp.route('/demo', methods=['GET'])
def demo_hub():
    modules = collect_system_status()
    return render_template('demo.html', modules=modules)
