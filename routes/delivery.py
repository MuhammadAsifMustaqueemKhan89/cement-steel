import hmac
from functools import wraps
from flask import Blueprint, render_template, request, redirect, url_for, session, flash, jsonify, current_app
from models.orders import OrderModel, VALID_DELIVERY_STATUSES

delivery_bp = Blueprint('delivery', __name__)


def delivery_login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get('delivery_staff_logged_in'):
            if request.path.startswith('/api/'):
                return jsonify({'status': 'error', 'message': 'Delivery staff authentication required.'}), 401
            flash("Please sign in with your Delivery Department staff credentials.", "info")
            return redirect(url_for('delivery.login', next=request.url))
        return f(*args, **kwargs)
    return decorated


@delivery_bp.route('/delivery/login', methods=['GET', 'POST'])
def login():
    if session.get('delivery_staff_logged_in'):
        return redirect(url_for('delivery.dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        expected_user = current_app.config.get('DELIVERY_STAFF_USERNAME')
        expected_pass = current_app.config.get('DELIVERY_STAFF_PASSWORD')

        if not expected_user or not expected_pass:
            flash("Delivery staff credentials are not configured. Please set DELIVERY_STAFF_USERNAME and DELIVERY_STAFF_PASSWORD in your .env file.", "warning")
            return render_template('delivery_login.html')

        user_ok = hmac.compare_digest(username, expected_user)
        pass_ok = hmac.compare_digest(password, expected_pass)

        if user_ok and pass_ok:
            session['delivery_staff_logged_in'] = True
            session['delivery_staff_user'] = username
            session.modified = True
            flash("Signed in to Delivery Department Dashboard.", "success")
            next_url = request.args.get('next')
            return redirect(next_url or url_for('delivery.dashboard'))
        else:
            flash("Invalid staff username or password.", "danger")

    return render_template('delivery_login.html')


@delivery_bp.route('/delivery/logout')
def logout():
    session.pop('delivery_staff_logged_in', None)
    session.pop('delivery_staff_user', None)
    session.modified = True
    flash("Signed out of Delivery Dashboard.", "info")
    return redirect(url_for('delivery.login'))


@delivery_bp.route('/delivery')
@delivery_bp.route('/delivery/dashboard')
@delivery_login_required
def dashboard():
    status_filter = request.args.get('status', '').strip()
    search_query = request.args.get('q', '').strip()
    orders = OrderModel.get_all_orders(
        status_filter=status_filter if status_filter in VALID_DELIVERY_STATUSES else None,
        search_query=search_query or None,
    )
    counts = OrderModel.get_status_counts()
    return render_template(
        'delivery_dashboard.html',
        orders=orders,
        counts=counts,
        valid_statuses=VALID_DELIVERY_STATUSES,
        selected_status=status_filter,
        search_query=search_query,
        staff_user=session.get('delivery_staff_user', ''),
    )


@delivery_bp.route('/delivery/order/<int:order_id>/status', methods=['POST'])
@delivery_login_required
def update_order_status(order_id):
    new_status = request.form.get('status', '').strip()
    if new_status not in VALID_DELIVERY_STATUSES:
        flash(f"Invalid status '{new_status}'.", "danger")
        return redirect(url_for('delivery.dashboard'))

    updated = OrderModel.update_status(order_id, new_status)
    if updated:
        flash(f"Order #ORD-{order_id:04d} status updated to '{new_status}'.", "success")
    else:
        flash(f"Order #{order_id} not found.", "warning")

    return redirect(url_for('delivery.dashboard', status=request.args.get('status', '')))


@delivery_bp.route('/api/delivery/orders', methods=['GET'])
@delivery_login_required
def api_list_orders():
    status_filter = request.args.get('status', '').strip()
    search_query = request.args.get('q', '').strip()
    orders = OrderModel.get_all_orders(
        status_filter=status_filter if status_filter in VALID_DELIVERY_STATUSES else None,
        search_query=search_query or None,
    )
    counts = OrderModel.get_status_counts()
    return jsonify({
        'status': 'success',
        'counts': counts,
        'valid_statuses': VALID_DELIVERY_STATUSES,
        'orders': orders,
    })


@delivery_bp.route('/api/delivery/orders/<int:order_id>/status', methods=['POST', 'PATCH'])
@delivery_login_required
def api_update_order_status(order_id):
    data = request.get_json(silent=True) or request.form
    new_status = (data.get('status') or '').strip()
    if new_status not in VALID_DELIVERY_STATUSES:
        return jsonify({
            'status': 'error',
            'message': f"Invalid status. Choose from: {', '.join(VALID_DELIVERY_STATUSES)}"
        }), 400

    updated = OrderModel.update_status(order_id, new_status)
    if not updated:
        return jsonify({'status': 'error', 'message': f"Order #{order_id} not found"}), 404

    order = OrderModel.get_order_by_id(order_id)
    return jsonify({
        'status': 'success',
        'message': f"Order #ORD-{order_id:04d} updated to {new_status}",
        'order': order,
    })
