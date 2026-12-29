from flask import Blueprint, render_template, request, redirect, url_for, session, flash, jsonify
from models.products import ProductModel
from models.orders import OrderModel

website_bp = Blueprint('website', __name__)

def get_cart():
    if 'cart' not in session:
        session['cart'] = {}
    return session['cart']

def calculate_cart_summary(cart):
    items = []
    grand_total = 0.0
    total_qty = 0
    for product_id_str, qty in cart.items():
        product = ProductModel.get_by_id(int(product_id_str))
        if product:
            qty_val = float(qty)
            subtotal = round(product['price'] * qty_val, 2)
            grand_total += subtotal
            total_qty += int(qty_val) if qty_val.is_integer() else qty_val
            items.append({
                'product_id': product['id'],
                'name': product['name'],
                'category': product['category'],
                'unit': product['unit'],
                'unit_price': product['price'],
                'quantity': qty_val,
                'subtotal': subtotal,
                'image_url': product['image_url'],
                'grade_or_spec': product['grade_or_spec']
            })
    return items, round(grand_total, 2), total_qty

@website_bp.context_processor
def inject_cart_count():
    cart = get_cart()
    total_items = sum(cart.values())
    return dict(cart_count=int(total_items) if isinstance(total_items, (int, float)) and float(total_items).is_integer() else total_items)

@website_bp.route('/')
def index():
    products = ProductModel.get_all()
    return render_template('index.html', products=products)

@website_bp.route('/products')
def products():
    category_filter = request.args.get('category', '').strip()
    if category_filter:
        products = ProductModel.get_by_category(category_filter)
    else:
        products = ProductModel.get_all()
    return render_template('products.html', products=products, selected_category=category_filter)

@website_bp.route('/product/<int:product_id>')
def product_detail(product_id):
    product = ProductModel.get_by_id(product_id)
    if not product:
        flash("Product not found", "warning")
        return redirect(url_for('website.products'))
    return render_template('product_detail.html', product=product)

@website_bp.route('/cart')
def cart():
    cart = get_cart()
    cart_items, grand_total, total_qty = calculate_cart_summary(cart)
    return render_template('cart.html', cart_items=cart_items, grand_total=grand_total)

@website_bp.route('/cart/add', methods=['POST'])
def add_to_cart():
    product_id = request.form.get('product_id')
    try:
        quantity = float(request.form.get('quantity', 1))
        if quantity <= 0:
            quantity = 1
    except (ValueError, TypeError):
        quantity = 1
        
    cart = get_cart()
    product_id_str = str(product_id)
    
    if product_id_str in cart:
        cart[product_id_str] += quantity
    else:
        cart[product_id_str] = quantity
        
    session.modified = True
    product = ProductModel.get_by_id(int(product_id))
    product_name = product['name'] if product else "Product"
    flash(f"Added {quantity} x {product_name} to cart!", "success")
    
    # Check if redirect back requested or to cart
    next_url = request.form.get('next_url')
    if next_url:
        return redirect(next_url)
    return redirect(url_for('website.cart'))

@website_bp.route('/cart/update', methods=['POST'])
def update_cart():
    product_id = request.form.get('product_id')
    try:
        quantity = float(request.form.get('quantity', 0))
    except (ValueError, TypeError):
        quantity = 0

    cart = get_cart()
    product_id_str = str(product_id)
    
    if quantity <= 0:
        cart.pop(product_id_str, None)
        flash("Item removed from cart.", "info")
    else:
        cart[product_id_str] = quantity
        flash("Cart updated successfully.", "success")
        
    session.modified = True
    return redirect(url_for('website.cart'))

@website_bp.route('/cart/remove/<int:product_id>', methods=['POST', 'GET'])
def remove_from_cart(product_id):
    cart = get_cart()
    cart.pop(str(product_id), None)
    session.modified = True
    flash("Item removed from cart.", "info")
    return redirect(url_for('website.cart'))

@website_bp.route('/cart/clear')
def clear_cart():
    session['cart'] = {}
    session.modified = True
    flash("Cart cleared.", "info")
    return redirect(url_for('website.cart'))

@website_bp.route('/checkout', methods=['GET', 'POST'])
def checkout():
    cart = get_cart()
    cart_items, grand_total, total_qty = calculate_cart_summary(cart)
    
    if not cart_items:
        flash("Your cart is empty. Please add products before checking out.", "warning")
        return redirect(url_for('website.products'))
        
    if request.method == 'POST':
        customer_name = request.form.get('customer_name', '').strip()
        customer_phone = request.form.get('customer_phone', '').strip()
        delivery_address = request.form.get('delivery_address', '').strip()
        notes = request.form.get('notes', '').strip()
        
        # Basic validation
        if not customer_name or not customer_phone or not delivery_address:
            flash("Please provide your name, phone number, and delivery address.", "danger")
            return render_template('checkout.html', cart_items=cart_items, grand_total=grand_total)
            
        items = []
        for item in cart_items:
            items.append({
                'product_id': item['product_id'],
                'product_name': item['name'],
                'unit': item['unit'],
                'unit_price': item['unit_price'],
                'quantity': item['quantity'],
                'subtotal': item['subtotal']
            })
            
        order_id = OrderModel.create_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            delivery_address=delivery_address,
            items=items,
            notes=notes,
            source='Web Store'
        )
        
        # Clear cart
        session['cart'] = {}
        session.modified = True
        
        return redirect(url_for('website.order_success', order_id=order_id))
        
    return render_template('checkout.html', cart_items=cart_items, grand_total=grand_total)

@website_bp.route('/order/success/<int:order_id>')
def order_success(order_id):
    order = OrderModel.get_order_by_id(order_id)
    if not order:
        flash("Order not found.", "danger")
        return redirect(url_for('website.index'))
    return render_template('order_success.html', order=order)

@website_bp.route('/order/track', methods=['GET', 'POST'])
def order_track():
    order = None
    searched = False
    if request.method == 'POST':
        searched = True
        order_id = request.form.get('order_id', '').strip()
        if order_id.isdigit():
            order = OrderModel.get_order_by_id(int(order_id))
        else:
            flash("Please enter a valid numeric Order ID.", "warning")
    return render_template('order_track.html', order=order, searched=searched)
