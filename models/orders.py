from database.db import get_db_connection

VALID_DELIVERY_STATUSES = [
    "Confirmed",
    "Pending Delivery",
    "Dispatched",
    "Delivered",
]


class OrderModel:
    @staticmethod
    def create_order(customer_name, customer_phone, delivery_address, items, notes="", source="Web Store"):
        """
        items: list of dicts with:
          product_id, product_name, unit, unit_price, quantity, subtotal
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        total_amount = sum(float(item['subtotal']) for item in items)

        cursor.execute("""
            INSERT INTO orders (customer_name, customer_phone, delivery_address, notes, total_amount, status, source)
            VALUES (?, ?, ?, ?, ?, 'Confirmed', ?)
        """, (customer_name.strip(), customer_phone.strip(), delivery_address.strip(), notes.strip(), total_amount, source))

        order_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO customers (name, phone, address)
            VALUES (?, ?, ?)
        """, (customer_name.strip(), customer_phone.strip(), delivery_address.strip()))

        for item in items:
            cursor.execute("""
                INSERT INTO order_items (order_id, product_id, product_name, unit, unit_price, quantity, subtotal)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                order_id,
                item['product_id'],
                item['product_name'],
                item['unit'],
                float(item['unit_price']),
                float(item['quantity']),
                float(item['subtotal'])
            ))

        conn.commit()
        conn.close()
        return order_id

    @staticmethod
    def get_order_by_id(order_id):
        conn = get_db_connection()
        order = conn.execute("""
            SELECT o.*, d.dispatch_status, d.assigned_vehicle, d.forwarded_by, d.forwarded_at
            FROM orders o
            LEFT JOIN delivery_dispatch_log d ON o.id = d.order_id
            WHERE o.id = ?
        """, (order_id,)).fetchone()
        if not order:
            conn.close()
            return None

        items = conn.execute("SELECT * FROM order_items WHERE order_id = ?", (order_id,)).fetchall()
        conn.close()

        order_dict = dict(order)
        items_list = [dict(item) for item in items]
        order_dict['items'] = items_list
        order_dict['order_items'] = items_list
        return order_dict

    @staticmethod
    def get_all_orders(status_filter=None, search_query=None):
        conn = get_db_connection()
        sql = """
            SELECT o.*, d.dispatch_status, d.assigned_vehicle, d.forwarded_by, d.forwarded_at
            FROM orders o
            LEFT JOIN delivery_dispatch_log d ON o.id = d.order_id
            WHERE 1=1
        """
        params = []
        if status_filter and status_filter in VALID_DELIVERY_STATUSES:
            sql += " AND o.status = ?"
            params.append(status_filter)

        if search_query and search_query.strip():
            q = search_query.strip()
            clean_id = q.upper().replace("#ORD-", "").replace("ORD-", "").lstrip("0")
            if clean_id.isdigit():
                sql += " AND (o.id = ? OR o.customer_name LIKE ? OR o.customer_phone LIKE ? OR o.delivery_address LIKE ?)"
                like_q = f"%{q}%"
                params.extend([int(clean_id), like_q, like_q, like_q])
            else:
                sql += " AND (o.customer_name LIKE ? OR o.customer_phone LIKE ? OR o.delivery_address LIKE ?)"
                like_q = f"%{q}%"
                params.extend([like_q, like_q, like_q])

        sql += " ORDER BY o.id DESC"
        orders = conn.execute(sql, params).fetchall()
        result = []
        for o in orders:
            o_dict = dict(o)
            items = conn.execute("SELECT * FROM order_items WHERE order_id = ?", (o['id'],)).fetchall()
            items_list = [dict(item) for item in items]
            o_dict['items'] = items_list
            o_dict['order_items'] = items_list
            result.append(o_dict)
        conn.close()
        return result

    @staticmethod
    def get_status_counts():
        conn = get_db_connection()
        rows = conn.execute("SELECT status, COUNT(*) as cnt, COALESCE(SUM(total_amount), 0) as rev FROM orders GROUP BY status").fetchall()
        ai_cnt = conn.execute("SELECT COUNT(*) FROM orders WHERE source = 'AI Agent'").fetchone()[0]
        conn.close()

        counts = {s: 0 for s in VALID_DELIVERY_STATUSES}
        total = 0
        revenue = 0.0
        for r in rows:
            st = r['status']
            cnt = r['cnt']
            total += cnt
            revenue += float(r['rev'] or 0)
            if st in counts:
                counts[st] = cnt
        counts['total'] = total
        counts['ai_agent_count'] = ai_cnt
        counts['total_revenue'] = round(revenue, 2)
        return counts

    @staticmethod
    def update_status(order_id, new_status):
        if new_status not in VALID_DELIVERY_STATUSES:
            raise ValueError(f"Invalid delivery status: {new_status}. Must be one of {VALID_DELIVERY_STATUSES}")

        conn = get_db_connection()
        existing = conn.execute("SELECT id FROM orders WHERE id = ?", (order_id,)).fetchone()
        if not existing:
            conn.close()
            return False

        conn.execute("UPDATE orders SET status = ? WHERE id = ?", (new_status, order_id))
        # Sync dispatch log if present
        conn.execute(
            "UPDATE delivery_dispatch_log SET dispatch_status = ? WHERE order_id = ?",
            (new_status, order_id),
        )
        conn.commit()
        conn.close()
        return True
