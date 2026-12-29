from database.db import get_db_connection

class ProductModel:
    @staticmethod
    def get_all():
        conn = get_db_connection()
        products = conn.execute("SELECT * FROM products ORDER BY category ASC, id ASC").fetchall()
        conn.close()
        return [dict(p) for p in products]

    @staticmethod
    def get_by_id(product_id):
        conn = get_db_connection()
        product = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
        conn.close()
        return dict(product) if product else None

    @staticmethod
    def get_by_category(category):
        conn = get_db_connection()
        products = conn.execute("SELECT * FROM products WHERE category = ?", (category,)).fetchall()
        conn.close()
        return [dict(p) for p in products]
