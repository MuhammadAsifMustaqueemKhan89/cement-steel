import unittest
import os
import sys

# Ensure root directory is on sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from database.db import get_db_connection, init_db
from models.products import ProductModel
from models.orders import OrderModel

class Phase1TestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.client = cls.app.test_client()

    def test_01_product_catalog_seeded_correctly(self):
        products = ProductModel.get_all()
        self.assertEqual(len(products), 4)
        
        prod_map = {p['name']: p for p in products}
        
        # Verify Falcon Cement
        self.assertIn("Falcon Cement", prod_map)
        self.assertEqual(prod_map["Falcon Cement"]["unit"], "50 kg bag")
        self.assertEqual(prod_map["Falcon Cement"]["price"], 2500.0)
        
        # Verify Lucky Cement
        self.assertIn("Lucky Cement", prod_map)
        self.assertEqual(prod_map["Lucky Cement"]["unit"], "50 kg bag")
        self.assertEqual(prod_map["Lucky Cement"]["price"], 2300.0)

        # Verify Amreli Steel
        self.assertIn("Amreli Steel (60-grade)", prod_map)
        self.assertEqual(prod_map["Amreli Steel (60-grade)"]["unit"], "kg")
        self.assertEqual(prod_map["Amreli Steel (60-grade)"]["price"], 285.0)

        # Verify Naveena Steel
        self.assertIn("Naveena Steel (60-grade)", prod_map)
        self.assertEqual(prod_map["Naveena Steel (60-grade)"]["unit"], "kg")
        self.assertEqual(prod_map["Naveena Steel (60-grade)"]["price"], 280.0)

    def test_02_home_page(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Falcon Cement", response.data)
        self.assertIn(b"Lucky Cement", response.data)
        self.assertIn(b"Amreli Steel", response.data)
        self.assertIn(b"Naveena Steel", response.data)

    def test_03_products_page_and_filtering(self):
        response = self.client.get('/products')
        self.assertEqual(response.status_code, 200)
        
        # Filter Cement: should show Falcon & Lucky in product cards
        response_cement = self.client.get('/products?category=Cement')
        self.assertEqual(response_cement.status_code, 200)
        self.assertIn(b"Falcon Cement", response_cement.data)
        self.assertIn(b"Lucky Cement", response_cement.data)

        # Filter Steel: should show Amreli & Naveena
        response_steel = self.client.get('/products?category=Steel')
        self.assertEqual(response_steel.status_code, 200)
        self.assertIn(b"Amreli Steel", response_steel.data)
        self.assertIn(b"Naveena Steel", response_steel.data)

    def test_04_product_detail_page(self):
        response = self.client.get('/product/1')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Falcon Cement", response.data)
        self.assertIn(b"PKR 2,500", response.data)

    def test_05_cart_and_checkout_flow(self):
        # 1. Add Falcon Cement (id=1, qty=10 bags) -> 10 * 2500 = 25000
        res1 = self.client.post('/cart/add', data={'product_id': '1', 'quantity': '10'}, follow_redirects=True)
        self.assertEqual(res1.status_code, 200)
        self.assertIn(b"Falcon Cement", res1.data)
        self.assertIn(b"25,000.00", res1.data)

        # 2. Add Naveena Steel (id=4, qty=100 kg) -> 100 * 280 = 28000
        res2 = self.client.post('/cart/add', data={'product_id': '4', 'quantity': '100'}, follow_redirects=True)
        self.assertEqual(res2.status_code, 200)
        self.assertIn(b"Naveena Steel", res2.data)
        # Total should be 25000 + 28000 = 53000
        self.assertIn(b"53,000.00", res2.data)

        # 3. View checkout page
        res_checkout = self.client.get('/checkout')
        self.assertEqual(res_checkout.status_code, 200)
        self.assertIn(b"53,000.00", res_checkout.data)

        # 4. Submit checkout form
        res_order = self.client.post('/checkout', data={
            'customer_name': 'Ali Khan',
            'customer_phone': '0321-9876543',
            'delivery_address': 'Plot 105, Phase 6, DHA Karachi',
            'notes': 'Unload near main gate'
        }, follow_redirects=True)
        
        self.assertEqual(res_order.status_code, 200)
        self.assertIn(b"Order Successfully Placed!", res_order.data)
        self.assertIn(b"Ali Khan", res_order.data)
        self.assertIn(b"0321-9876543", res_order.data)
        self.assertIn(b"53,000.00", res_order.data)

    def test_06_database_order_persistence(self):
        orders = OrderModel.get_all_orders()
        self.assertGreaterEqual(len(orders), 1)
        latest_order = orders[0]
        self.assertEqual(latest_order['customer_name'], 'Ali Khan')
        self.assertEqual(latest_order['customer_phone'], '0321-9876543')
        self.assertEqual(latest_order['delivery_address'], 'Plot 105, Phase 6, DHA Karachi')
        self.assertEqual(latest_order['total_amount'], 53000.0)
        self.assertEqual(latest_order['status'], 'Confirmed')
        self.assertEqual(len(latest_order['order_items']), 2)

    def test_07_order_tracking(self):
        # Look up the newly placed order from test_05
        latest_id = OrderModel.get_all_orders()[0]['id']
        res = self.client.post('/order/track', data={'order_id': str(latest_id)})
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Ali Khan", res.data)
        self.assertIn(b"Confirmed", res.data)

if __name__ == '__main__':
    unittest.main()
