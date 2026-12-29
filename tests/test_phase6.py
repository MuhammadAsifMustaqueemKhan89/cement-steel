import unittest
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from models.orders import OrderModel, VALID_DELIVERY_STATUSES
from ai.tools import create_order_tool, forward_to_delivery_tool, get_delivery_dispatch_record


class Phase6DeliveryDashboardTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.client = cls.app.test_client()

    def setUp(self):
        self.client.get('/delivery/logout')

    def _login_staff(self):
        return self.client.post('/delivery/login', data={
            'username': 'delivery',
            'password': 'pakbuild2026',
        }, follow_redirects=True)

    def test_01_authentication_required_for_dashboard_and_api(self):
        res_page = self.client.get('/delivery', follow_redirects=False)
        self.assertEqual(res_page.status_code, 302)
        self.assertIn('/delivery/login', res_page.headers['Location'])

        res_api = self.client.get('/api/delivery/orders')
        self.assertEqual(res_api.status_code, 401)

    def test_02_staff_login_invalid_and_valid(self):
        res_bad = self.client.post('/delivery/login', data={
            'username': 'delivery',
            'password': 'wrongpassword',
        }, follow_redirects=True)
        self.assertEqual(res_bad.status_code, 200)
        self.assertIn(b'Invalid staff username or password', res_bad.data)

        res_ok = self._login_staff()
        self.assertEqual(res_ok.status_code, 200)
        self.assertIn(b'Delivery Department Dashboard', res_ok.data)

    def test_03_confirmed_order_appears_on_dashboard_and_updates_statuses(self):
        # Create an AI Agent order and forward to delivery
        order_res = create_order_tool(
            customer_name="Zainab Malik",
            customer_phone="0333-4445566",
            delivery_address="Plot 88, Block 5, Clifton Karachi",
            line_items=[
                {"product_id": 1, "quantity": 30},   # Falcon: 30 * 2500 = 75,000
                {"product_id": 3, "quantity": 200},  # Amreli: 200 * 285 = 57,000
            ],
            notes="Call 30 mins prior",
        )
        self.assertTrue(order_res['success'])
        order_id = order_res['order_id']
        forward_to_delivery_tool(order_id)

        # Log in as delivery staff
        self._login_staff()
        dash = self.client.get('/delivery')
        self.assertEqual(dash.status_code, 200)
        self.assertIn(order_res['order_ref'].encode(), dash.data)
        self.assertIn(b'Zainab Malik', dash.data)
        self.assertIn(b'0333-4445566', dash.data)
        self.assertIn(b'Plot 88, Block 5, Clifton Karachi', dash.data)
        self.assertIn(b'Falcon Cement', dash.data)
        self.assertIn(b'Amreli Steel (60-grade)', dash.data)
        self.assertIn(b'132,000.00', dash.data)

        # Walk through all delivery statuses via dashboard form & JSON API
        for next_status in ['Pending Delivery', 'Dispatched', 'Delivered']:
            res_upd = self.client.post(
                f'/delivery/order/{order_id}/status',
                data={'status': next_status},
                follow_redirects=True,
            )
            self.assertEqual(res_upd.status_code, 200)
            saved = OrderModel.get_order_by_id(order_id)
            self.assertEqual(saved['status'], next_status)
            dispatch = get_delivery_dispatch_record(order_id)
            self.assertEqual(dispatch['dispatch_status'], next_status)

        # Verify Track Order reflects Delivered status
        res_track = self.client.post('/order/track', data={'order_id': str(order_id)})
        self.assertEqual(res_track.status_code, 200)
        self.assertIn(b'Delivered', res_track.data)

    def test_04_api_delivery_filter_search_and_invalid_status(self):
        self._login_staff()

        # Invalid status rejected
        res_bad = self.client.post('/api/delivery/orders/1/status', json={'status': 'LostInSpace'})
        self.assertEqual(res_bad.status_code, 400)

        # Filter by Delivered
        res_deliv = self.client.get('/api/delivery/orders?status=Delivered')
        self.assertEqual(res_deliv.status_code, 200)
        data = res_deliv.get_json()
        self.assertEqual(data['status'], 'success')
        for o in data['orders']:
            self.assertEqual(o['status'], 'Delivered')

        # Search by customer name
        res_search = self.client.get('/api/delivery/orders?q=Zainab')
        self.assertEqual(res_search.status_code, 200)
        s_data = res_search.get_json()
        self.assertGreaterEqual(len(s_data['orders']), 1)
        self.assertTrue(any('Zainab Malik' in o['customer_name'] for o in s_data['orders']))

    def test_05_staff_logout_revokes_access(self):
        self._login_staff()
        self.client.get('/delivery/logout', follow_redirects=True)
        res = self.client.get('/delivery', follow_redirects=False)
        self.assertEqual(res.status_code, 302)
        self.assertIn('/delivery/login', res.headers['Location'])


if __name__ == '__main__':
    unittest.main()
