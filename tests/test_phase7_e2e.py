import unittest
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from models.orders import OrderModel


class Phase7EndToEndIntegrationTestCase(unittest.TestCase):
    """
    End-to-End Integration Tests verifying all CCP requirements (Phase 7):
    - Storefront, SQLite, Chatbot, RAG, LoRA Fine-Tuned Model, Agent, and Delivery Dashboard connected
    - Product-price answers & calculations
    - Missing information handling
    - Explicit confirmation gate before order submission
    - Confirmed orders appearing on Delivery Dashboard
    - Delivery status updates reflected end-to-end
    """

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.client = cls.app.test_client()

    def setUp(self):
        self.client.post('/api/chat/clear')
        self.client.get('/delivery/logout')

    def test_01_all_modules_integrated_and_demo_hub_live(self):
        res_demo = self.client.get('/demo')
        self.assertEqual(res_demo.status_code, 200)
        self.assertIn(b'System Integration &amp; Demonstration Hub', res_demo.data)

        res_status = self.client.get('/api/system/status')
        self.assertEqual(res_status.status_code, 200)
        modules = res_status.get_json()['modules']

        self.assertEqual(modules['storefront']['products_count'], 4)
        self.assertTrue(modules['rag']['indexed'])
        self.assertGreaterEqual(modules['rag']['total_chunks'], 12)
        self.assertTrue(modules['fine_tuned_model']['adapter_available'])
        self.assertIn('lookup_product', modules['agent']['tools'])
        self.assertIn('forward_to_delivery_tool', modules['agent']['tools'])
        self.assertEqual(modules['delivery_dashboard']['status'], 'ready')

    def test_02_product_price_answers_and_calculations_across_layers(self):
        # 1. All 4 product prices via chat + RAG
        r_rates = self.client.post('/api/chat', json={
            'message': 'Share all cement and steel prices'
        }).get_json()
        self.assertIn('2,500', r_rates['response'])
        self.assertIn('2,300', r_rates['response'])
        self.assertIn('285', r_rates['response'])
        self.assertIn('280', r_rates['response'])

        # 2. Deterministic calculation via chat
        r_calc = self.client.post('/api/chat', json={
            'message': 'Calculate price for 40 bags of Lucky Cement'
        }).get_json()
        # 40 * 2,300 = 92,000.00
        self.assertIn('92,000.00', r_calc['response'])

        # 3. Deterministic calculation via LoRA Fine-Tuned branch
        r_ft = self.client.post('/api/chat', json={
            'message': 'Calculate cost for 200 kg of Naveena Steel',
            'use_fine_tuned': True
        }).get_json()
        # 200 * 280 = 56,000.00
        self.assertIn('56,000.00', r_ft['response'])

    def test_03_complete_e2e_agent_order_to_delivery_dashboard_and_tracking(self):
        initial_count = len(OrderModel.get_all_orders())

        # Step A: Start order with missing customer info
        t1 = self.client.post('/api/chat', json={
            'message': 'I want to order 25 bags of Lucky Cement and 100 kg of Amreli Steel'
        }).get_json()
        # 25*2300 (57,500) + 100*285 (28,500) = 86,000.00
        self.assertIn('86,000.00', t1['response'])
        self.assertEqual(len(OrderModel.get_all_orders()), initial_count)

        # Step B: Ask an informational question mid-order -> must NOT submit or corrupt name/address
        t_q = self.client.post('/api/chat', json={
            'message': 'What happens if a cement bag is torn during delivery?'
        }).get_json()
        self.assertIn('replaced', t_q['response'].lower())
        self.assertEqual(len(OrderModel.get_all_orders()), initial_count)

        # Step C: Provide invalid phone -> should remain unsubmitted and request valid details
        t_bad_phone = self.client.post('/api/chat', json={
            'message': 'Name: Kamran Siddiqui, Phone: 123, Address: Plot 19, Gulshan Block 13-D, Karachi'
        }).get_json()
        self.assertIsNone(t_bad_phone['submitted_order'])
        self.assertEqual(len(OrderModel.get_all_orders()), initial_count)

        # Step D: Provide valid phone -> summary displayed, awaiting explicit confirmation
        t_ready = self.client.post('/api/chat', json={
            'message': '0300-8889900'
        }).get_json()
        self.assertIn('Final Order Summary', t_ready['response'])
        self.assertIn('Kamran Siddiqui', t_ready['response'])
        self.assertTrue(t_ready['order_draft']['awaiting_confirmation'])
        # STILL not submitted without explicit confirmation
        self.assertEqual(len(OrderModel.get_all_orders()), initial_count)

        # Step E: Explicit confirmation -> order created & forwarded to delivery
        t_confirm = self.client.post('/api/chat', json={
            'message': 'Yes, confirm'
        }).get_json()
        self.assertIsNotNone(t_confirm['submitted_order'])
        order_id = t_confirm['submitted_order']['order_id']
        order_ref = t_confirm['submitted_order']['order_ref']
        self.assertEqual(len(OrderModel.get_all_orders()), initial_count + 1)

        # Step F: Verify confirmed order appears on Delivery Dashboard
        self.client.post('/delivery/login', data={
            'username': 'delivery',
            'password': 'pakbuild2026',
        })
        dash_res = self.client.get('/delivery')
        self.assertEqual(dash_res.status_code, 200)
        self.assertIn(order_ref.encode(), dash_res.data)
        self.assertIn(b'Kamran Siddiqui', dash_res.data)
        self.assertIn(b'86,000.00', dash_res.data)

        # Step G: Delivery team updates status -> Dispatched -> Delivered
        upd1 = self.client.post(f'/api/delivery/orders/{order_id}/status', json={'status': 'Dispatched'}).get_json()
        self.assertEqual(upd1['order']['status'], 'Dispatched')

        upd2 = self.client.post(f'/api/delivery/orders/{order_id}/status', json={'status': 'Delivered'}).get_json()
        self.assertEqual(upd2['order']['status'], 'Delivered')

        # Step H: Public Order API & Customer Track Order page reflect Delivered status
        pub_order = self.client.get(f'/api/orders/{order_id}').get_json()
        self.assertEqual(pub_order['order']['status'], 'Delivered')
        self.assertEqual(pub_order['order']['source'], 'AI Agent')

        track_res = self.client.post('/order/track', data={'order_id': str(order_id)})
        self.assertEqual(track_res.status_code, 200)
        self.assertIn(b'Delivered', track_res.data)
        self.assertIn(b'Kamran Siddiqui', track_res.data)


if __name__ == '__main__':
    unittest.main()
