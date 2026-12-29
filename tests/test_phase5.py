import unittest
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from models.orders import OrderModel
from ai.tools import (
    lookup_product,
    calculate_order_totals,
    get_delivery_dispatch_record,
)


class Phase5AgentTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.client = cls.app.test_client()

    def setUp(self):
        # Reset session chat & agent order draft before each test
        self.client.post('/api/chat/clear')

    def test_01_lookup_product_tool(self):
        all_prods = lookup_product("")
        self.assertEqual(len(all_prods), 4)

        falcon = lookup_product("falcon")
        self.assertEqual(len(falcon), 1)
        self.assertEqual(falcon[0]['name'], "Falcon Cement")
        self.assertEqual(falcon[0]['price'], 2500.0)
        self.assertEqual(falcon[0]['unit'], "50 kg bag")

        steel = lookup_product("sarya")
        self.assertEqual(len(steel), 2)

    def test_02_deterministic_calculate_order_totals(self):
        calc = calculate_order_totals([
            {"product_id": 1, "quantity": 50},   # Falcon: 50 * 2500 = 125,000
            {"product_id": 4, "quantity": 200},  # Naveena: 200 * 280 = 56,000
        ])
        self.assertTrue(calc['valid'])
        self.assertEqual(calc['total_amount'], 181000.0)
        self.assertEqual(len(calc['items']), 2)

        bad_calc = calculate_order_totals([{"product_id": 1, "quantity": -5}])
        self.assertFalse(bad_calc['valid'])

    def test_03_multi_turn_order_with_missing_details_and_confirmation_gate(self):
        before_count = len(OrderModel.get_all_orders())

        # Turn 1: Order intent with two items, missing customer details
        r1 = self.client.post('/api/chat', json={
            'message': 'I want to order 20 bags of Falcon Cement and 100 kg of Naveena Steel'
        }).get_json()
        self.assertEqual(r1['status'], 'success')
        self.assertIn('78,000.00', r1['response'])  # 20*2500 + 100*280 = 78,000
        self.assertIn('lookup_product', r1['tools_used'])
        self.assertIn('calculate_order_totals', r1['tools_used'])
        self.assertIsNone(r1['submitted_order'])
        self.assertEqual(len(OrderModel.get_all_orders()), before_count)

        # Turn 2: Provide name and phone, still missing delivery address
        r2 = self.client.post('/api/chat', json={
            'message': 'My name is Bilal Ahmed, phone 0300-5551234'
        }).get_json()
        self.assertIn('delivery address', r2['response'].lower())
        self.assertIsNone(r2['submitted_order'])
        self.assertEqual(len(OrderModel.get_all_orders()), before_count)

        # Turn 3: Provide delivery address -> presents Final Order Summary, awaits confirmation
        r3 = self.client.post('/api/chat', json={
            'message': 'Plot 78, Sector F-10, Islamabad'
        }).get_json()
        self.assertIn('Final Order Summary', r3['response'])
        self.assertIn('Bilal Ahmed', r3['response'])
        self.assertIn('0300-5551234', r3['response'])
        self.assertIn('Plot 78, Sector F-10, Islamabad', r3['response'])
        self.assertTrue(r3['order_draft']['awaiting_confirmation'])
        # Crucial check: NOT saved to DB before explicit confirmation!
        self.assertEqual(len(OrderModel.get_all_orders()), before_count)

        # Turn 4: Ambiguous reply must NOT submit the order
        r4 = self.client.post('/api/chat', json={
            'message': 'Wait, let me check first'
        }).get_json()
        self.assertIsNone(r4['submitted_order'])
        self.assertTrue(r4['order_draft']['awaiting_confirmation'])
        self.assertEqual(len(OrderModel.get_all_orders()), before_count)

        # Turn 5: Explicit confirmation -> submits order & forwards to delivery department
        r5 = self.client.post('/api/chat', json={
            'message': 'Yes, confirm'
        }).get_json()
        self.assertIn('Order Confirmed & Submitted', r5['response'])
        self.assertIn('create_order_tool', r5['tools_used'])
        self.assertIn('forward_to_delivery_tool', r5['tools_used'])
        self.assertIsNotNone(r5['submitted_order'])
        self.assertIsNotNone(r5['dispatch_info'])
        self.assertFalse(r5['order_draft']['active'])

        order_id = r5['submitted_order']['order_id']
        saved_order = OrderModel.get_order_by_id(order_id)
        self.assertIsNotNone(saved_order)
        self.assertEqual(saved_order['customer_name'], 'Bilal Ahmed')
        self.assertEqual(saved_order['total_amount'], 78000.0)
        self.assertEqual(saved_order['source'], 'AI Agent')
        self.assertEqual(saved_order['status'], 'Confirmed')

        dispatch = get_delivery_dispatch_record(order_id)
        self.assertIsNotNone(dispatch)
        self.assertEqual(dispatch['dispatch_status'], 'Queued for Delivery')

    def test_04_order_cancellation_does_not_create_order(self):
        before_count = len(OrderModel.get_all_orders())

        self.client.post('/api/chat', json={'message': 'Order 10 bags of Lucky Cement'})
        r_cancel = self.client.post('/api/chat', json={'message': 'Cancel order'}).get_json()
        self.assertIn('cancelled', r_cancel['response'].lower())
        self.assertFalse(r_cancel['order_draft']['active'])
        self.assertEqual(len(OrderModel.get_all_orders()), before_count)

    def test_05_tonnage_conversion_and_single_turn_all_details(self):
        before_count = len(OrderModel.get_all_orders())

        r1 = self.client.post('/api/chat', json={
            'message': 'Order 1 ton of Amreli Steel, my name is Sana Tariq, phone 0321-7778899, address Plot 12 Gulberg Lahore'
        }).get_json()
        # 1 ton = 1,000 kg * 285 = 285,000.00
        self.assertIn('285,000.00', r1['response'])
        self.assertIn('Sana Tariq', r1['response'])
        self.assertTrue(r1['order_draft']['awaiting_confirmation'])
        self.assertEqual(len(OrderModel.get_all_orders()), before_count)

        # Modify quantity while awaiting confirmation
        r_mod = self.client.post('/api/chat', json={
            'message': 'Change quantity to 1.5 tons'
        }).get_json()
        # 1.5 tons = 1,500 kg * 285 = 427,500.00
        self.assertIn('427,500.00', r_mod['response'])
        self.assertTrue(r_mod['order_draft']['awaiting_confirmation'])
        self.assertEqual(len(OrderModel.get_all_orders()), before_count)

        # Now confirm
        r_conf = self.client.post('/api/chat', json={'message': 'Confirm'}).get_json()
        self.assertIsNotNone(r_conf['submitted_order'])
        self.assertEqual(r_conf['submitted_order']['total_amount'], 427500.0)

    def test_06_informational_queries_still_use_rag_not_agent(self):
        r1 = self.client.post('/api/chat', json={
            'message': 'What is the price of Falcon Cement?'
        }).get_json()
        self.assertEqual(r1['tools_used'], [])
        self.assertIn('2,500', r1['response'])
        self.assertGreater(len(r1.get('retrieved_sources', [])), 0)

        r2 = self.client.post('/api/chat', json={
            'message': 'How do I place an order on this website?'
        }).get_json()
        self.assertEqual(r2['tools_used'], [])

    def test_07_rcc_columns_beams_recommendation_no_unrelated_brands(self):
        for use_ft in (False, True):
            r = self.client.post('/api/chat', json={
                'message': 'Which cement do you recommend for RCC columns and beams?',
                'use_fine_tuned': use_ft
            }).get_json()
            self.assertEqual(r['status'], 'success')
            self.assertEqual(r['tools_used'], [])
            self.assertIn('Falcon Cement', r['response'])
            for unrelated in ('dokken', 'shalimar', 'shanghai', 'bestway', 'maple'):
                self.assertNotIn(unrelated, r['response'].lower())

    def test_08_delivery_question_even_during_active_draft_not_hijacked(self):
        # Step 1: Start an order -> awaiting customer_name
        r1 = self.client.post('/api/chat', json={
            'message': 'I want to order 50 bags of Falcon Cement'
        }).get_json()
        self.assertEqual(r1['order_draft']['last_requested_field'], 'customer_name')

        # Step 2: Ask about delivery to a construction site -> must explain delivery, NOT save as name/address
        r2 = self.client.post('/api/chat', json={
            'message': 'Do you deliver to a construction site?'
        }).get_json()
        self.assertEqual(r2['tools_used'], [])
        self.assertIn('delivery', r2['response'].lower())

        # Verify draft did NOT store the question as customer_name or delivery_address
        draft_res = self.client.get('/api/agent/draft').get_json()['order_draft']
        self.assertIsNone(draft_res['customer_name'])
        self.assertIsNone(draft_res['delivery_address'])

        # Step 3: Ask delivery process without '?'
        r3 = self.client.post('/api/chat', json={
            'message': 'Explain delivery to construction site'
        }).get_json()
        self.assertEqual(r3['tools_used'], [])
        draft_res2 = self.client.get('/api/agent/draft').get_json()['order_draft']
        self.assertIsNone(draft_res2['customer_name'])
        self.assertIsNone(draft_res2['delivery_address'])

    def test_09_fresh_order_resets_stale_customer_details(self):
        # Earlier unfinished order with customer details
        r1 = self.client.post('/api/chat', json={
            'message': 'Order 20 bags Lucky Cement, Name: Old User, Phone: 0300-1111111, Address: Old Street Lahore'
        }).get_json()
        self.assertEqual(r1['order_draft']['customer_name'], 'Old User')

        # Fresh new order -> must NOT leak Old User or Old Street Lahore
        r2 = self.client.post('/api/chat', json={
            'message': 'I want to order 50 bags of Falcon Cement'
        }).get_json()
        self.assertIsNone(r2['order_draft']['customer_name'])
        self.assertIsNone(r2['order_draft']['customer_phone'])
        self.assertIsNone(r2['order_draft']['delivery_address'])
        self.assertNotIn('Old User', r2['response'])
        self.assertIn('125,000.00', r2['response'])


if __name__ == '__main__':
    unittest.main()
