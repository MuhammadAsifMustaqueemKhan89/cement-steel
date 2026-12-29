import unittest
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from ai.prompts import SYSTEM_PROMPT
from ai.llm import get_ai_response

class Phase2TestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.client = cls.app.test_client()

    def test_01_system_prompt_configuration(self):
        self.assertIn("Falcon Cement", SYSTEM_PROMPT)
        self.assertIn("2,500", SYSTEM_PROMPT)
        self.assertIn("Lucky Cement", SYSTEM_PROMPT)
        self.assertIn("2,300", SYSTEM_PROMPT)
        self.assertIn("Amreli Steel", SYSTEM_PROMPT)
        self.assertIn("285", SYSTEM_PROMPT)
        self.assertIn("Naveena Steel", SYSTEM_PROMPT)
        self.assertIn("280", SYSTEM_PROMPT)
        self.assertIn("Cash on Delivery", SYSTEM_PROMPT)

    def test_02_chat_page_renders(self):
        response = self.client.get('/chat')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Sales Advisor", response.data)
        self.assertIn(b"PakBuild Sales Assistant", response.data)

    def test_03_api_chat_empty_validation(self):
        response = self.client.post('/api/chat', json={'message': ''})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data['status'], 'error')

    def test_04_api_chat_pricing_inquiry(self):
        response = self.client.post('/api/chat', json={'message': 'What are your cement prices?'})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn("Falcon Cement", data['response'])
        self.assertIn("2,500", data['response'])
        self.assertIn("Lucky Cement", data['response'])
        self.assertIn("2,300", data['response'])

    def test_05_api_chat_steel_inquiry(self):
        response = self.client.post('/api/chat', json={'message': 'Tell me about Naveena Steel and its rate'})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn("Naveena Steel", data['response'])
        self.assertIn("280", data['response'])

    def test_06_api_chat_calculation(self):
        response = self.client.post('/api/chat', json={'message': 'Calculate price for 50 bags of falcon cement'})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['status'], 'success')
        # 50 * 2500 = 125,000
        self.assertIn("125,000", data['response'])

    def test_07_api_chat_how_to_order(self):
        response = self.client.post('/api/chat', json={'message': 'How do I place an order?'})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn("Cash on Delivery", data['response'])

    def test_08_api_chat_conversational_greeting(self):
        response = self.client.post('/api/chat', json={'message': 'Hello, how can you help me today?'})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn("PakBuild Supply", data['response'])

    def test_09_api_chat_construction_knowledge(self):
        # Grade 40 vs 60 query
        res1 = self.client.post('/api/chat', json={'message': 'What is the difference between grade 40 and grade 60 steel?'})
        self.assertEqual(res1.status_code, 200)
        data1 = res1.get_json()
        self.assertIn("60,000 psi", data1['response'])

        # Concrete mix ratio query
        res2 = self.client.post('/api/chat', json={'message': 'What is the standard concrete mix ratio for slabs?'})
        self.assertEqual(res2.status_code, 200)
        data2 = res2.get_json()
        self.assertIn("1 : 2 : 4", data2['response'])

    def test_10_api_chat_history_and_clear(self):
        # Post a message
        self.client.post('/api/chat', json={'message': 'Hello assistant'})
        
        # Check history
        res_hist = self.client.get('/api/chat/history')
        self.assertEqual(res_hist.status_code, 200)
        hist_data = res_hist.get_json()
        self.assertGreaterEqual(len(hist_data['history']), 2)

        # Clear history
        res_clear = self.client.post('/api/chat/clear')
        self.assertEqual(res_clear.status_code, 200)

        # Verify empty history
        res_hist2 = self.client.get('/api/chat/history')
        self.assertEqual(len(res_hist2.get_json()['history']), 0)

if __name__ == '__main__':
    unittest.main()
