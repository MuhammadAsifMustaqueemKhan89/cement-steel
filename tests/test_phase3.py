import unittest
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from ai.embeddings import DocumentLoader
from ai.rag import RAGPipeline, get_rag_pipeline


class Phase3RAGTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.client = cls.app.test_client()
        cls.rag = get_rag_pipeline()
        cls.rag.build_index()

    def test_01_knowledge_base_chunking(self):
        chunks = DocumentLoader.load_knowledge_base()
        sources = {c['source'] for c in chunks}
        self.assertIn('products.csv', sources)
        self.assertIn('business_info.txt', sources)
        self.assertIn('delivery_policy.txt', sources)
        self.assertIn('faq.txt', sources)
        self.assertGreaterEqual(len(chunks), 12)

    def test_02_faiss_index_persisted(self):
        self.assertTrue(os.path.exists(self.rag.index_path))
        self.assertTrue(os.path.exists(self.rag.metadata_path))
        status = self.rag.get_status()
        self.assertTrue(status['indexed'])
        self.assertGreaterEqual(status['total_chunks'], 12)

    def test_03_rag_retrieve_warehouse_locations(self):
        results = self.rag.retrieve("Where are your Lahore and Karachi depots located?", top_k=3)
        self.assertGreater(len(results), 0)
        combined = " ".join(r['text'] for r in results)
        self.assertIn("Korangi Industrial Area", combined)
        self.assertIn("Sundar Industrial Estate", combined)

    def test_04_rag_retrieve_damaged_bag_policy(self):
        results = self.rag.retrieve("What happens if a cement bag is torn or damaged during unloading?", top_k=3)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]['source'], 'delivery_policy.txt')
        self.assertIn("replaced immediately", results[0]['text'].lower())

    def test_05_rag_retrieve_product_storage(self):
        results = self.rag.retrieve("How high can I stack Falcon Cement bags during storage?", top_k=3)
        self.assertGreater(len(results), 0)
        combined = " ".join(r['text'] for r in results)
        self.assertIn("10 bags", combined)

    def test_06_api_chat_returns_rag_sources_and_grounded_answer(self):
        res = self.client.post('/api/chat', json={'message': 'Where are your regional warehouses located?'})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn('retrieved_sources', data)
        self.assertGreater(len(data['retrieved_sources']), 0)
        self.assertIn("Korangi", data['response'])

    def test_07_api_chat_torn_bag_policy(self):
        res = self.client.post('/api/chat', json={'message': 'What if a cement bag gets torn during delivery?'})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn("delivery_policy.txt", [s['source'] for s in data['retrieved_sources']])
        self.assertIn("replaced", data['response'].lower())

    def test_08_api_rag_status_and_rebuild(self):
        res_status = self.client.get('/api/rag/status')
        self.assertEqual(res_status.status_code, 200)
        status_data = res_status.get_json()
        self.assertEqual(status_data['status'], 'success')
        self.assertTrue(status_data['rag']['indexed'])

        res_rebuild = self.client.post('/api/rag/rebuild')
        self.assertEqual(res_rebuild.status_code, 200)
        rebuild_data = res_rebuild.get_json()
        self.assertEqual(rebuild_data['status'], 'success')
        self.assertGreaterEqual(rebuild_data['indexed_chunks'], 12)


if __name__ == '__main__':
    unittest.main()
