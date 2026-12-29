import unittest
import os
import sys
import json

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from config import Config
from training.fine_tuning import load_jsonl_dataset, score_sales_behavior
from ai.fine_tuned_model import FineTunedSalesModel


class Phase4FineTuningTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config['TESTING'] = True
        cls.client = cls.app.test_client()

    def test_01_dataset_jsonl_format_and_size(self):
        self.assertTrue(os.path.exists(Config.TRAINING_DATASET_PATH))
        records = load_jsonl_dataset()
        # Requirement: 100-300 high-quality examples in JSONL
        self.assertGreaterEqual(len(records), 100)
        self.assertLessEqual(len(records), 300)

        intents = set()
        for rec in records:
            self.assertIn('instruction', rec)
            self.assertIn('context', rec)
            self.assertIn('response', rec)
            self.assertIn('intent', rec)
            self.assertTrue(len(rec['instruction'].strip()) > 0)
            self.assertTrue(len(rec['response'].strip()) > 0)
            intents.add(rec['intent'])

        self.assertGreaterEqual(len(intents), 6)

    def test_02_lora_adapter_artifacts_exist(self):
        self.assertTrue(
            FineTunedSalesModel.is_adapter_available(),
            "LoRA adapter not found; run training/fine_tuning.py"
        )
        metrics = FineTunedSalesModel.get_metrics()
        self.assertIn('final_train_loss', metrics)
        self.assertIn('final_eval_loss', metrics)
        self.assertIn('trainable_params', metrics)
        self.assertGreater(metrics['trainable_params'], 0)
        self.assertLess(metrics['trainable_pct'], 5.0)

    def test_03_evaluation_report_shows_sales_behavior(self):
        report = FineTunedSalesModel.get_evaluation_report()
        self.assertIn('metrics', report)
        self.assertIn('tuned_samples', report)
        self.assertGreaterEqual(len(report['tuned_samples']), 3)
        self.assertGreaterEqual(
            report['metrics']['avg_tuned_behavior_score'],
            report['metrics']['avg_base_behavior_score']
        )

    def test_04_behavior_scorer_validates_style_and_followup(self):
        sample = (
            "Welcome to PakBuild Supply! Falcon Cement is PKR 2,500 per 50 kg bag "
            "with Cash on Delivery. How many bags do you need for your site?"
        )
        result = score_sales_behavior(sample, expected_intent="price_inquiry")
        self.assertTrue(result['has_followup_question'])
        self.assertGreaterEqual(result['score'], 0.85)
        self.assertIn('50 kg', result['terminology_hits'])

    def test_05_fine_tune_status_and_evaluate_endpoints(self):
        res_status = self.client.get('/api/fine-tune/status')
        self.assertEqual(res_status.status_code, 200)
        s_data = res_status.get_json()
        self.assertEqual(s_data['status'], 'success')
        self.assertTrue(s_data['adapter_available'])

        res_eval = self.client.get('/api/fine-tune/evaluate')
        self.assertEqual(res_eval.status_code, 200)
        e_data = res_eval.get_json()
        self.assertEqual(e_data['status'], 'success')
        self.assertIn('tuned_samples', e_data['evaluation'])

    def test_06_api_chat_with_fine_tuned_lora_and_rag(self):
        res = self.client.post(
            '/api/chat',
            json={
                'message': 'What is the price of Falcon Cement per bag?',
                'use_fine_tuned': True
            }
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn('Fine-Tuned LoRA Adapter', data['model'])
        self.assertGreater(len(data['response'].strip()), 15)
        self.assertGreater(len(data.get('retrieved_sources', [])), 0)


if __name__ == '__main__':
    unittest.main()
