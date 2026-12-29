import os
import secrets
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

class Config:
    # Read secret key from environment; generate a temporary random key if unset for local dev
    SECRET_KEY = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
    DATABASE_PATH = os.environ.get('DATABASE_PATH', os.path.join(BASE_DIR, 'database', 'store.db'))
    KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, 'knowledge_base')
    VECTOR_STORE_DIR = os.environ.get('VECTOR_STORE_DIR', os.path.join(BASE_DIR, 'database', 'vector_store'))
    EMBEDDING_MODEL_NAME = os.environ.get('EMBEDDING_MODEL_NAME', 'all-MiniLM-L6-v2')
    BASE_LLM_MODEL_NAME = os.environ.get('BASE_LLM_MODEL_NAME', 'HuggingFaceTB/SmolLM2-135M-Instruct')
    LORA_ADAPTER_DIR = os.path.join(BASE_DIR, 'training', 'lora_adapter')
    TRAINING_DATASET_PATH = os.path.join(BASE_DIR, 'training', 'dataset.jsonl')
    # Delivery staff credentials must be provided via environment variables (.env)
    DELIVERY_STAFF_USERNAME = os.environ.get('DELIVERY_STAFF_USERNAME')
    DELIVERY_STAFF_PASSWORD = os.environ.get('DELIVERY_STAFF_PASSWORD')
