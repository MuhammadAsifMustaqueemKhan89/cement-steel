import os
import threading
from flask import Flask
from config import Config
from database.db import init_db
from routes.website import website_bp
from routes.chatbot import chatbot_bp
from routes.orders import orders_bp
from routes.delivery import delivery_bp

def _warmup_rag():
    try:
        from ai.rag import get_rag_pipeline
        from ai.embeddings import EmbeddingModel
        get_rag_pipeline().load_or_build()
        EmbeddingModel.get_model()
    except Exception:
        pass

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # Initialize Database
    with app.app_context():
        init_db()

    # Register blueprints
    app.register_blueprint(website_bp)
    app.register_blueprint(chatbot_bp)
    app.register_blueprint(orders_bp)
    app.register_blueprint(delivery_bp)

    return app

app = create_app()

if __name__ == '__main__':
    threading.Thread(target=_warmup_rag, daemon=True).start()
    print("=" * 60)
    print(" PakBuild Cement & Steel AI Store (Phase 7 - Demo Ready):")
    print(" Store: http://127.0.0.1:5000")
    print(" CCP Demo Hub: http://127.0.0.1:5000/demo")
    print(" Delivery Portal: http://127.0.0.1:5000/delivery")
    print("=" * 60)
    debug_mode = os.environ.get('FLASK_DEBUG', 'false').lower() in ('1', 'true', 'yes')
    app.run(host='0.0.0.0', port=5000, debug=debug_mode)
