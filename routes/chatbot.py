from flask import Blueprint, render_template, request, jsonify, session
from ai.llm import get_ai_response
from ai.rag import get_rag_pipeline
from ai.fine_tuned_model import FineTunedSalesModel
from ai.agent import OrderProcessingAgent

chatbot_bp = Blueprint('chatbot', __name__)

@chatbot_bp.route('/chat')
def chat_page():
    return render_template('chat.html')

@chatbot_bp.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.get_json(silent=True) or request.form
    user_message = data.get('message', '').strip()
    use_fine_tuned = bool(data.get('use_fine_tuned', False))
    
    if not user_message:
        return jsonify({'status': 'error', 'message': 'Message cannot be empty'}), 400

    # Retrieve or initialize chat history and agent draft from session
    if 'chat_history' not in session:
        session['chat_history'] = []
    if 'agent_order_draft' not in session:
        session['agent_order_draft'] = OrderProcessingAgent.new_draft()

    history = session['chat_history']

    # Step 1: Check if AI Order Processing Agent handles this turn (order intent / active draft)
    try:
        agent_result = OrderProcessingAgent.process_message(
            user_message, session_state=session.get('agent_order_draft')
        )
        if agent_result.get('handled'):
            ai_message = agent_result['response']
            session['agent_order_draft'] = agent_result['order_draft']
            history.append({'role': 'user', 'content': user_message})
            history.append({'role': 'assistant', 'content': ai_message})
            session['chat_history'] = history[-16:]
            session.modified = True

            return jsonify({
                'status': 'success',
                'response': ai_message,
                'model': agent_result['model'],
                'api_error': None,
                'retrieved_sources': [],
                'tools_used': agent_result.get('tools_used', []),
                'order_draft': agent_result.get('order_draft'),
                'submitted_order': agent_result.get('submitted_order'),
                'dispatch_info': agent_result.get('dispatch_info'),
                'history': session['chat_history']
            })

        # Step 2: General Q&A / RAG / Fine-Tuned Sales Advisor
        result = get_ai_response(user_message, conversation_history=history, use_fine_tuned=use_fine_tuned)
        ai_message = result.get('response', '')
        model_name = result.get('model', 'Pre-trained Assistant')
        api_error = result.get('api_error')
        retrieved_sources = result.get('retrieved_sources', [])

        if session.get('agent_order_draft', {}).get('active'):
            ai_message += "\n\n*(Note: You still have an active draft order open — share your remaining details, say **Confirm**, or say **Cancel order** anytime.)*"

        # Update history
        history.append({'role': 'user', 'content': user_message})
        history.append({'role': 'assistant', 'content': ai_message})

        # Keep history manageable (last 16 messages)
        session['chat_history'] = history[-16:]
        session.modified = True

        return jsonify({
            'status': 'success',
            'response': ai_message,
            'model': model_name,
            'api_error': api_error,
            'retrieved_sources': retrieved_sources,
            'tools_used': [],
            'submitted_order': None,
            'history': session['chat_history']
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f"An error occurred while generating response: {str(e)}"
        }), 500

@chatbot_bp.route('/api/chat/history', methods=['GET'])
def get_history():
    return jsonify({
        'status': 'success',
        'history': session.get('chat_history', [])
    })

@chatbot_bp.route('/api/chat/clear', methods=['POST'])
def clear_history():
    session['chat_history'] = []
    session['agent_order_draft'] = OrderProcessingAgent.new_draft()
    session.modified = True
    return jsonify({'status': 'success', 'message': 'Chat history and order draft cleared'})

@chatbot_bp.route('/api/agent/draft', methods=['GET'])
def get_agent_draft():
    return jsonify({
        'status': 'success',
        'order_draft': session.get('agent_order_draft', OrderProcessingAgent.new_draft())
    })

@chatbot_bp.route('/api/agent/reset', methods=['POST'])
def reset_agent_draft():
    session['agent_order_draft'] = OrderProcessingAgent.new_draft()
    session.modified = True
    return jsonify({'status': 'success', 'message': 'Agent order draft reset'})

@chatbot_bp.route('/api/rag/status', methods=['GET'])
def rag_status():
    try:
        status = get_rag_pipeline().get_status()
        return jsonify({'status': 'success', 'rag': status})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@chatbot_bp.route('/api/rag/rebuild', methods=['POST'])
def rag_rebuild():
    try:
        count = get_rag_pipeline().build_index()
        return jsonify({'status': 'success', 'indexed_chunks': count})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@chatbot_bp.route('/api/fine-tune/status', methods=['GET'])
def fine_tune_status():
    try:
        available = FineTunedSalesModel.is_adapter_available()
        metrics = FineTunedSalesModel.get_metrics()
        return jsonify({
            'status': 'success',
            'adapter_available': available,
            'metrics': metrics
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@chatbot_bp.route('/api/fine-tune/evaluate', methods=['GET'])
def fine_tune_evaluate():
    try:
        report = FineTunedSalesModel.get_evaluation_report()
        if not report:
            return jsonify({'status': 'error', 'message': 'Evaluation report not found. Run training/fine_tuning.py first.'}), 404
        return jsonify({'status': 'success', 'evaluation': report})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
