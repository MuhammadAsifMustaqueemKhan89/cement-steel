// Floating Chat Widget Controller
document.addEventListener('DOMContentLoaded', function () {
    const chatToggleBtn = document.getElementById('chat-widget-toggle');
    const chatWindow = document.getElementById('chat-widget-window');
    const chatCloseBtn = document.getElementById('chat-widget-close');
    const chatForm = document.getElementById('chat-widget-form');
    const chatInput = document.getElementById('chat-widget-input');
    const chatMessages = document.getElementById('chat-widget-messages');
    const typingIndicator = document.getElementById('chat-widget-typing');

    if (!chatToggleBtn || !chatWindow) return;

    // Toggle widget window
    chatToggleBtn.addEventListener('click', function () {
        if (chatWindow.classList.contains('d-none')) {
            chatWindow.classList.remove('d-none');
            chatInput.focus();
        } else {
            chatWindow.classList.add('d-none');
        }
    });

    chatCloseBtn.addEventListener('click', function () {
        chatWindow.classList.add('d-none');
    });

    // Handle Form Submission
    chatForm.addEventListener('submit', async function (e) {
        e.preventDefault();
        const message = chatInput.value.trim();
        if (!message) return;

        appendWidgetMessage('user', message);
        chatInput.value = '';

        // Show typing
        typingIndicator.classList.remove('d-none');
        chatMessages.scrollTop = chatMessages.scrollHeight;

        try {
            const res = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: message })
            });
            const data = await res.json();
            typingIndicator.classList.add('d-none');

            if (data.status === 'success') {
                appendWidgetMessage('assistant', data.response, data.retrieved_sources || [], data.tools_used || [], data.submitted_order || null);
            } else {
                appendWidgetMessage('assistant', 'Sorry, I encountered an issue: ' + (data.message || 'Please try again.'));
            }
        } catch (err) {
            typingIndicator.classList.add('d-none');
            appendWidgetMessage('assistant', 'Network error. Please try again.');
        }
    });

    function appendWidgetMessage(role, text, sources = [], toolsUsed = [], submittedOrder = null) {
        const msgWrapper = document.createElement('div');
        msgWrapper.className = `d-flex mb-2 ${role === 'user' ? 'justify-content-end' : 'justify-content-start'}`;

        let formatted = text.replace(/\n/g, '<br>');
        formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

        let toolsHtml = '';
        if (role === 'assistant' && toolsUsed && toolsUsed.length > 0) {
            const tTags = toolsUsed.map(t =>
                `<span class="badge bg-primary bg-opacity-10 text-primary border me-1" style="font-size: 0.63rem;">${t}</span>`
            ).join('');
            toolsHtml = `<div class="mt-1 pt-1 border-top text-muted" style="font-size: 0.68rem;"><i class="bi bi-tools text-primary me-1"></i>Tools: ${tTags}</div>`;
        }

        let orderHtml = '';
        if (role === 'assistant' && submittedOrder && submittedOrder.order_id) {
            orderHtml = `<div class="mt-1 pt-1"><a href="/order/success/${submittedOrder.order_id}" class="btn btn-success btn-sm py-0 px-2" style="font-size: 0.72rem;">View Receipt (${submittedOrder.order_ref})</a></div>`;
        }

        let sourcesHtml = '';
        if (role === 'assistant' && sources && sources.length > 0) {
            const tags = sources.slice(0, 2).map(s =>
                `<span class="badge bg-light text-dark border me-1" style="font-size: 0.65rem;">${s.source}</span>`
            ).join('');
            sourcesHtml = `<div class="mt-1 pt-1 border-top text-muted" style="font-size: 0.68rem;"><i class="bi bi-database-check text-success me-1"></i>Sources: ${tags}</div>`;
        }

        if (role === 'user') {
            msgWrapper.innerHTML = `
                <div class="p-2 px-3 rounded-3 text-white small shadow-sm" style="background-color: #1e293b; max-width: 85%;">
                    ${formatted}
                </div>
            `;
        } else {
            msgWrapper.innerHTML = `
                <div class="d-flex align-items-start" style="max-width: 88%;">
                    <div class="bg-warning text-dark rounded-circle me-2 d-flex align-items-center justify-content-center flex-shrink-0" style="width: 26px; height: 26px; font-size: 0.8rem;">
                        <i class="bi bi-robot"></i>
                    </div>
                    <div class="p-2 px-3 rounded-3 bg-white border text-dark small shadow-sm">
                        ${formatted}
                        ${toolsHtml}
                        ${orderHtml}
                        ${sourcesHtml}
                    </div>
                </div>
            `;
        }
        chatMessages.appendChild(msgWrapper);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // Quick chip clicks
    window.widgetQuickAsk = function (text) {
        chatInput.value = text;
        chatForm.dispatchEvent(new Event('submit'));
    };
});
