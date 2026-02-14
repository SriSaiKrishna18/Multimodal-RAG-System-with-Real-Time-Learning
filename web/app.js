/**
 * RAG Assistant - Modern Chat Interface with History & Streaming
 */

const API = '/api';

// State
let chatHistory = [];
let documents = [];
let currentSessionId = generateSessionId();
let isStreaming = false;

// DOM Elements
const $ = id => document.getElementById(id);
const $$ = sel => document.querySelectorAll(sel);

const els = {
    // Sidebar
    newChatBtn: $('new-chat-btn'),
    chatHistoryList: $('chat-history-list'),
    docsList: $('docs-list'),
    docsCount: $('docs-count'),
    uploadBtn: $('upload-btn'),
    statusDot: document.querySelector('.status-dot'),
    statusText: document.querySelector('.status-text'),

    // Main
    messagesContainer: $('messages-container'),
    welcomeScreen: $('welcome-screen'),
    chatMessages: $('chat-messages'),
    typingIndicator: $('typing-indicator'),

    // Input
    queryInput: $('query-input'),
    sendBtn: $('send-btn'),

    // Header
    clearChatBtn: $('clear-chat-btn'),

    // Modal
    uploadModal: $('upload-modal'),
    closeUploadModal: $('close-upload-modal'),
    dropZone: $('drop-zone'),
    fileInput: $('file-input'),
    uploadProgress: $('upload-progress'),
    progressFill: $('progress-fill'),
    progressText: $('progress-text'),

    // Toast
    toastContainer: $('toast-container'),
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadChatHistory();
    loadDocuments();
    checkHealth();
    setupEventListeners();
    autoResizeTextarea();
});

function setupEventListeners() {
    // Send message
    els.sendBtn.addEventListener('click', sendMessage);
    els.queryInput.addEventListener('keydown', e => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // Auto-resize textarea
    els.queryInput.addEventListener('input', autoResizeTextarea);

    // New chat
    els.newChatBtn.addEventListener('click', startNewChat);
    els.clearChatBtn.addEventListener('click', clearCurrentChat);

    // Upload
    els.uploadBtn.addEventListener('click', () => showModal(els.uploadModal));
    $('quick-upload')?.addEventListener('click', () => showModal(els.uploadModal));
    els.closeUploadModal.addEventListener('click', () => hideModal(els.uploadModal));
    document.querySelector('.modal-backdrop')?.addEventListener('click', () => hideModal(els.uploadModal));

    // Drop zone
    els.dropZone.addEventListener('click', () => els.fileInput.click());
    els.dropZone.addEventListener('dragover', e => {
        e.preventDefault();
        els.dropZone.classList.add('dragover');
    });
    els.dropZone.addEventListener('dragleave', () => {
        els.dropZone.classList.remove('dragover');
    });
    els.dropZone.addEventListener('drop', e => {
        e.preventDefault();
        els.dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
    });
    els.fileInput.addEventListener('change', e => {
        if (e.target.files.length) uploadFile(e.target.files[0]);
    });

    // Example buttons
    $$('.example-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            els.queryInput.value = btn.dataset.q;
            sendMessage();
        });
    });

    // Keyboard shortcuts
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape') hideAllModals();
    });
}

// ===== Chat Functions =====

async function sendMessage() {
    const query = els.queryInput.value.trim();
    if (!query || isStreaming) return;

    // Hide welcome screen
    els.welcomeScreen.classList.add('hidden');

    // Add user message
    addMessage('user', query);
    els.queryInput.value = '';
    autoResizeTextarea();

    // Show typing indicator
    showTyping();
    isStreaming = true;
    els.sendBtn.disabled = true;

    const startTime = Date.now();

    try {
        // Try streaming first for better UX
        const useStreaming = true;

        if (useStreaming) {
            await streamResponse(query, startTime);
        } else {
            // Fallback to regular request
            const response = await fetch(`${API}/query`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    query,
                    top_k: 3,  // Reduced for speed
                    include_sources: true
                }),
            });

            if (!response.ok) throw new Error(`Server error: ${response.status}`);

            const data = await response.json();
            hideTyping();

            // Add assistant message with sources
            addMessage('assistant', data.answer, {
                sources: data.sources,
                time: Math.round(data.total_time_ms),
            });
        }

    } catch (error) {
        hideTyping();
        addMessage('assistant', `⚠️ Error: ${error.message}. Please try again.`);
        showToast('Failed to get response', 'error');
    } finally {
        isStreaming = false;
        els.sendBtn.disabled = false;
    }

    // Save chat history
    saveChatHistory();
}

async function streamResponse(query, startTime) {
    // Create placeholder message
    const messageDiv = createStreamingMessage();
    const textContainer = messageDiv.querySelector('.message-text');

    hideTyping();

    try {
        // First get sources with a quick retrieval-only call
        const response = await fetch(`${API}/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query,
                top_k: 3,
                include_sources: true
            }),
        });

        if (!response.ok) throw new Error(`Server error: ${response.status}`);

        const data = await response.json();
        const elapsed = Date.now() - startTime;

        // Clear the loading timer
        if (messageDiv._timerInterval) {
            clearInterval(messageDiv._timerInterval);
        }

        // Simulate streaming by revealing text progressively
        const words = data.answer.split(' ');
        let currentText = '';

        for (let i = 0; i < words.length; i++) {
            currentText += (i === 0 ? '' : ' ') + words[i];
            textContainer.innerHTML = formatMarkdown(currentText + '▌');
            scrollToBottom();

            // Dynamic delay - faster for longer responses
            const delay = words.length > 100 ? 10 : words.length > 50 ? 20 : 30;
            await sleep(delay);
        }

        // Final update without cursor
        textContainer.innerHTML = formatMarkdown(data.answer);

        // Add sources
        if (data.sources && data.sources.length > 0) {
            addSourcesToMessage(messageDiv, data.sources);
        }

        // Add timing info
        addMetaToMessage(messageDiv, elapsed);

        // Add to chat history
        chatHistory.push({
            role: 'assistant',
            content: data.answer,
            meta: { sources: data.sources, time: elapsed },
            timestamp: Date.now()
        });

    } catch (error) {
        textContainer.innerHTML = `<p>⚠️ Error: ${error.message}</p>`;
        throw error;
    }
}

function createStreamingMessage() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant streaming';

    messageDiv.innerHTML = `
        <div class="message-avatar">🧠</div>
        <div class="message-content">
            <div class="message-bubble">
                <div class="message-text">
                    <div class="loading-animation">
                        <div class="loading-spinner"></div>
                        <div class="loading-status">
                            <span class="loading-text">Analyzing documents</span>
                            <span class="loading-dots"></span>
                        </div>
                        <div class="loading-timer">0s</div>
                    </div>
                </div>
            </div>
        </div>
    `;

    els.chatMessages.appendChild(messageDiv);
    scrollToBottom();

    // Start elapsed time counter
    const timerEl = messageDiv.querySelector('.loading-timer');
    const startTime = Date.now();
    messageDiv._timerInterval = setInterval(() => {
        const elapsed = Math.round((Date.now() - startTime) / 1000);
        timerEl.textContent = `${elapsed}s`;
    }, 1000);

    return messageDiv;
}

function addSourcesToMessage(messageDiv, sources) {
    const bubble = messageDiv.querySelector('.message-bubble');
    const sourcesHtml = `
        <div class="sources-card">
            <div class="sources-header">
                <span>📚</span> Sources (${sources.length})
            </div>
            ${sources.map(src => `
                <div class="source-item">
                    <span class="source-num">${src.index}</span>
                    <div class="source-info">
                        <div class="source-title">${escapeHtml(src.document_title)}</div>
                        <div class="source-preview">${escapeHtml(src.preview)}</div>
                    </div>
                    <span class="source-score">${Math.round(src.score * 100)}%</span>
                </div>
            `).join('')}
        </div>
    `;
    bubble.insertAdjacentHTML('beforeend', sourcesHtml);
}

function addMetaToMessage(messageDiv, timeMs) {
    const content = messageDiv.querySelector('.message-content');
    content.insertAdjacentHTML('beforeend', `
        <div class="message-meta"><span>⏱️ ${Math.round(timeMs)}ms</span></div>
        <div class="feedback-buttons">
            <button class="feedback-btn" onclick="sendFeedback(this, 1)">👍 Helpful</button>
            <button class="feedback-btn" onclick="sendFeedback(this, 0)">👎 Not helpful</button>
        </div>
    `);
}

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function addMessage(role, content, meta = {}) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;

    const avatar = role === 'user' ? '👤' : '🧠';
    const formattedContent = formatMarkdown(content);

    let sourcesHtml = '';
    if (meta.sources && meta.sources.length > 0) {
        sourcesHtml = `
            <div class="sources-card">
                <div class="sources-header">
                    <span>📚</span> Sources (${meta.sources.length})
                </div>
                ${meta.sources.map(src => `
                    <div class="source-item">
                        <span class="source-num">${src.index}</span>
                        <div class="source-info">
                            <div class="source-title">${escapeHtml(src.document_title)}</div>
                            <div class="source-preview">${escapeHtml(src.preview)}</div>
                        </div>
                        <span class="source-score">${Math.round(src.score * 100)}%</span>
                    </div>
                `).join('')}
            </div>
        `;
    }

    let metaHtml = '';
    if (meta.time) {
        metaHtml = `<div class="message-meta"><span>⏱️ ${meta.time}ms</span></div>`;
    }

    let feedbackHtml = '';
    if (role === 'assistant') {
        feedbackHtml = `
            <div class="feedback-buttons">
                <button class="feedback-btn" onclick="sendFeedback(this, 1)">👍 Helpful</button>
                <button class="feedback-btn" onclick="sendFeedback(this, 0)">👎 Not helpful</button>
            </div>
        `;
    }

    messageDiv.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">
            <div class="message-bubble">
                <div class="message-text">${formattedContent}</div>
                ${sourcesHtml}
            </div>
            ${metaHtml}
            ${feedbackHtml}
        </div>
    `;

    els.chatMessages.appendChild(messageDiv);
    scrollToBottom();

    // Save to history
    chatHistory.push({ role, content, meta, timestamp: Date.now() });
}


function formatMarkdown(text) {
    let html = escapeHtml(text);

    // Headers
    html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
    html = html.replace(/^## (.+)$/gm, '<h3>$1</h3>');
    html = html.replace(/^\*\*(.+?)\*\*$/gm, '<h3>$1</h3>');

    // Bold
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

    // Italic
    html = html.replace(/_(.+?)_/g, '<em>$1</em>');
    html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');

    // Code
    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Lists
    html = html.replace(/^[\-\*] (.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');

    // Numbered lists
    html = html.replace(/^\d+\. (.+)$/gm, '<li>$1</li>');

    // Blockquotes
    html = html.replace(/^&gt; (.+)$/gm, '<blockquote>$1</blockquote>');

    // Source citations - highlight them
    html = html.replace(/\[Source (\d+)\]/g, '<strong class="citation">[Source $1]</strong>');
    html = html.replace(/\[Source (\d+), (\d+)\]/g, '<strong class="citation">[Source $1, $2]</strong>');

    // Paragraphs
    html = html.replace(/\n\n/g, '</p><p>');
    html = html.replace(/\n/g, '<br>');

    return `<p>${html}</p>`;
}

function showTyping() {
    els.typingIndicator.classList.remove('hidden');
    scrollToBottom();
}

function hideTyping() {
    els.typingIndicator.classList.add('hidden');
}

function scrollToBottom() {
    els.messagesContainer.scrollTop = els.messagesContainer.scrollHeight;
}

// ===== Chat History =====

function saveChatHistory() {
    const sessions = JSON.parse(localStorage.getItem('ragSessions') || '{}');
    sessions[currentSessionId] = {
        messages: chatHistory,
        updatedAt: Date.now(),
        title: chatHistory[0]?.content.slice(0, 50) || 'New Chat',
    };
    localStorage.setItem('ragSessions', JSON.stringify(sessions));
    renderChatHistoryList();
}

function loadChatHistory() {
    const sessions = JSON.parse(localStorage.getItem('ragSessions') || '{}');

    // Load current session if exists
    if (sessions[currentSessionId]) {
        chatHistory = sessions[currentSessionId].messages || [];
        renderMessages();
    }

    renderChatHistoryList();
}

function renderChatHistoryList() {
    const sessions = JSON.parse(localStorage.getItem('ragSessions') || '{}');
    const sessionList = Object.entries(sessions)
        .map(([id, data]) => ({ id, ...data }))
        .sort((a, b) => b.updatedAt - a.updatedAt)
        .slice(0, 10);

    if (sessionList.length === 0) {
        els.chatHistoryList.innerHTML = '<div class="empty-history">No conversations yet</div>';
        return;
    }

    els.chatHistoryList.innerHTML = sessionList.map(session => `
        <div class="chat-history-item ${session.id === currentSessionId ? 'active' : ''}" 
             onclick="loadSession('${session.id}')">
            <span class="chat-icon">💬</span>
            <span class="chat-title">${escapeHtml(session.title)}</span>
        </div>
    `).join('');
}

function renderMessages() {
    if (chatHistory.length === 0) {
        els.welcomeScreen.classList.remove('hidden');
        els.chatMessages.innerHTML = '';
        return;
    }

    els.welcomeScreen.classList.add('hidden');
    els.chatMessages.innerHTML = '';

    chatHistory.forEach(msg => {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${msg.role}`;

        const avatar = msg.role === 'user' ? '👤' : '🧠';
        const formattedContent = formatMarkdown(msg.content);

        let sourcesHtml = '';
        if (msg.meta?.sources && msg.meta.sources.length > 0) {
            sourcesHtml = `
                <div class="sources-card">
                    <div class="sources-header">
                        <span>📚</span> Sources (${msg.meta.sources.length})
                    </div>
                    ${msg.meta.sources.map(src => `
                        <div class="source-item">
                            <span class="source-num">${src.index}</span>
                            <div class="source-info">
                                <div class="source-title">${escapeHtml(src.document_title)}</div>
                                <div class="source-preview">${escapeHtml(src.preview)}</div>
                            </div>
                            <span class="source-score">${Math.round(src.score * 100)}%</span>
                        </div>
                    `).join('')}
                </div>
            `;
        }

        messageDiv.innerHTML = `
            <div class="message-avatar">${avatar}</div>
            <div class="message-content">
                <div class="message-bubble">
                    <div class="message-text">${formattedContent}</div>
                    ${sourcesHtml}
                </div>
            </div>
        `;

        els.chatMessages.appendChild(messageDiv);
    });

    scrollToBottom();
}

window.loadSession = function (sessionId) {
    currentSessionId = sessionId;
    const sessions = JSON.parse(localStorage.getItem('ragSessions') || '{}');
    chatHistory = sessions[sessionId]?.messages || [];
    renderMessages();
    renderChatHistoryList();
};

function startNewChat() {
    currentSessionId = generateSessionId();
    chatHistory = [];
    els.chatMessages.innerHTML = '';
    els.welcomeScreen.classList.remove('hidden');
    renderChatHistoryList();
}

function clearCurrentChat() {
    if (!confirm('Clear this conversation?')) return;

    const sessions = JSON.parse(localStorage.getItem('ragSessions') || '{}');
    delete sessions[currentSessionId];
    localStorage.setItem('ragSessions', JSON.stringify(sessions));

    startNewChat();
    showToast('Conversation cleared', 'success');
}

function generateSessionId() {
    return 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
}

// ===== Documents =====

async function loadDocuments() {
    try {
        const response = await fetch(`${API}/documents`);
        const data = await response.json();

        documents = data.documents || [];
        els.docsCount.textContent = documents.length;

        if (documents.length === 0) {
            els.docsList.innerHTML = '<div class="empty-docs">No documents uploaded</div>';
        } else {
            els.docsList.innerHTML = documents.map(doc => `
                <div class="doc-item">
                    <span class="doc-icon">${getFileIcon(doc.file_type)}</span>
                    <div class="doc-info">
                        <div class="doc-title">${escapeHtml(doc.title)}</div>
                        <div class="doc-meta">${doc.chunks} chunks</div>
                    </div>
                    <button class="doc-delete" onclick="deleteDocument('${doc.id}')" title="Delete">🗑️</button>
                </div>
            `).join('');
        }
    } catch (error) {
        console.error('Failed to load documents:', error);
    }
}

function getFileIcon(type) {
    const icons = { pdf: '📕', markdown: '📝', text: '📄', code: '💻' };
    return icons[type] || '📄';
}

async function uploadFile(file) {
    els.dropZone.classList.add('hidden');
    els.uploadProgress.classList.remove('hidden');
    els.progressFill.style.width = '20%';
    els.progressText.textContent = `Uploading ${file.name}...`;

    const formData = new FormData();
    formData.append('file', file);

    try {
        els.progressFill.style.width = '50%';

        const response = await fetch(`${API}/ingest/file`, {
            method: 'POST',
            body: formData,
        });

        els.progressFill.style.width = '80%';

        if (!response.ok) throw new Error('Upload failed');

        const data = await response.json();

        els.progressFill.style.width = '100%';
        els.progressText.textContent = `✅ ${data.title} uploaded (${data.chunks_created} chunks)`;

        showToast(`Uploaded: ${data.title}`, 'success');

        setTimeout(() => {
            hideModal(els.uploadModal);
            els.dropZone.classList.remove('hidden');
            els.uploadProgress.classList.add('hidden');
            els.progressFill.style.width = '0%';
            loadDocuments();
        }, 1500);

    } catch (error) {
        els.progressText.textContent = `❌ Upload failed: ${error.message}`;
        showToast('Upload failed', 'error');

        setTimeout(() => {
            els.dropZone.classList.remove('hidden');
            els.uploadProgress.classList.add('hidden');
            els.progressFill.style.width = '0%';
        }, 2000);
    }
}

window.deleteDocument = async function (id) {
    if (!confirm('Delete this document?')) return;

    try {
        await fetch(`${API}/documents/${id}`, { method: 'DELETE' });
        showToast('Document deleted', 'success');
        loadDocuments();
    } catch (error) {
        showToast('Delete failed', 'error');
    }
};

// ===== Feedback =====

window.sendFeedback = async function (btn, value) {
    const buttons = btn.parentElement.querySelectorAll('.feedback-btn');
    buttons.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');

    try {
        await fetch(`${API}/feedback`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: chatHistory[chatHistory.length - 2]?.content || '',
                rating: value ? 5 : 1,
                helpful: !!value
            }),
        });
    } catch (error) {
        console.error('Feedback error:', error);
    }
};

// ===== Health Check =====

async function checkHealth() {
    try {
        const response = await fetch(`${API}/health`);
        const data = await response.json();

        els.statusDot.className = `status-dot ${data.status}`;
        els.statusText.textContent = data.llm_available ? 'AI Ready' : 'LLM Offline';
    } catch (error) {
        els.statusDot.className = 'status-dot unhealthy';
        els.statusText.textContent = 'Server Offline';
    }
}

// ===== Utilities =====

function autoResizeTextarea() {
    els.queryInput.style.height = 'auto';
    els.queryInput.style.height = Math.min(els.queryInput.scrollHeight, 150) + 'px';
}

function showModal(modal) {
    modal.classList.remove('hidden');
}

function hideModal(modal) {
    modal.classList.add('hidden');
}

function hideAllModals() {
    $$('.modal').forEach(m => m.classList.add('hidden'));
}

function showToast(message, type = '') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    els.toastContainer.appendChild(toast);

    setTimeout(() => {
        toast.remove();
    }, 3000);
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
