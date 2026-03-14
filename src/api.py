from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from retriever import Retriever
from generator import Generator
from ingest import ingest_pdf
import time
import os
import shutil

app = FastAPI()

retriever = Retriever()
generator = Generator()

DATA_DIR = "../data/papers"
os.makedirs(DATA_DIR, exist_ok=True)


class QueryRequest(BaseModel):
    query: str


@app.get("/", response_class=HTMLResponse)
def root():
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Document QA Assistant</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

        :root {
            --bg-primary: #0a0a0f;
            --bg-secondary: #12121a;
            --bg-card: rgba(255, 255, 255, 0.03);
            --bg-card-hover: rgba(255, 255, 255, 0.06);
            --border: rgba(255, 255, 255, 0.06);
            --border-focus: rgba(139, 92, 246, 0.5);
            --text-primary: #f0f0f5;
            --text-secondary: #8b8b9e;
            --text-muted: #55556a;
            --accent: #8b5cf6;
            --accent-glow: rgba(139, 92, 246, 0.15);
            --accent-hover: #a78bfa;
            --success: #10b981;
            --error: #ef4444;
        }

        body {
            font-family: 'Inter', -apple-system, system-ui, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
        }

        /* Animated background */
        body::before {
            content: '';
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background:
                radial-gradient(ellipse 80% 60% at 50% -20%, rgba(139, 92, 246, 0.08), transparent),
                radial-gradient(ellipse 60% 40% at 80% 80%, rgba(59, 130, 246, 0.05), transparent),
                radial-gradient(ellipse 50% 50% at 20% 90%, rgba(168, 85, 247, 0.04), transparent);
            z-index: 0;
            pointer-events: none;
        }

        .app {
            position: relative;
            z-index: 1;
            max-width: 800px;
            margin: 0 auto;
            padding: 2rem 1.5rem;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }

        /* Header */
        .header {
            text-align: center;
            padding: 2rem 0 1.5rem;
        }

        .header-icon {
            font-size: 2.5rem;
            margin-bottom: 1rem;
            display: inline-block;
            animation: float 3s ease-in-out infinite;
        }

        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-6px); }
        }

        .header h1 {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            background: linear-gradient(135deg, #f0f0f5, #8b5cf6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
        }

        .header p {
            color: var(--text-secondary);
            font-size: 0.9rem;
            font-weight: 400;
            max-width: 500px;
            margin: 0 auto;
            line-height: 1.5;
        }

        .status {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.7rem;
            font-weight: 500;
            color: var(--success);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-top: 1rem;
            padding: 0.3rem 0.8rem;
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.15);
            border-radius: 100px;
        }

        .status-dot {
            width: 6px;
            height: 6px;
            background: var(--success);
            border-radius: 50%;
            animation: pulse 2s ease-in-out infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.4; }
        }

        /* Upload Area */
        .upload-area {
            margin-top: 1.5rem;
            background: var(--bg-card);
            border: 2px dashed rgba(255, 255, 255, 0.15);
            border-radius: 16px;
            padding: 2rem;
            text-align: center;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
            cursor: pointer;
        }

        .upload-area:hover, .upload-area.dragover {
            border-color: var(--accent);
            background: var(--bg-card-hover);
            box-shadow: 0 0 20px var(--accent-glow);
        }

        .upload-icon {
            font-size: 2rem;
            margin-bottom: 0.5rem;
            color: var(--accent);
        }

        .upload-text {
            color: var(--text-primary);
            font-size: 0.95rem;
            font-weight: 500;
            margin-bottom: 0.25rem;
        }

        .upload-subtext {
            color: var(--text-secondary);
            font-size: 0.75rem;
        }

        .upload-input {
            position: absolute;
            top: 0; left: 0; width: 100%; height: 100%;
            opacity: 0;
            cursor: pointer;
        }

        .upload-progress {
            display: none;
            margin-top: 1rem;
        }

        .progress-bar-bg {
            height: 6px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 3px;
            overflow: hidden;
            margin-bottom: 0.5rem;
        }

        .progress-bar-fill {
            height: 100%;
            width: 0%;
            background: var(--accent);
            transition: width 0.3s ease;
        }

        .progress-text {
            font-size: 0.75rem;
            color: var(--text-secondary);
        }

        /* Input Area */
        .input-area {
            margin-top: 1.5rem;
            position: relative;
        }

        .input-wrapper {
            position: relative;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            transition: all 0.3s ease;
            overflow: hidden;
        }

        .input-wrapper:focus-within {
            border-color: var(--border-focus);
            box-shadow: 0 0 0 3px var(--accent-glow), 0 8px 32px rgba(0, 0, 0, 0.3);
        }

        .input-wrapper textarea {
            width: 100%;
            padding: 1.1rem 1.25rem;
            padding-right: 3.5rem;
            background: transparent;
            border: none;
            color: var(--text-primary);
            font-family: inherit;
            font-size: 0.95rem;
            line-height: 1.5;
            resize: none;
            outline: none;
            min-height: 56px;
            max-height: 200px;
        }

        .input-wrapper textarea::placeholder {
            color: var(--text-muted);
        }

        .send-btn {
            position: absolute;
            right: 0.6rem;
            bottom: 0.6rem;
            width: 40px;
            height: 40px;
            border: none;
            border-radius: 12px;
            background: var(--accent);
            color: white;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s ease;
        }

        .send-btn:hover:not(:disabled) {
            background: var(--accent-hover);
            transform: scale(1.05);
        }

        .send-btn:disabled {
            opacity: 0.3;
            cursor: not-allowed;
        }

        .send-btn svg {
            width: 18px;
            height: 18px;
        }

        .hint {
            text-align: center;
            margin-top: 0.6rem;
            font-size: 0.72rem;
            color: var(--text-muted);
        }

        /* Chat Messages */
        .messages {
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 1.25rem;
            margin-top: 2rem;
            padding-bottom: 2rem;
        }

        .message {
            animation: slideUp 0.4s ease-out;
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message-label {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }

        .message-label.user { color: var(--accent); }
        .message-label.assistant { color: var(--success); }
        .message-label.system { color: #3b82f6; }

        .message-bubble {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            font-size: 0.9rem;
            line-height: 1.7;
            color: var(--text-primary);
        }

        .message-bubble.user {
            background: rgba(139, 92, 246, 0.06);
            border-color: rgba(139, 92, 246, 0.1);
        }

        .message-bubble.system {
            background: rgba(59, 130, 246, 0.06);
            border-color: rgba(59, 130, 246, 0.15);
            font-style: italic;
        }

        .message-meta {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-top: 0.5rem;
            font-size: 0.7rem;
            color: var(--text-muted);
        }

        .message-meta span {
            display: flex;
            align-items: center;
            gap: 0.3rem;
        }

        /* Loading */
        .loading-dots {
            display: flex;
            gap: 4px;
            padding: 0.5rem 0;
        }

        .loading-dots span {
            width: 6px;
            height: 6px;
            background: var(--accent);
            border-radius: 50%;
            animation: bounce 1.2s ease-in-out infinite;
        }

        .loading-dots span:nth-child(2) { animation-delay: 0.15s; }
        .loading-dots span:nth-child(3) { animation-delay: 0.3s; }

        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0.6); opacity: 0.3; }
            40% { transform: scale(1); opacity: 1; }
        }

        /* Error */
        .error-msg {
            background: rgba(239, 68, 68, 0.08);
            border: 1px solid rgba(239, 68, 68, 0.2);
            color: #fca5a5;
            border-radius: 10px;
            padding: 0.8rem 1rem;
            font-size: 0.82rem;
            margin-top: 0.5rem;
        }

        @media (max-width: 600px) {
            .app { padding: 1rem; }
            .header h1 { font-size: 1.4rem; }
        }
    </style>
</head>
<body>
    <div class="app">
        <header class="header">
            <div class="header-icon">📄</div>
            <h1>Document QA Assistant</h1>
            <p>Upload any PDF document and instantly ask questions about it. Powered by local RAG.</p>
            <div class="status" id="statusBadge">
                <div class="status-dot"></div>
                System Ready
            </div>
        </header>

        <div class="upload-area" id="uploadArea">
            <input type="file" id="fileInput" class="upload-input" accept=".pdf" />
            <div id="uploadContent">
                <div class="upload-icon">📁</div>
                <div class="upload-text">Drag & drop a PDF here</div>
                <div class="upload-subtext">or click to browse from your computer</div>
            </div>
            
            <div class="upload-progress" id="uploadProgress">
                <div class="progress-bar-bg">
                    <div class="progress-bar-fill" id="progressBar"></div>
                </div>
                <div class="progress-text" id="progressText">Ingesting document... (this may take a minute)</div>
            </div>
        </div>

        <div class="input-area">
            <div class="input-wrapper">
                <textarea id="queryInput"
                    placeholder="Ask a question about the uploaded document..."
                    rows="1"
                    onkeydown="handleKey(event)"
                    oninput="autoResize(this)"
                ></textarea>
                <button class="send-btn" id="sendBtn" onclick="sendQuery()">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="22" y1="2" x2="11" y2="13"></line>
                        <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
                    </svg>
                </button>
            </div>
            <div class="hint">Press Enter to send · Shift+Enter for new line</div>
        </div>

        <div class="messages" id="messages"></div>
    </div>

    <script>
        // Upload logic
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const uploadContent = document.getElementById('uploadContent');
        const uploadProgress = document.getElementById('uploadProgress');
        const progressBar = document.getElementById('progressBar');
        const progressText = document.getElementById('progressText');
        
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            uploadArea.addEventListener(eventName, () => uploadArea.classList.add('dragover'), false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, () => uploadArea.classList.remove('dragover'), false);
        });

        uploadArea.addEventListener('drop', handleDrop, false);
        fileInput.addEventListener('change', (e) => handleFiles(e.target.files));

        function handleDrop(e) {
            const dt = e.dataTransfer;
            const files = dt.files;
            handleFiles(files);
        }

        function handleFiles(files) {
            if (files.length === 0) return;
            const file = files[0];
            
            if (file.type !== "application/pdf") {
                alert("Please upload a PDF file.");
                return;
            }
            
            uploadFile(file);
        }

        async function uploadFile(file) {
            if (isLoading) return;
            
            isLoading = true;
            fileInput.disabled = true;
            uploadContent.style.display = 'none';
            uploadProgress.style.display = 'block';
            progressBar.style.width = '30%';
            progressText.innerText = `Uploading and chunking ${file.name}...`;
            
            const formData = new FormData();
            formData.append('file', file);

            try {
                // We don't have true upload progress from fetch, so we simulate progress
                let progressInterval = setInterval(() => {
                    let currentWidth = parseInt(progressBar.style.width) || 30;
                    if (currentWidth < 90) progressBar.style.width = (currentWidth + 5) + '%';
                }, 1000);

                const res = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });

                clearInterval(progressInterval);
                progressBar.style.width = '100%';

                if (!res.ok) {
                    const errorMsg = await res.text();
                    throw new Error(errorMsg || `Server error (${res.status})`);
                }

                const data = await res.json();
                
                setTimeout(() => {
                    uploadContent.style.display = 'block';
                    uploadProgress.style.display = 'none';
                    progressBar.style.width = '0%';
                    fileInput.disabled = false;
                    
                    addMessage('system', `✅ Successfully ingested <strong>${file.name}</strong>.<br>Generated ${data.chunks_added} chunks. You can now ask questions about it!`);
                    isLoading = false;
                }, 500);

            } catch (err) {
                uploadContent.style.display = 'block';
                uploadProgress.style.display = 'none';
                fileInput.disabled = false;
                isLoading = false;
                addMessage('system', `❌ Upload failed: ${err.message}`);
            }
        }


        // Chat logic
        const input = document.getElementById('queryInput');
        const sendBtn = document.getElementById('sendBtn');
        const messagesDiv = document.getElementById('messages');
        let isLoading = false;

        function autoResize(el) {
            el.style.height = 'auto';
            el.style.height = Math.min(el.scrollHeight, 200) + 'px';
        }

        function handleKey(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendQuery();
            }
        }

        function addMessage(role, content, meta) {
            const msg = document.createElement('div');
            msg.className = 'message';

            let metaHtml = '';
            if (meta) {
                metaHtml = `<div class="message-meta">
                    <span>⚡ ${meta.latency}s</span>
                </div>`;
            }

            let headerHTML = '';
            if (role === 'user') headerHTML = '<div class="message-label user">⬥ You</div>';
            else if (role === 'assistant') headerHTML = '<div class="message-label assistant">⬥ Assistant</div>';
            else if (role === 'system') headerHTML = '<div class="message-label system">⬥ System</div>';

            msg.innerHTML = `
                ${headerHTML}
                <div class="message-bubble ${role}">${role === 'system' ? content : formatText(content)}</div>
                ${metaHtml}
            `;
            messagesDiv.appendChild(msg);
            msg.scrollIntoView({ behavior: 'smooth', block: 'end' });
            return msg;
        }

        function formatText(text) {
            return text
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/\\n/g, '<br>');
        }

        function addLoading() {
            const msg = document.createElement('div');
            msg.className = 'message';
            msg.id = 'loading-msg';
            msg.innerHTML = `
                <div class="message-label assistant">⬥ Assistant</div>
                <div class="message-bubble">
                    <div class="loading-dots">
                        <span></span><span></span><span></span>
                    </div>
                    <span style="font-size:0.8rem;color:var(--text-muted);">Searching index & generating answer...</span>
                </div>
            `;
            messagesDiv.appendChild(msg);
            msg.scrollIntoView({ behavior: 'smooth', block: 'end' });
        }

        function removeLoading() {
            const el = document.getElementById('loading-msg');
            if (el) el.remove();
        }

        async function sendQuery() {
            const query = input.value.trim();
            if (!query || isLoading) return;

            isLoading = true;
            sendBtn.disabled = true;

            addMessage('user', query);
            input.value = '';
            autoResize(input);

            addLoading();

            try {
                const res = await fetch('/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query })
                });

                removeLoading();

                if (!res.ok) throw new Error(`Server error (${res.status})`);

                const data = await res.json();
                addMessage('assistant', data.answer, {
                    latency: data.latency_seconds
                });
            } catch (err) {
                removeLoading();
                const errDiv = document.createElement('div');
                errDiv.className = 'error-msg';
                errDiv.textContent = 'Something went wrong: ' + err.message;
                messagesDiv.appendChild(errDiv);
            }

            isLoading = false;
            sendBtn.disabled = false;
            input.focus();
        }

        input.focus();
    </script>
</body>
</html>"""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    start = time.perf_counter()
    file_path = os.path.join(DATA_DIR, file.filename)
    
    # Save uploaded file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Ingest it to update FAISS index and metadata
    try:
        chunks_added = ingest_pdf(file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {str(e)}")
        
    # Reload the retriever to pick up the new index state
    retriever.reload()
    
    latency = time.perf_counter() - start
    return {
        "status": "success",
        "filename": file.filename,
        "chunks_added": chunks_added,
        "latency_seconds": round(latency, 2)
    }


@app.post("/ask")
def ask(request: QueryRequest):
    start = time.perf_counter()

    chunks = retriever.search(request.query)
    answer = generator.generate(request.query, chunks)

    latency = time.perf_counter() - start

    return {
        "answer": answer,
        "latency_seconds": round(latency, 3)
    }