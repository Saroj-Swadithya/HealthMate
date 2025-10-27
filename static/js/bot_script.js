// ----------------------
// Send Message Function
// ----------------------
async function sendMessage() {
    const inputBox = document.getElementById('user-input');
    const message = inputBox.value.trim();
    inputBox.value = '';

    if (!message) return;

    const chatBox = document.getElementById('chat-box');

    // Create user message wrapper
    const userMessageWrapper = document.createElement('div');
    userMessageWrapper.classList.add('message-wrapper', 'user-wrapper');

    const userMessageDiv = document.createElement('div');
    userMessageDiv.classList.add('message', 'user');
    userMessageDiv.textContent = message;

    userMessageWrapper.appendChild(userMessageDiv);
    chatBox.appendChild(userMessageWrapper);
    chatBox.scrollTop = chatBox.scrollHeight;

    // Add loading indicator wrapper
    const loadingWrapper = document.createElement('div');
    loadingWrapper.classList.add('message-wrapper');

    const loadingDiv = document.createElement('div');
    loadingDiv.classList.add('message', 'bot');
    const loadingIndicator = document.createElement('div');
    loadingIndicator.classList.add('loading-indicator');
    loadingDiv.appendChild(loadingIndicator);

    loadingWrapper.appendChild(loadingDiv);
    chatBox.appendChild(loadingWrapper);
    chatBox.scrollTop = chatBox.scrollHeight;

    try {
        const response = await fetch('/message', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
        });
        const data = await response.json();

        // Remove loading indicator
        chatBox.removeChild(loadingWrapper);

        // Create bot message wrapper
        const botMessageWrapper = document.createElement('div');
        botMessageWrapper.classList.add('message-wrapper');

        const botMessageDiv = document.createElement('div');
        botMessageDiv.classList.add('message', 'bot');
        botMessageDiv.textContent = data.reply;

        botMessageWrapper.appendChild(botMessageDiv);
        chatBox.appendChild(botMessageWrapper);
        chatBox.scrollTop = chatBox.scrollHeight;

        // ---- Bot speaks reply (TTS) ----
        const tts = new SpeechSynthesisUtterance(data.reply);
        tts.lang = "en-US";
        window.speechSynthesis.speak(tts);

    } catch (error) {
        console.error("Error:", error);
        chatBox.removeChild(loadingWrapper);
        const errorDiv = document.createElement('div');
        errorDiv.classList.add('message', 'bot');
        errorDiv.textContent = "Sorry, I couldn't connect right now.";
        chatBox.appendChild(errorDiv);
    }
}

// ----------------------
// Handle Enter Key
// ----------------------
function handleKeyPress(event) {
    if (event.key === 'Enter') {
        sendMessage();
    }
}

// ----------------------
// Refresh Chat
// ----------------------
function refreshChat() {
    const chatBox = document.getElementById('chat-box');
    chatBox.innerHTML = '';
}

// ----------------------
// 🎤 Voice Input
// ----------------------
function startVoiceInput() {
    if (!('webkitSpeechRecognition' in window || 'SpeechRecognition' in window)) {
        alert('Sorry, your browser does not support speech recognition.');
        return;
    }

    const recognition = new (window.SpeechRecognition || window.webkitSpeechRecognition)();
    recognition.lang = 'en-US';
    recognition.start();

    // Add a small listening message
    const chatBox = document.getElementById('chat-box');
    const listeningMsg = document.createElement('div');
    listeningMsg.classList.add('message', 'bot');
    listeningMsg.textContent = "🎙️ Listening...";
    chatBox.appendChild(listeningMsg);
    chatBox.scrollTop = chatBox.scrollHeight;

    recognition.onresult = function(event) {
        const speechText = event.results[0][0].transcript;
        document.getElementById('user-input').value = speechText;
        sendMessage();
    };

    recognition.onerror = function(event) {
        const errorMsg = document.createElement('div');
        errorMsg.classList.add('message', 'bot');
        errorMsg.textContent = "⚠️ Voice recognition error: " + event.error;
        chatBox.appendChild(errorMsg);
    };
}
