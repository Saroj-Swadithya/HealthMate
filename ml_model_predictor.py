# ml_model_predictor.py  (safer, filtered hybrid version)

import joblib
import nltk
import string
import json
import random
import os
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from textblob import TextBlob
from difflib import SequenceMatcher
from gtts import gTTS

# -------------------------
# Load artifacts (must exist)
# -------------------------
try:
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    tfidf_matrix = joblib.load("tfidf_matrix.pkl")
    answers = joblib.load("answers.pkl")
    tags = joblib.load("tags.pkl")
    print("ML artifacts loaded.")
except Exception as e:
    print("ERROR loading ML artifacts:", e)
    vectorizer, tfidf_matrix, answers, tags = None, None, None, None

# Load intents
try:
    with open("mental_health_data.json", "r", encoding="utf-8") as f:
        intents_data = json.load(f)
    print("Intents loaded.")
except Exception:
    intents_data = {"intents": []}
    print("Warning: mental_health_data.json not found or invalid.")

# Try load merged_training_data.csv for question inspection (optional)
merged_df = None
if os.path.exists("merged_training_data.csv"):
    try:
        import pandas as pd
        merged_df = pd.read_csv("merged_training_data.csv")
    except Exception:
        merged_df = None

# -------------------------
# NLTK & preprocessing
# -------------------------
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    tokens = nltk.word_tokenize(text)
    # keep very short phrases mostly intact
    if len(tokens) <= 2:
        return ' '.join([t.lower() for t in tokens if t not in string.punctuation]).strip()
    processed = [
        lemmatizer.lemmatize(w.lower())
        for w in tokens
        if w.lower() not in stop_words and w not in string.punctuation
    ]
    return " ".join(processed)

def fuzzy_match(a: str, b: str, threshold: float = 0.78) -> bool:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio() >= threshold

def detect_sentiment(text: str) -> str:
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.25:
        return "positive"
    if polarity < -0.25:
        return "negative"
    return "neutral"

# -------------------------
# Voice output helper (optional)
# -------------------------
def speak(text: str):
    """TTS: create and play response.mp3 (works on Windows with start)."""
    try:
        tts = gTTS(text=text, lang='en')
        tts.save("response.mp3")
        # cross-platform: try playsound if available
        try:
            from playsound import playsound
            playsound("response.mp3")
        except Exception:
            # fallback to OS call
            if os.name == "nt":
                os.system("start response.mp3")
            elif os.name == "posix":
                os.system("mpg123 response.mp3 >/dev/null 2>&1 &")
    except Exception as e:
        print("TTS error:", e)

# -------------------------
# Chat memory / analytics
# -------------------------
chat_history = []  # list of {"user": "...", "bot": "...", "sentiment": "...", "intent": "...", "time": ...}
last_tag = None

# -------------------------
# Heuristics / keywords
# -------------------------
MEDICAL_KEYWORDS = {
    "fever","pain","infection","disease","vitamin","antibiotic","diabetes","rash","medicine",
    "cough","cold","flu","blood","bp","pressure","heart","breathe","chest","pregnan","pregnancy",
    "pregnant","stomach","vomit","vomiting","period","menstruation","abdominal","headache","migraine",
    "antibiotic","rash","ulcer","allergy","symptom","test","diagnosis","vaccine","dose","tablet","pill"
}

# -------------------------
# Main response function
# -------------------------
def get_ml_response(user_query: str) -> str:
    """
    Hybrid response:
    - Short conversational queries -> JSON intents (exact/fuzzy)
    - Medical/informational queries -> ML TF-IDF only if confidence high
    - Otherwise: contextual follow-ups or safe clarifying fallback
    """
    global last_tag, chat_history

    if not isinstance(user_query, str) or not user_query.strip():
        return "Please type a message so I can help."

    raw = user_query.strip()
    user_lower = raw.lower()
    processed = preprocess_text(raw)
    sentiment = detect_sentiment(raw)

    # record incoming
    chat_history.append({"user": raw, "bot": None, "sentiment": sentiment, "intent": None})

    # 1) Short/exact conversational checks first (exact or fuzzy)
    # This prevents "hi" / "who are you" being misrouted to ML
    if len(raw.split()) <= 4:
        # exact (case-insensitive) first
        for intent in intents_data.get("intents", []):
            for pattern in intent.get("patterns", []):
                if raw.lower().strip() == pattern.lower().strip():
                    reply = random.choice(intent.get("responses", ["Sure."]))
                    last_tag = intent.get("tag")
                    chat_history[-1].update({"bot": reply, "intent": last_tag})
                    # optionally speak(reply)  # if you want server-side TTS
                    return reply
        # fuzzy match for short queries
        for intent in intents_data.get("intents", []):
            for pattern in intent.get("patterns", []):
                if fuzzy_match(raw, pattern, threshold=0.72):
                    reply = random.choice(intent.get("responses", ["Sure."]))
                    last_tag = intent.get("tag")
                    chat_history[-1].update({"bot": reply, "intent": last_tag})
                    return reply

    # 2) If contains obvious medical keywords -> prioritize ML answer
    if any(k in user_lower for k in MEDICAL_KEYWORDS):
        if vectorizer is None or tfidf_matrix is None or answers is None:
            fallback = "I’m having trouble accessing my medical knowledge right now. Please try again later."
            chat_history[-1].update({"bot": fallback, "intent": "error"})
            return fallback

        # run ML
        try:
            qv = vectorizer.transform([processed])
            sims = cosine_similarity(qv, tfidf_matrix)
            best_idx = int(np.argmax(sims))
            confidence = float(sims[0, best_idx])
        except Exception as e:
            print("ML similarity error:", e)
            fallback = "Sorry, I couldn't process that medical question."
            chat_history[-1].update({"bot": fallback, "intent": "error"})
            return fallback

        # require higher threshold for medical answers (safer)
        MEDICAL_CONF_THRESHOLD = 0.40
        if confidence >= MEDICAL_CONF_THRESHOLD:
            answer = answers[best_idx] if best_idx < len(answers) else ""
            tag_for_row = tags[best_idx] if tags and best_idx < len(tags) else ""

            # final sanity checks: answer shouldn't be empty or extremely long garbage
            if not answer or len(answer.strip()) < 10:
                reply = "I found something but it's unclear. Could you rephrase or give more detail?"
                chat_history[-1].update({"bot": reply, "intent": "ml_low_quality"})
                return reply

            # safety: prepend clear non-diagnostic disclaimer
            disclaimer = ("I am not a doctor. The following is general information only: ")
            reply = disclaimer + answer.strip()

            chat_history[-1].update({"bot": reply, "intent": tag_for_row or "ml_medical", "confidence": confidence})
            # speak(reply)  # optional server TTS
            return reply
        else:
            # low confidence → ask for clarification instead of returning likely wrong answer
            reply = ("That sounds like a medical question. Could you share a bit more detail "
                     "so I can try to help, or consider seeing a healthcare professional for specific advice?")
            chat_history[-1].update({"bot": reply, "intent": "ask_for_clarify", "confidence": confidence})
            return reply

    # 3) Non-medical: try JSON intents (fuzzy/partial)
    for intent in intents_data.get("intents", []):
        for pattern in intent.get("patterns", []):
            if fuzzy_match(raw, pattern, threshold=0.78):
                reply = random.choice(intent.get("responses", ["Okay."]))
                last_tag = intent.get("tag")
                chat_history[-1].update({"bot": reply, "intent": last_tag})
                return reply

    # 4) Contextual follow-ups based on last_tag
    if last_tag:
        if last_tag in ["sad", "stressed", "feeling_bad"]:
            if any(x in user_lower for x in ["month", "week", "day", "long", "since"]):
                reply = "That sounds difficult. Have you been able to talk to someone about it?"
            elif "no" in user_lower:
                reply = "It's okay. You're not alone — I'm here to listen."
            else:
                reply = "I'm here for you. Would you like to try a breathing exercise or share more?"
            chat_history[-1].update({"bot": reply, "intent": last_tag})
            return reply
        elif last_tag in ["help", "skill"]:
            reply = "I can provide general mental-health information, coping tips, and point you to resources. What do you need help with?"
            chat_history[-1].update({"bot": reply, "intent": last_tag})
            return reply

    # 5) ML fallback for anything else (lower threshold than medical but still guarded)
    if vectorizer is not None and tfidf_matrix is not None and answers is not None:
        try:
            qv = vectorizer.transform([processed])
            sims = cosine_similarity(qv, tfidf_matrix)
            best_idx = int(np.argmax(sims))
            confidence = float(sims[0, best_idx])
        except Exception as e:
            print("ML fallback error:", e)
            confidence = 0.0
            best_idx = None

        FALLBACK_CONF_THRESHOLD = 0.30
        if best_idx is not None and confidence >= FALLBACK_CONF_THRESHOLD:
            answer = answers[best_idx] if best_idx < len(answers) else ""
            if answer and len(answer.strip()) >= 10:
                reply = "For your question: " + answer.strip()
                chat_history[-1].update({"bot": reply, "intent": tags[best_idx] if tags and best_idx < len(tags) else "ml_response", "confidence": confidence})
                return reply

    # 6) Final generic fallback (ask to clarify)
    reply = random.choice([
        "I didn't get that clearly. Could you say it another way?",
        "I'm not sure I understood. Could you share more detail?",
        "Could you clarify what you mean so I can help better?"
    ])
    chat_history[-1].update({"bot": reply, "intent": "fallback"})
    return reply
