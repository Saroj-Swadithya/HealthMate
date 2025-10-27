# Core imports
from flask import Flask, request, jsonify, render_template
import nltk
from ml_model_predictor import get_ml_response

app = Flask(__name__)

# --- ROUTES ---

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/basic-screen')
def BasicScreen():
    return render_template('basicScreen.html')

@app.route('/depression')
def Depression():
    return render_template('info-depress.html')

@app.route('/anxiety')
def Anxiety():
    return render_template('info-anxiety.html')

@app.route('/autism')
def Autism():
    return render_template('info-autism.html')

@app.route('/test-depression')
def TestDepression():
    return render_template('test_dep.html')

@app.route('/test-anxiety')
def TestAnxiety():
    return render_template('test_anx.html')

@app.route('/test-stress')
def TestStress():
    return render_template('test_stress.html')

@app.route("/analytics")
def analytics():
    from ml_model_predictor import chat_history
    return render_template("analytics.html", chat_history=chat_history)

@app.route('/ChatBot')
def ChatBot():
    return render_template('bot_index.html')

# --- MAIN CHATBOT ENDPOINT ---
@app.route('/message', methods=['POST'])
def message():
    user_input = request.json.get('message')
    if not user_input:
        return jsonify({"reply": "Please type a message."})

    reply = get_ml_response(user_input)
    print(f"User: {user_input} → Bot: {reply}")
    return jsonify({'reply': reply})

if __name__ == '__main__':
    # Ensure NLTK data exists before starting
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/wordnet')
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("Downloading missing NLTK resources...")
        nltk.download('punkt')
        nltk.download('wordnet')
        nltk.download('stopwords')
        nltk.download('punkt_tab')

    app.run(debug=True)
