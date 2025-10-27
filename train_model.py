import pandas as pd
import nltk
import string
import joblib
import json
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# --- Setup NLTK ---
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('punkt_tab')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# --- Text Preprocessing ---
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    tokens = nltk.word_tokenize(text)
    if len(tokens) <= 2:
        return ' '.join([t.lower() for t in tokens if t not in string.punctuation])
    processed = [
        lemmatizer.lemmatize(word.lower())
        for word in tokens
        if word.lower() not in stop_words and word not in string.punctuation
    ]
    return ' '.join(processed)

# --- Load CSV Data ---
print("Loading CSV data...")
try:
    df_train = pd.read_csv('train_data_chatbot.csv')
    df_val = pd.read_csv('validation_data_chatbot.csv')
    df = pd.concat([df_train, df_val], ignore_index=True)

    # Keep only clean, concise Q&A
    df = df[df['short_answer'].str.len() < 250]
    df = df[df['short_question'].str.len() > 4]
    df.dropna(subset=['short_question', 'short_answer'], inplace=True)

except FileNotFoundError:
    print("Error: Missing CSV files.")
    exit()

# --- Load JSON Data ---
print("Loading JSON intents...")
try:
    with open("mental_health_data.json", "r", encoding="utf-8") as f:
        intents = json.load(f)
    json_rows = []
    for intent in intents.get("intents", []):
        tag = intent.get("tag", "")
        for pattern in intent.get("patterns", []):
            json_rows.append({
                "short_question": pattern,
                "short_answer": intent.get("responses", [""])[0],
                "tag": tag
            })
    df_json = pd.DataFrame(json_rows)

    # Weight JSON more heavily
    df_json = pd.concat([df_json] * 3, ignore_index=True)
    df = pd.concat([df, df_json], ignore_index=True)

    df.drop_duplicates(subset=['short_question'], inplace=True)
    df['tag'] = df.get('tag', "").fillna("")

except FileNotFoundError:
    print("Warning: No JSON found. Using CSV only.")
    df['tag'] = ""

# --- Preprocess ---
print("Preprocessing questions...")
df['processed_question'] = df['short_question'].apply(preprocess_text)

# --- Train TF-IDF Model ---
print("Training TF-IDF model...")
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(df['processed_question'])

# --- Save Model Files ---
print("Saving artifacts...")
joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')
joblib.dump(tfidf_matrix, 'tfidf_matrix.pkl')
joblib.dump(df['short_answer'].tolist(), 'answers.pkl')
joblib.dump(df['tag'].tolist(), 'tags.pkl')

df.to_csv("merged_training_data.csv", index=False)
print("✅ Training complete. Files saved.")
