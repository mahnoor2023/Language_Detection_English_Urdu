import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_PATH = Path(__file__).parent / "train-00000-of-00001.parquet"


def clean_text(sentence):
    """Lowercase, remove digits and punctuation, fix spaces."""
    sentence = re.sub(r"\d+", " ", sentence.lower())
    sentence = re.sub(r"[^\w\s]", " ", sentence)
    return re.sub(r"\s+", " ", sentence).strip()


@st.cache_resource(show_spinner="Training the model...")
def train_model():
    """Same data preparation and model as the notebook."""
    raw = pd.read_parquet(DATA_PATH)
    pairs = pd.DataFrame({
        "english": raw["translation"].apply(lambda p: p["en"]),
        "urdu": raw["translation"].apply(lambda p: p["ur"]),
    })
    pairs = pairs[pairs["english"].str.split().str.len() >= 3]
    pairs = pairs[pairs["urdu"].str.split().str.len() >= 3]
    pairs = pairs.drop_duplicates(subset="english").drop_duplicates(subset="urdu")
    shuffled = pairs.sample(frac=1, random_state=42).reset_index(drop=True)
    middle = len(shuffled) // 2

    data = pd.concat([
        pd.DataFrame({"text": shuffled["english"][:middle].head(4000).values, "label": "English"}),
        pd.DataFrame({"text": shuffled["urdu"][middle:].head(4000).values, "label": "Urdu"}),
    ], ignore_index=True)
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    data["clean_text"] = data["text"].apply(clean_text)
    data = data[data["clean_text"] != ""]

    train, _ = train_test_split(data, test_size=0.2, random_state=42, stratify=data["label"])
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3))
    model = MultinomialNB().fit(vectorizer.fit_transform(train["clean_text"]), train["label"])
    return vectorizer, model


st.title("English or Urdu?")
st.write("Type one sentence and the model will tell you its language.")

vectorizer, model = train_model()
sentence = st.text_area("Your sentence")

if st.button("Detect language", type="primary"):
    cleaned = clean_text(sentence)
    if not cleaned:
        st.warning("Type some words. Numbers and symbols alone cannot be detected.")
    else:
        features = vectorizer.transform([cleaned])
        st.success(f"Language: {model.predict(features)[0]}")
        st.write(f"Confidence: {model.predict_proba(features).max() * 100:.2f}%")

st.caption("Limitation: Roman Urdu (for example, kya haal hai) is detected as English.")
