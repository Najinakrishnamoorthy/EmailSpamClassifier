import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

st.set_page_config(page_title="Email Spam Classifier", layout="centered")

@st.cache_resource
def load_model():
    model      = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    return model, vectorizer

model, vectorizer = load_model()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", "", text)
    tokens = [w for w in text.split() if w not in stop_words]
    return " ".join(tokens)

st.title("Spam Email Detector")
st.write("Enter the email text:")

email_input = st.text_area(
    label="",
    placeholder="Congratulations!! You have won Rs. 100000.\nClick here to Redeem!!",
    height=130,
    label_visibility="collapsed"
)

if st.button("Check for Spam"):
    if email_input.strip() == "":
        st.warning("Please enter some email text.")
    else:
        cleaned = clean_text(email_input)
        vector  = vectorizer.transform([cleaned])
        pred    = model.predict(vector)[0]

        if pred == 1:
            st.error("🚨 **SPAM** – This email looks like spam!")
        else:
            st.success("✅ **HAM** – This email appears to be legitimate.")
