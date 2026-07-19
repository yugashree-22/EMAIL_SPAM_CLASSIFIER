import streamlit as st
import pickle
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

# Create Stemmer
ps = PorterStemmer()

# Load Model and Vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
tfidf = pickle.load(open("vectorizer.pkl", "rb"))

# Text Preprocessing Function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []

    # Remove special characters
    for word in text:
        if word.isalnum():
            y.append(word)

    text = y[:]
    y.clear()

    # Remove stopwords and punctuation
    for word in text:
        if word not in stopwords.words("english") and word not in string.punctuation:
            y.append(word)

    text = y[:]
    y.clear()

    # Stemming
    for word in text:
        y.append(ps.stem(word))

    return " ".join(y)


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AI Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp{
    background: linear-gradient(to right,#e3f2fd,#ffffff);
}

h1{
    text-align:center;
    color:#0d47a1;
}

.stTextArea textarea{
    border-radius:12px;
    border:2px solid #1976d2;
    font-size:16px;
}

.stButton>button{
    width:100%;
    height:50px;
    border-radius:12px;
    background:#1976d2;
    color:white;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#1565c0;
    color:white;
}

.result{
    padding:15px;
    border-radius:10px;
    text-align:center;
    font-size:22px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------- UI ----------------

st.title("📧 AI Email Spam Classifier")

st.markdown(
    "<h4 style='text-align:center;color:gray;'>Detect whether an Email or SMS is Spam or Ham using Machine Learning</h4>",
    unsafe_allow_html=True,
)

st.write("")

message = st.text_area(
    "📩 Enter your Email or SMS",
    height=180,
    placeholder="Type or paste your message here..."
)

if st.button("🔍 Predict"):

    if message.strip() == "":
        st.warning("⚠ Please enter a message.")

    else:

        transformed = transform_text(message)

        vector = tfidf.transform([transformed]).toarray()

        prediction = model.predict(vector)[0]

        confidence = model.predict_proba(vector).max() * 100

        st.write("### Prediction Result")

        if prediction == "spam":
            st.error("🚫 SPAM MESSAGE DETECTED")
        else:
            st.success("✅ SAFE (HAM) MESSAGE")

        st.progress(confidence / 100)

        st.info(f"Confidence Score : {confidence:.2f}%")