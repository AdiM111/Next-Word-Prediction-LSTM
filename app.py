import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🤖",
    layout="centered"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(to right,#eef2f3,#d9e4f5);
}

.main-title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#1E3A8A;
}

.sub-title{
    text-align:center;
    font-size:18px;
    color:gray;
    margin-bottom:30px;
}

.prediction-box{
    background:white;
    padding:25px;
    border-radius:15px;
    box-shadow:0px 6px 20px rgba(0,0,0,0.15);
    text-align:center;
    margin-top:20px;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:50px;
    font-size:14px;
}

.stButton>button{
    width:100%;
    background:#2563EB;
    color:white;
    height:50px;
    border-radius:12px;
    font-size:18px;
    font-weight:bold;
    border:none;
}

.stButton>button:hover{
    background:#1D4ED8;
    color:white;
}

textarea,
input{
    font-size:18px !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Files
# -----------------------------
@st.cache_resource
def load_resources():

    model = load_model("model.h5")

    with open("tokenizer.pkl","rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pkl","rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len

model, tokenizer, max_len = load_resources()


# Reverse dictionary (Fast lookup)
reverse_word_index = {index: word for word, index in tokenizer.word_index.items()}

# Warm-up model (First prediction fast ho jayegi)
dummy_input = np.zeros((1, max_len - 1))
model.predict(dummy_input, verbose=0)

# -----------------------------
# Prediction Function
# -----------------------------
def predict_next_word(text):

    sequence = tokenizer.texts_to_sequences([text])[0]

    sequence = pad_sequences(
        [sequence],
        maxlen=max_len-1,
        padding="pre"
    )

    prediction = model.predict(sequence, verbose=0)

    predicted_index = np.argmax(prediction)

    for word,index in tokenizer.word_index.items():

        if index == predicted_index:
            return word

    return "Not Found"

# -----------------------------
# Header
# -----------------------------
st.markdown("<div class='main-title'>🤖 Next Word Prediction</div>", unsafe_allow_html=True)

st.markdown("<div class='sub-title'>Deep Learning Project using LSTM</div>", unsafe_allow_html=True)

# -----------------------------
# Input
# -----------------------------
text = st.text_input(
    "Enter your sentence",
    placeholder="Example: Deep learning is"
)

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Next Word"):

    if text.strip()=="":

        st.warning("Please enter a sentence.")

    else:

        with st.spinner("Predicting..."):

            next_word = predict_next_word(text)

        st.markdown(f"""
        <div class="prediction-box">

        <h3>Predicted Next Word</h3>

        <h1 style="color:#2563EB;">
        {next_word}
        </h1>

        <hr>

        <h4>Complete Sentence</h4>

        <p style="font-size:20px;">
        {text} <b style="color:#1E3A8A;">{next_word}</b>
        </p>

        </div>
        """, unsafe_allow_html=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown("""
<div class="footer">

Made with ❤️ using TensorFlow, LSTM & Streamlit

</div>
""", unsafe_allow_html=True)