import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model

# Page config
st.set_page_config(page_title="6 Emotion Detector", page_icon="🎭", layout="centered")

# Load model and vectorizer
@st.cache_resource
def load_models():
    model = load_model('models/emotion_model.h5')
    vectorizer = pickle.load(open('models/vectorizer.pkl', 'rb'))
    return model, vectorizer

model, vectorizer = load_models()
emotion_names = ['Sadness 😢', 'Joy 😊', 'Love 💕', 'Anger 😠', 'Fear 😨', 'Surprise 😲']

# Title
st.title('🎭 Emotion Detection from Text')
st.markdown('**Detect 6 emotions (Sadness, Joy, Love, Anger, Fear, Surprise) from text**')
st.markdown('---')

# Input
text_input = st.text_area('Enter your text here:', height=120, 
                           placeholder="Type or paste text to analyze emotions...")

# Predict button
if st.button('🔍 Predict Emotion', type='primary'):
    if text_input.strip():
        with st.spinner('Analyzing...'):
            # Predict
            text_tfidf = vectorizer.transform([text_input]).toarray()
            prediction = model.predict(text_tfidf, verbose=0)
            emotion_idx = np.argmax(prediction)
            confidence = prediction[0]
            
            # Display result
            st.success(f'**Detected Emotion:** {emotion_names[emotion_idx]}')
            
            # Confidence bars
            st.markdown('**Confidence Scores:**')
            for i, (emotion, conf) in enumerate(zip(emotion_names, confidence)):
                st.progress(float(conf), text=f"{emotion}: {conf*100:.1f}%")
    else:
        st.warning('Please enter some text to analyze!')

# Footer
st.markdown('---')
st.markdown('*Built with TensorFlow & Streamlit | 6-Emotion ANN Classifier*')
