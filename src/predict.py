import pickle
import numpy as np
from tensorflow.keras.models import load_model

# Load model and vectorizer
model = load_model('models/emotion_model.h5')
vectorizer = pickle.load(open('models/vectorizer.pkl', 'rb'))

emotion_names = ['Sadness 😢', 'Joy 😊', 'Love 💕', 'Anger 😠', 'Fear 😨', 'Surprise 😲']

def predict_emotion(text):
    """Predict emotion from text"""
    text_tfidf = vectorizer.transform([text]).toarray()
    prediction = model.predict(text_tfidf, verbose=0)
    emotion_idx = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    return emotion_names[emotion_idx], confidence, prediction[0]

# Test examples for all 6 emotions
test_sentences = [
    "I am so happy today! Everything is going great!",  # Joy
    "I feel terrible and sad about what happened.",      # Sadness
    "I love you so much! You mean everything to me!",    # Love
    "I am really angry and frustrated with this!",       # Anger
    "I'm scared and worried about the future.",          # Fear
    "Wow! I can't believe this happened! Amazing!",      # Surprise
]

print("=== Testing 6-Emotion Detection ===\n")
for sentence in test_sentences:
    emotion, confidence, all_probs = predict_emotion(sentence)
    print(f"Text: {sentence}")
    print(f"Predicted: {emotion} (Confidence: {confidence:.2f}%)")
    print(f"All probabilities: {[f'{p*100:.1f}%' for p in all_probs]}\n")
