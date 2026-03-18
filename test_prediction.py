import pickle
import numpy as np
from tensorflow.keras.models import load_model

# Check if files exist
import os
print("Checking files...")
print(f"Model exists: {os.path.exists('models/emotion_model.h5')}")
print(f"Vectorizer exists: {os.path.exists('models/vectorizer.pkl')}")

if os.path.exists('models/emotion_model.h5') and os.path.exists('models/vectorizer.pkl'):
    # Load
    model = load_model('models/emotion_model.h5')
    vectorizer = pickle.load(open('models/vectorizer.pkl', 'rb'))
    
    emotion_names = ['Sadness 😢', 'Joy 😊', 'Love 💕', 'Anger 😠', 'Fear 😨', 'Surprise 😲']
    
    # Test
    test_text = input("Enter text to analyze: ")
    text_tfidf = vectorizer.transform([test_text]).toarray()
    prediction = model.predict(text_tfidf, verbose=0)
    emotion_idx = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    print(f"\nDetected Emotion: {emotion_names[emotion_idx]}")
    print(f"Confidence: {confidence:.2f}%")
else:
    print("\n❌ Model files not found! Run: python src/train_model.py")
