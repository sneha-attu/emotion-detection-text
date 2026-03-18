import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

# Create folders
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

# Emotion mapping
emotion_map = {
    0: 'Sadness',
    1: 'Joy',
    2: 'Love',
    3: 'Anger',
    4: 'Fear',
    5: 'Surprise'
}

# Load data
print("Loading datasets...")
train_df = pd.read_csv('data/training.csv')
val_df = pd.read_csv('data/validation.csv')
test_df = pd.read_csv('data/test.csv')

print(f"\nDataset sizes:")
print(f"Training: {len(train_df)} samples")
print(f"Validation: {len(val_df)} samples")
print(f"Test: {len(test_df)} samples")

print("\nTraining set distribution:")
for label, emotion in emotion_map.items():
    count = len(train_df[train_df['label'] == label])
    print(f"{emotion}: {count} samples")

# Prepare data
# Prepare data
X_train = train_df['text']
y_train = train_df['label']
X_val = val_df['text']
y_val = val_df['label']
X_test = test_df['text']
y_test = test_df['label']

# Text preprocessing function
def clean_text(text):
    # Handle NaN/None values
    if pd.isna(text):
        return ''
    
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Apply cleaning
print("\nCleaning text...")
X_train = X_train.apply(clean_text)
X_val = X_val.apply(clean_text)
X_test = X_test.apply(clean_text)


# TF-IDF Vectorization
print("\nVectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = vectorizer.fit_transform(X_train).toarray()
X_val_tfidf = vectorizer.transform(X_val).toarray()
X_test_tfidf = vectorizer.transform(X_test).toarray()

print(f"Feature vector size: {X_train_tfidf.shape[1]}")

# Build ANN Model for 6 emotions
print("\nBuilding ANN model...")
model = Sequential([
    Dense(256, activation='relu', input_shape=(5000,)),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(6, activation='softmax')  # 6 emotions
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("\nModel Architecture:")
model.summary()

# Train
print("\nTraining model...")
history = model.fit(X_train_tfidf, y_train,
                    epochs=20,
                    batch_size=64,
                    validation_data=(X_val_tfidf, y_val),
                    verbose=1)

# Save model and vectorizer
print("\nSaving model...")
model.save('models/emotion_model.h5')
pickle.dump(vectorizer, open('models/vectorizer.pkl', 'wb'))
print("✓ Model saved to models/emotion_model.h5")

# Evaluate on test set
print("\n=== Test Set Evaluation ===")
test_loss, test_acc = model.evaluate(X_test_tfidf, y_test)
print(f"Test Accuracy: {test_acc*100:.2f}%")

# Predictions
y_pred = np.argmax(model.predict(X_test_tfidf), axis=1)

# Classification Report
emotion_names = list(emotion_map.values())
report = classification_report(y_test, y_pred, target_names=emotion_names)
print("\n=== Classification Report ===")
print(report)

# Save classification report
with open('results/classification_report.txt', 'w') as f:
    f.write(f"Test Accuracy: {test_acc*100:.2f}%\n\n")
    f.write(f"Emotion Distribution:\n")
    for label, emotion in emotion_map.items():
        count = len(train_df[train_df['label'] == label])
        f.write(f"{emotion}: {count} samples\n")
    f.write(f"\n{report}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=emotion_names, yticklabels=emotion_names)
plt.title('Confusion Matrix - 6 Emotion Detection', fontsize=14, fontweight='bold')
plt.ylabel('True Emotion', fontsize=12)
plt.xlabel('Predicted Emotion', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Confusion matrix saved to results/confusion_matrix.png")

# Plot training history
plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
plt.title('Model Accuracy (6 Emotions)', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation', linewidth=2)
plt.title('Model Loss', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
print("✓ Training history saved to results/training_history.png")

print("\n=== Training Complete! ===")
print(f"Final Test Accuracy: {test_acc*100:.2f}%")
