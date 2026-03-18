# Emotion Detection from Text using ANN

A deep learning project that classifies text into 6 emotions (Sadness, Joy, Love, Anger, Fear, Surprise) using Artificial Neural Networks and TF-IDF vectorization.

## 📋 Project Overview

This project implements a text-based emotion detection system using:
- **TF-IDF** for feature extraction
- **Artificial Neural Network (ANN)** for classification
- **6 emotion categories**: Sadness, Joy, Love, Anger, Fear, Surprise
- **Streamlit** web interface for real-time predictions

## 📊 Dataset

- **Training samples**: 16,000
- **Validation samples**: ~2,000
- **Test samples**: ~2,000

### Emotion Distribution (Training Set)
| Emotion  | Samples | Percentage |
|----------|---------|------------|
| Joy      | 5,362   | 33.5%      |
| Sadness  | 4,666   | 29.2%      |
| Anger    | 2,159   | 13.5%      |
| Fear     | 1,937   | 12.1%      |
| Love     | 1,304   | 8.2%       |
| Surprise | 572     | 3.6%       |

## 🛠️ Technology Stack

- **Python 3.8+**
- **TensorFlow/Keras** - Deep learning framework
- **Scikit-learn** - TF-IDF vectorization and metrics
- **Pandas & NumPy** - Data processing
- **Matplotlib & Seaborn** - Visualization
- **Streamlit** - Web interface

## 📁 Project Structure

emotion-detection-project/
│
├── data/
│ ├── training.csv # Training dataset
│ ├── validation.csv # Validation dataset
│ └── test.csv # Test dataset
│
├── models/
│ ├── emotion_model.h5 # Trained ANN model
│ └── vectorizer.pkl # TF-IDF vectorizer
│
├── results/
│ ├── confusion_matrix.png # Model evaluation
│ ├── training_history.png # Training curves
│ └── classification_report.txt # Detailed metrics
│
├── src/
│ ├── train_model.py # Model training script
│ └── predict.py # Prediction utility
│
├── app/
│ └── app.py # Streamlit web interface
│
├── requirements.txt # Python dependencies
└── README.md # Project documentation

text

## 🚀 Installation

1. **Clone the repository**
git clone <your-repo-url>
cd emotion-detection-project

text

2. **Create virtual environment** (recommended)
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate

text

3. **Install dependencies**
pip install -r requirements.txt

text

## 📦 Requirements

pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
tensorflow==2.15.0
matplotlib==3.7.2
seaborn==0.12.2
streamlit==1.28.0

text

## 💻 Usage

### 1. Train the Model

python src/train_model.py

text

This will:
- Load and preprocess the datasets
- Extract TF-IDF features
- Train the ANN model
- Save the model and vectorizer
- Generate evaluation plots

**Training time**: ~5-10 minutes on CPU

### 2. Test Predictions

python src/predict.py

text

Test the model with sample sentences for all 6 emotions.

### 3. Run Web Interface

streamlit run app/app.py

text

Open your browser at `http://localhost:8501` to use the interactive emotion detector.

## 🧠 Model Architecture

Input Layer: 5000 features (TF-IDF vectors)
↓
Hidden Layer 1: 256 neurons + ReLU + Dropout(0.4)
↓
Hidden Layer 2: 128 neurons + ReLU + Dropout(0.3)
↓
Hidden Layer 3: 64 neurons + ReLU + Dropout(0.3)
↓
Output Layer: 6 neurons + Softmax (6 emotions)

text

**Training Configuration**:
- Optimizer: Adam
- Loss: Sparse Categorical Cross-entropy
- Batch Size: 64
- Epochs: 20
- Validation Split: Using separate validation set

## 📈 Model Performance

### Expected Results
- **Test Accuracy**: ~85-90%
- **Training Time**: 5-10 minutes
- **Inference Time**: <100ms per prediction

### Metrics
- Precision, Recall, F1-Score for each emotion
- Confusion matrix visualization
- Training/validation accuracy curves

## 🎯 Features

✅ Text preprocessing and cleaning  
✅ TF-IDF feature extraction (5000 features, bigrams)  
✅ Multi-layer neural network with dropout regularization  
✅ 6-emotion classification  
✅ Real-time web interface  
✅ Comprehensive evaluation metrics  
✅ Visualization of results  

## 📝 Example Predictions

Input: "I am so happy today! Everything is going great!"
Output: Joy 😊 (Confidence: 92.3%)

Input: "I feel terrible and sad about what happened."
Output: Sadness 😢 (Confidence: 88.7%)

Input: "I love you so much! You mean everything to me!"
Output: Love 💕 (Confidence: 85.4%)

text

## 🔧 Customization

### Adjust Model Architecture
Edit `src/train_model.py`:
model = Sequential([
Dense(256, activation='relu', input_shape=(5000,)),
# Add/remove layers here
])

text

### Change TF-IDF Parameters
vectorizer = TfidfVectorizer(
max_features=5000, # Number of features
ngram_range=(1,2) # Unigrams and bigrams
)

text

## 📊 Results Visualization

After training, check the `results/` folder for:
1. **confusion_matrix.png** - Shows prediction accuracy per emotion
2. **training_history.png** - Training/validation curves
3. **classification_report.txt** - Detailed metrics

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Add text preprocessing (stemming, lemmatization)
- Experiment with LSTM/GRU architectures
- Add more emotion categories
- Improve handling of imbalanced classes
- Add multilingual support

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

**[Your Name]**  
Computer Science Student  
[Your University]

**Project Date**: November 2025  
**Course**: [Your Course Name]  
**Marks**: 20-mark Course Activity

## 🙏 Acknowledgments

- Dataset: Emotion Detection Dataset (Kaggle)
- Framework: TensorFlow/Keras
- UI: Streamlit

## 📧 Contact

For questions or feedback:
- Email: [your.email@example.com]
- GitHub: [your-github-username]
- LinkedIn: [your-linkedin-profile]

---

**⭐ If you find this project helpful, please give it a star!**python src/train_model.py