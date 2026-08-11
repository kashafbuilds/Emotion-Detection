# emotion_detector.py
import customtkinter as ctk
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
import re
import random
import os
import warnings
warnings.filterwarnings('ignore')

# ====== Load Your Emotion Dataset ======
try:
    # Load your dataset
    emotions_data = pd.read_csv("emotions_dataset.csv")
    print("Loaded emotion data from CSV")
    print(f"Dataset shape: {emotions_data.shape}")
    print(f"Columns: {list(emotions_data.columns)}")
    
    # Clean the data
    emotions_data = emotions_data.dropna(subset=['Emotion', 'Text'])
    emotions_data = emotions_data[emotions_data['Text'].str.len() > 2]
    
    print(f"Data after cleaning: {emotions_data.shape}")
    print(f"Emotion distribution:")
    print(emotions_data['Emotion'].value_counts())
    
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# ====== Prepare Machine Learning Model ======
print("Preparing machine learning model...")

# Encode emotions
le = LabelEncoder()
emotions_encoded = le.fit_transform(emotions_data['Emotion'])

print(f"Unique emotions: {le.classes_}")
print(f"Number of samples: {len(emotions_data)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    emotions_data['Text'], 
    emotions_encoded, 
    test_size=0.2, 
    random_state=42, 
    stratify=emotions_encoded
)

# Create a pipeline with TF-IDF and Random Forest
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Train model
print("Training model...")
pipeline.fit(X_train, y_train)

# Calculate accuracy
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model trained with accuracy: {accuracy:.4f}")

# ====== Text Preprocessing and Feature Extraction ======
def extract_text_features(text):
    """Extract linguistic features from text"""
    text = str(text)
    
    # Basic features
    text_length = len(text)
    word_count = len(text.split())
    char_count = len(text.replace(" ", ""))
    
    # Sentiment indicators
    positive_words = sum(1 for word in [
        'happy', 'joy', 'good', 'great', 'love', 'wonderful', 'excellent', 
        'amazing', 'fantastic', 'nice', 'beautiful', 'perfect', 'awesome',
        'brilliant', 'favorite', 'enjoy', 'pleased', 'delighted', 'ecstatic'
    ] if word in text.lower())
    
    negative_words = sum(1 for word in [
        'sad', 'bad', 'hate', 'terrible', 'awful', 'angry', 'horrible', 
        'disappointed', 'pain', 'fear', 'scared', 'anxious', 'worried',
        'hate', 'dislike', 'upset', 'frustrated', 'annoyed', 'mad'
    ] if word in text.lower())
    
    # Punctuation and formatting
    question_marks = text.count('?')
    exclamation_marks = text.count('!')
    capital_ratio = sum(1 for char in text if char.isupper()) / max(1, len(text))
    avg_word_length = char_count / max(1, word_count)
    
    # Emotional content indicators
    emotional_words = positive_words + negative_words
    emotion_density = emotional_words / max(1, word_count)
    
    # Twitter/chat specific features
    hashtags = text.count('#')
    mentions = text.count('@')
    uppercase_words = sum(1 for word in text.split() if word.isupper() and len(word) > 1)
    
    features = {
        'text_length': text_length,
        'word_count': word_count,
        'char_count': char_count,
        'positive_words': positive_words,
        'negative_words': negative_words,
        'question_marks': question_marks,
        'exclamation_marks': exclamation_marks,
        'capital_ratio': round(capital_ratio, 4),
        'avg_word_length': round(avg_word_length, 2),
        'emotional_words': emotional_words,
        'emotion_density': round(emotion_density, 4),
        'hashtags': hashtags,
        'mentions': mentions,
        'uppercase_words': uppercase_words
    }
    
    return features

# ====== Emotion Detection Function ======
def detect_emotion_from_text(text):
    """Detect emotion from text using the trained model"""
    if len(text.strip()) < 3:
        return "neutral", 0.0, {}
    
    try:
        # Get prediction from model
        prediction = pipeline.predict([text])[0]
        probabilities = pipeline.predict_proba([text])[0]
        confidence = np.max(probabilities)
        emotion = le.inverse_transform([prediction])[0]
        
        # Extract features for display
        features = extract_text_features(text)
        
        return emotion, confidence, features
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return "neutral", 0.0, {}

# ====== Save New Data Function ======
def save_new_data(text, actual_emotion):
    """Save new text with verified emotion to the dataset"""
    global emotions_data
    
    # Create new row
    new_id = emotions_data['Emotion'].index.max() + 1 if not emotions_data.empty else 1
    new_row = pd.DataFrame({
        'Emotion': [actual_emotion],
        'Text': [text]
    })
    
    # Append to existing data
    emotions_data = pd.concat([emotions_data, new_row], ignore_index=True)
    
    # Save to CSV
    emotions_data.to_csv("emotions_dataset.csv", index=False)
    
    print(f"Added new sample: '{text}' -> {actual_emotion}")
    print(f"Dataset now has {len(emotions_data)} samples")
    
    # Retrain model with new data
    retrain_model()

def retrain_model():
    """Retrain the model with updated dataset"""
    global pipeline, le, emotions_data, accuracy
    
    print("Retraining model with updated dataset...")
    
    # Re-encode emotions
    emotions_encoded = le.fit_transform(emotions_data['Emotion'])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        emotions_data['Text'], 
        emotions_encoded, 
        test_size=0.2, 
        random_state=42, 
        stratify=emotions_encoded
    )
    
    # Retrain model
    pipeline.fit(X_train, y_train)
    
    # Calculate new accuracy
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model retrained with accuracy: {accuracy:.4f}")
    
    # Update model info label
    model_info.configure(text=f"Model Accuracy: {accuracy:.2%} | Samples: {len(emotions_data):,} | Emotions: {len(le.classes_)}")

# ====== GUI Functions ======
def analyze_emotion():
    """Analyze the emotion of the entered text"""
    text = text_input.get("1.0", ctk.END).strip()
    if not text or len(text) < 3:
        emotion_result.configure(text="Please enter some text to analyze (at least 3 characters)")
        confidence_label.configure(text="")
        text_preview.configure(text="")
        features_box.delete("1.0", ctk.END)
        verification_status.configure(text="")
        return
    
    emotion, confidence, features = detect_emotion_from_text(text)
    
    # Color coding based on emotion
    emotion_colors = {
        'joy': '🟢', 'happy': '🟢', 'excited': '🟢',
        'sadness': '🔵', 'sad': '🔵', 
        'anger': '🔴', 'angry': '🔴',
        'fear': '🟣', 'fearful': '🟣', 'scared': '🟣',
        'surprise': '🟡', 'surprised': '🟡',
        'neutral': '⚪', 'love': '❤️'
    }
    emotion_icon = emotion_colors.get(emotion, '⚪')
    
    # Update the labels
    emotion_result.configure(text=f"{emotion_icon} Detected Emotion: {emotion.upper()}")
    confidence_label.configure(text=f"📊 Confidence: {confidence:.2%}")
    text_preview.configure(text=f'📝 Analyzed Text: "{text}"')
    
    # Auto-select the detected emotion in verification
    if emotion in emotion_buttons:
        set_emotion(emotion)
    
    # Reset verification status
    verification_status.configure(text="")
    
    # Update features box
    features_box.delete("1.0", ctk.END)
    
    # Group features for better display
    basic_features = ['text_length', 'word_count', 'char_count', 'avg_word_length']
    sentiment_features = ['positive_words', 'negative_words', 'emotional_words', 'emotion_density']
    style_features = ['question_marks', 'exclamation_marks', 'capital_ratio', 'hashtags', 'mentions', 'uppercase_words']
    
    features_box.insert(ctk.END, "Basic Statistics:\n")
    for feature in basic_features:
        if feature in features:
            features_box.insert(ctk.END, f"  • {feature.replace('_', ' ').title()}: {features[feature]}\n")
    
    features_box.insert(ctk.END, "\nSentiment Indicators:\n")
    for feature in sentiment_features:
        if feature in features:
            features_box.insert(ctk.END, f"  • {feature.replace('_', ' ').title()}: {features[feature]}\n")
    
    features_box.insert(ctk.END, "\nWriting Style:\n")
    for feature in style_features:
        if feature in features:
            features_box.insert(ctk.END, f"  • {feature.replace('_', ' ').title()}: {features[feature]}\n")

def use_sample_text():
    """Use a random sample text"""
    sample = random.choice(sample_texts)
    text_input.delete("1.0", ctk.END)
    text_input.insert("1.0", sample)
    analyze_emotion()

def use_dataset_sample():
    """Use a random sample from the dataset"""
    sample = emotions_data.sample(1).iloc[0]
    text_input.delete("1.0", ctk.END)
    text_input.insert("1.0", sample['Text'])
    analyze_emotion()

def set_emotion(emotion):
    """Set the selected emotion for verification"""
    global current_emotion
    current_emotion = emotion
    # Update button appearances
    for btn_emotion, btn in emotion_buttons.items():
        if btn_emotion == emotion:
            btn.configure(fg_color="#2AA876")  # Green for selected
        else:
            btn.configure(fg_color="#1F6AA5")  # Blue for unselected

def save_verified_data():
    """Save the verified emotion data"""
    global current_emotion
    text = text_input.get("1.0", ctk.END).strip()
    if not text or len(text) < 3:
        verification_status.configure(text="❌ Please enter some text first", text_color="#FF6B6B")
        return
    if not current_emotion:
        verification_status.configure(text="❌ Please select an emotion first", text_color="#FF6B6B")
        return
    
    save_new_data(text, current_emotion)
    # Show confirmation
    verification_status.configure(text=f"✓ Saved as: {current_emotion.title()}", text_color="#2AA876")

# ====== Sample Texts for Demo ======
sample_texts = [
    "I am so happy today! Everything is wonderful!",
    "I feel really sad and disappointed about what happened.",
    "This makes me so angry! I can't believe it!",
    "I'm scared about what might happen next...",
    "Wow! I can't believe my eyes! This is amazing!",
    "The weather is nice today. Everything seems normal.",
    "I'm so excited for the party! It's going to be great!",
    "This is terrible, I hate everything about this situation.",
    "I'm feeling anxious and worried about the future.",
    "That's incredible! I'm thrilled with the results!"
]

# ====== GUI Setup ======
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("😊 Emotion Detection System")
app.geometry("850x750")

# Title
title_label = ctk.CTkLabel(app, text="😊 Emotion Detection System", 
                          font=("Arial Rounded MT Bold", 24))
title_label.pack(pady=20)

# Model info label
model_info = ctk.CTkLabel(app, 
                         text=f"Model Accuracy: {accuracy:.2%} | Samples: {len(emotions_data):,} | Emotions: {len(le.classes_)}", 
                         font=("Arial", 14))
model_info.pack(pady=5)

# Input frame
input_frame = ctk.CTkFrame(app)
input_frame.pack(pady=15, padx=20, fill="x")

input_label = ctk.CTkLabel(input_frame, text="Enter your text:", font=("Arial", 16))
input_label.pack(pady=8)

text_input = ctk.CTkTextbox(input_frame, width=800, height=100, font=("Arial", 13))
text_input.pack(pady=12, padx=15)
text_input.insert("1.0", "I feel really happy about this wonderful news!")

# Analyze button frame (RIGHT BELOW INPUT)
analyze_button_frame = ctk.CTkFrame(input_frame)
analyze_button_frame.pack(pady=10)

analyze_btn = ctk.CTkButton(analyze_button_frame, text="Analyze Emotion 🔍", 
                           command=analyze_emotion, width=200, height=45,
                           font=("Arial", 14, "bold"))
analyze_btn.pack(pady=5)

# Quick sample buttons
quick_samples_frame = ctk.CTkFrame(input_frame)
quick_samples_frame.pack(pady=10)

samples_label = ctk.CTkLabel(quick_samples_frame, text="Quick Samples:", font=("Arial", 12))
samples_label.pack(pady=5)

samples_btn_frame = ctk.CTkFrame(quick_samples_frame)
samples_btn_frame.pack(pady=5)

sample_btn = ctk.CTkButton(samples_btn_frame, text="Random Sample 🎲", 
                          command=use_sample_text, width=150, height=35)
sample_btn.grid(row=0, column=0, padx=5)

dataset_btn = ctk.CTkButton(samples_btn_frame, text="Dataset Sample 📚", 
                           command=use_dataset_sample, width=150, height=35)
dataset_btn.grid(row=0, column=1, padx=5)

# Output frame
output_frame = ctk.CTkFrame(app)
output_frame.pack(pady=15, padx=20, fill="both", expand=True)

# Emotion result label
emotion_result = ctk.CTkLabel(output_frame, text="", font=("Arial", 18, "bold"))
emotion_result.pack(pady=10)

# Confidence label
confidence_label = ctk.CTkLabel(output_frame, text="", font=("Arial", 14))
confidence_label.pack(pady=5)

# Text preview label
text_preview = ctk.CTkLabel(output_frame, text="", font=("Arial", 12), wraplength=750)
text_preview.pack(pady=10)

# Verification frame
verification_frame = ctk.CTkFrame(output_frame)
verification_frame.pack(pady=10, fill="x", padx=20)

verification_label = ctk.CTkLabel(verification_frame, text="Verify/Correct Emotion:", font=("Arial", 14, "bold"))
verification_label.pack(pady=5)

# Emotion selection buttons
emotion_buttons_frame = ctk.CTkFrame(verification_frame)
emotion_buttons_frame.pack(pady=10)

# Create buttons for each emotion
emotion_buttons = {}
current_emotion = ""

# Create buttons for available emotions
for i, emotion in enumerate(le.classes_):
    btn = ctk.CTkButton(emotion_buttons_frame, text=emotion.title(), 
                       command=lambda e=emotion: set_emotion(e),
                       width=100, height=35)
    btn.grid(row=i//4, column=i%4, padx=5, pady=5)
    emotion_buttons[emotion] = btn

# Save button
save_btn = ctk.CTkButton(verification_frame, text="Save Verified Emotion 💾", 
                        command=save_verified_data, width=200, height=40,
                        fg_color="#2AA876", hover_color="#228B69")
save_btn.pack(pady=10)

verification_status = ctk.CTkLabel(verification_frame, text="", font=("Arial", 12))
verification_status.pack(pady=5)

# Features output box
features_label = ctk.CTkLabel(output_frame, text="Extracted Features:", font=("Arial", 14, "bold"))
features_label.pack(pady=(20, 5))

features_box = ctk.CTkTextbox(output_frame, width=800, height=150, font=("Consolas", 11))
features_box.pack(pady=10, padx=15, fill="both", expand=True)

# Exit button at bottom
exit_frame = ctk.CTkFrame(app)
exit_frame.pack(pady=10)

exit_btn = ctk.CTkButton(exit_frame, text="Exit ❌", 
                        command=app.destroy, width=120, height=40)
exit_btn.pack(pady=5)

# Show initial analysis
analyze_emotion()

app.mainloop()