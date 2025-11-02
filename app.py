from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from FER import FER
from PIL import Image
import base64
import sqlite3
import os
from tensorflow import keras
import io

app = Flask(__name__)
detector = FER()
model_path = 'emotion_model.h5'
use_custom_model = os.path.exists(model_path)
if use_custom_model:
    model = keras.models.load_model(model_path)

# Emotions list (for both fer and custom)
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Database setup
DB_PATH = 'emotions.db'
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''CREATE TABLE IF NOT EXISTS logs 
                  (name TEXT, image_base64 TEXT, emotion TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
conn.commit()

def predict_emotion(image):
    if use_custom_model:
        # Custom model prediction (expects grayscale 48x48)
        img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        img = cv2.resize(img, (48, 48)) / 255.0
        img = np.expand_dims(img, axis=(0, -1))
        pred = model.predict(img)
        emotion_idx = np.argmax(pred)
        return EMOTIONS[emotion_idx]
    else:
        # Fallback to fer
        result = detector.top_emotion(image)
        return result if result else 'neutral'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    name = request.form.get('name', 'Anonymous')
    image_file = request.files.get('image')
    if image_file:
        # Image upload
        image = Image.open(image_file)
        emotion = predict_emotion(image)
        img_base64 = base64.b64encode(image_file.read()).decode()
    else:
        # Live capture (simulate with uploaded frame, but in prod use JS)
        # For simplicity, assume image sent as base64 from JS
        img_base64 = request.form.get('image_base64')
        if img_base64:
            image = Image.open(io.BytesIO(base64.b64decode(img_base64)))
            emotion = predict_emotion(image)
        else:
            return jsonify({'error': 'No image provided'}), 400
    
    # Log to DB
    cursor.execute("INSERT INTO logs (name, image_base64, emotion) VALUES (?, ?, ?)", 
                   (name, img_base64, emotion))
    conn.commit()
    
    return jsonify({'emotion': emotion})

@app.route('/live')
def live():
    return render_template('index.html')  # Reuse template with JS for webcam

if __name__ == '__main__':
    app.run(debug=True)