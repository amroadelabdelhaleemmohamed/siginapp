from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import tensorflow as tf
import json
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# --- Load Data and Model ---
class_names_path = 'arsl_class_names.json'
try:
    with open(class_names_path, 'r', encoding='utf-8') as f:
        class_names = json.load(f)
except Exception as e:
    print(f"Error loading {class_names_path}: {e}")
    class_names = []

use_tflite = False
try:
    model = tf.keras.models.load_model('arsl_model.keras')
    print("Keras model loaded successfully.")
    input_shape = (model.input_shape[1], model.input_shape[2])
except Exception as e:
    print(f"Fallback to TFLite: {e}")
    try:
        interpreter = tf.lite.Interpreter(model_path='arsl_model.tflite')
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        use_tflite = True
        input_shape = (input_details[0]['shape'][1], input_details[0]['shape'][2])
        print("TFLite model loaded successfully.")
    except Exception as e2:
        print(f"Failed to load any model: {e2}")

def preprocess_frame(frame, target_size=(64, 64)):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized_frame = cv2.resize(gray_frame, target_size)
    normalized_frame = resized_frame / 255.0
    return np.expand_dims(np.expand_dims(normalized_frame, axis=-1), axis=0).astype(np.float32)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided in the request. Please provide a file with key "image".'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # Read image from request
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
             return jsonify({'error': 'Invalid image format.'}), 400

        # Preprocess the frame
        input_data = preprocess_frame(frame, target_size=input_shape)

        # Inference
        if use_tflite:
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])[0]
        else:
            prediction = model.predict(input_data, verbose=0)[0]

        predicted_class_index = int(np.argmax(prediction))
        confidence = float(prediction[predicted_class_index])
        
        predicted_class_name = class_names[predicted_class_index] if len(class_names) > predicted_class_index else "Unknown"

        return jsonify({
            'predicted_class': predicted_class_name,
            'confidence': confidence
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({'status': 'running', 'model': 'TFLite' if use_tflite else 'Keras'}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
