from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import tensorflow as tf
import json

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from frontend

# Load Arabic class names
try:
    with open('arsl_class_names.json', 'r', encoding='utf-8') as f:
        class_names = json.load(f)
except Exception as e:
    print(f"Error loading class names: {e}")
    class_names = []

# Load model (prefer Keras, fallback to TFLite)
use_tflite = False
try:
    model = tf.keras.models.load_model('arsl_model.keras')
    print("Keras model loaded successfully.")
    input_shape = (model.input_shape[1], model.input_shape[2])
    use_tflite = False
except Exception as e:
    print(f"Fallback to TFLite: {e}")
    interpreter = tf.lite.Interpreter(model_path='arsl_model.tflite')
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    use_tflite = True
    input_shape = (input_details[0]['shape'][1], input_details[0]['shape'][2])
    print("TFLite model loaded successfully.")

def preprocess_frame(frame, target_size=(64, 64)):
    # Convert to grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Resize
    resized_frame = cv2.resize(gray_frame, target_size)
    # Normalize
    normalized_frame = resized_frame / 255.0
    # Add channel and batch dimensions: (1, 64, 64, 1)
    return np.expand_dims(np.expand_dims(normalized_frame, axis=-1), axis=0).astype(np.float32)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided. Use the "image" key in your multipart/form-data.'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # Read the file directly from memory
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
             return jsonify({'error': 'Invalid image format.'}), 400

        # Preprocess the frame using the model's required input shape
        input_data = preprocess_frame(frame, target_size=input_shape)

        # Run Inference
        if use_tflite:
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])[0]
        else:
            prediction = model.predict(input_data, verbose=0)[0]

        # Extract the highest confidence result
        predicted_class_index = int(np.argmax(prediction))
        confidence = float(prediction[predicted_class_index])
        
        predicted_class_name = class_names[predicted_class_index] if predicted_class_index < len(class_names) else "Unknown"

        # Return JSON response
        return jsonify({
            'predicted_class': predicted_class_name,
            'confidence': confidence
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'API is running', 
        'model_type': 'TFLite' if use_tflite else 'Keras'
    }), 200

if __name__ == '__main__':
    from waitress import serve
    print("Starting production server on http://0.0.0.0:5000/predict")
    serve(app, host='127.0.0.1', port=58538)
