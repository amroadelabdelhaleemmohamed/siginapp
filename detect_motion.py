import cv2
import numpy as np
import tensorflow as tf
import json
# المكتبات المطلوبة للعربية
from PIL import Image, ImageFont, ImageDraw
from arabic_reshaper import reshape
from bidi.algorithm import get_display

# --- دالة مساعدة سريعة لرسم النص العربي ---
def draw_arabic_text(img, text, position, font_path="arial.ttf", font_size=35):
    reshaped_text = reshape(text)
    bidi_text = get_display(reshaped_text)
    
    # تحويل الإطار إلى PIL للرسم عليه
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default()
        
    draw.text(position, bidi_text, font=font, fill=(0, 255, 0))
    # العودة لصيغة OpenCV (BGR)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# --- تحميل البيانات والموديل ---
with open('arsl_class_names.json', 'r', encoding='utf-8') as f:
    class_names = json.load(f)

try:
    model = tf.keras.models.load_model('arsl_model.keras')
    print("Keras model loaded successfully.")
    use_tflite = False
except Exception as e:
    print(f"Fallback to TFLite: {e}")
    interpreter = tf.lite.Interpreter(model_path='arsl_model.tflite')
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    use_tflite = True

# --- إعدادات الكاميرا ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

def preprocess_frame(frame, target_size=(64, 64)):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized_frame = cv2.resize(gray_frame, target_size)
    normalized_frame = resized_frame / 255.0
    return np.expand_dims(np.expand_dims(normalized_frame, axis=-1), axis=0).astype(np.float32)

# تحديد أبعاد المدخلات
if use_tflite:
    input_shape = (input_details[0]['shape'][1], input_details[0]['shape'][2])
else:
    input_shape = (model.input_shape[1], model.input_shape[2])

print("Starting video stream... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # المعالجة والتوقع
    input_data = preprocess_frame(frame, target_size=input_shape)
    
    if use_tflite:
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])[0]
    else:
        prediction = model.predict(input_data, verbose=0)[0]

    predicted_class_index = np.argmax(prediction)
    confidence = prediction[predicted_class_index]
    predicted_class_name = class_names[predicted_class_index]

    # --- عرض النتائج بالعربية ---
    # نضع شرط: إذا كانت الثقة أكبر من 50% يعرض النص لتحسين "الحساسية" الظاهرية
    if confidence > 0.5:
        display_text = f"الإشارة: {predicted_class_name} ({confidence*100:.1f}%)"
        frame = draw_arabic_text(frame, display_text, (20, 40))
    else:
        cv2.putText(frame, "Searching...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow('ArASL Real-Time Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()