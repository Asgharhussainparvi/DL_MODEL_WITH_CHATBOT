from flask import Flask, render_template, request, jsonify
import onnxruntime as ort
from PIL import Image
import numpy as np
import requests
import io
import base64
import cv2

app = Flask(__name__)

# Class labels for face expression detection
CLASS_LABELS = [
    "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"
]

# Load ONNX model
onnx_model_path = "onnx_model.onnx"
session = ort.InferenceSession(onnx_model_path)

# Get ONNX input shape dynamically
onnx_input_shape = session.get_inputs()[0].shape
# Assuming input shape is (1, 1, H, W) or (1, C, H, W)
# Extract H and W, which are usually the last two dimensions
if len(onnx_input_shape) >= 2:
    MODEL_IMG_SIZE = (onnx_input_shape[-1], onnx_input_shape[-2]) # (W, H)
else:
    MODEL_IMG_SIZE = (48, 48) # Fallback to default if shape is unexpected
print(f"ONNX model expected input size: {MODEL_IMG_SIZE}")

# Print ONNX model output info for debugging
print('ONNX model outputs:')
for o in session.get_outputs():
    print(f'  Name: {o.name}, Shape: {o.shape}, Type: {o.type}')

# Load OpenCV Haar cascade for face detection
# Ensure the haarcascade file is present or handle the error
face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
if not cv2.CascadeClassifier(face_cascade_path).empty():
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
else:
    print(f"Error: Haar cascade file not found at {face_cascade_path}")
    face_cascade = None # Set to None to handle later

# Gemini API key and endpoint (update if needed)
GEMINI_API_KEY = "AIzaSyDyyN2MFhuSkHWsK60lxdy2wroUTjz6O5M"  # <-- Update if needed
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key=" + GEMINI_API_KEY  # <-- Update if needed

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# ... more routes will be added for processing image and chat ...

def preprocess_image(image_pil):
    # Convert to grayscale, resize to model's expected input size, normalize
    img = image_pil.convert('L').resize(MODEL_IMG_SIZE)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr[np.newaxis, np.newaxis, :, :]  # (1, 1, H, W)
    return arr

@app.route("/chat", methods=["POST"])
def chat():
    # Handle image input (upload or camera)
    image = None
    if 'cameraImage' in request.form and request.form['cameraImage']:
        image_data = request.form['cameraImage'].split(',')[1]
        image = Image.open(io.BytesIO(base64.b64decode(image_data)))
    elif 'image' in request.files and request.files['image']:
        image = Image.open(request.files['image'].stream)
    else:
        return jsonify({'error': 'No image provided'}), 400

    # Convert to OpenCV format for face detection
    image_cv = cv2.cvtColor(np.array(image.convert('RGB')), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

    if face_cascade is None:
        return jsonify({'error': 'Face detection not initialized. Haar cascade file missing.'}), 500

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(MODEL_IMG_SIZE[0], MODEL_IMG_SIZE[1]))
    if len(faces) == 0:
        # No face detected
        # Optionally, return the input image as result_image
        image_rgb = image.convert('RGB').resize((320, 240))
        draw_img = np.array(image_rgb)
        _, buffer = cv2.imencode('.png', draw_img)
        result_image_b64 = base64.b64encode(buffer).decode('utf-8')
        result_image_url = f"data:image/png;base64,{result_image_b64}"
        return jsonify({
            'expression': None,
            'result_image': result_image_url,
            'answer': None,
            'error': 'No human face detected in the image.'
        })

    # Preprocess for ONNX model (use the first detected face)
    (x, y, w, h) = faces[0]
    face_img = image.crop((x, y, x + w, y + h)).resize(MODEL_IMG_SIZE) # Resize to model expected size
    input_arr = preprocess_image(face_img)
    inputs = {session.get_inputs()[0].name: input_arr}
    outputs = session.run(None, inputs)
    print('ONNX inference outputs:', outputs)  # Debug print

    # Only class prediction
    class_probs = outputs[0][0]
    class_idx = int(np.argmax(class_probs))
    expression = CLASS_LABELS[class_idx]

    # Draw a rectangle around the detected face (optional, for user feedback)
    image_rgb = image.convert('RGB').resize((320, 240))
    draw_img = np.array(image_rgb)
    # Scale face box to resized image
    original_img_w, original_img_h = image.size
    scale_x = 320 / original_img_w
    scale_y = 240 / original_img_h
    rx, ry, rw, rh = int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)
    cv2.rectangle(draw_img, (rx, ry), (rx + rw, ry + rh), (80, 180, 255), 2)
    cv2.putText(draw_img, expression, (rx, ry - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 180, 255), 2)
    _, buffer = cv2.imencode('.png', draw_img)
    result_image_b64 = base64.b64encode(buffer).decode('utf-8')
    result_image_url = f"data:image/png;base64,{result_image_b64}"

    # Get user question
    question = request.form.get('question', '')
    prompt = f"User's facial expression: {expression}. User's question: {question}"
    gemini_payload = {
        "contents": [{"parts": [{"text": prompt}]}]
    }
    try:
        gemini_resp = requests.post(GEMINI_API_URL, json=gemini_payload, timeout=10)
        answer = ""
        if gemini_resp.ok:
            try:
                answer = gemini_resp.json()['candidates'][0]['content']['parts'][0]['text']
            except Exception:
                answer = "(No answer from Gemini)"
        else:
            answer = f"(Gemini API error: {gemini_resp.status_code}) - Please check your API key and endpoint."
    except Exception as e:
        answer = f"(Gemini API exception: {e}) - Please check your API key and endpoint."

    return jsonify({
        'expression': expression,
        'result_image': result_image_url,
        'answer': answer
    })

if __name__ == "__main__":
    app.run(debug=True) 