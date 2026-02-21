import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

# Upload folder
app.config['UPLOAD_FOLDER'] = 'static/uploads'

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Load trained model
model = load_model("mobilenetv2_final.keras")

IMG_SIZE = 224

# 38 PlantVillage Classes
class_names = [
    "Apple - Apple Scab",
    "Apple - Black Rot",
    "Apple - Cedar Apple Rust",
    "Apple - Healthy",
    "Blueberry - Healthy",
    "Cherry - Powdery Mildew",
    "Cherry - Healthy",
    "Corn - Cercospora Leaf Spot",
    "Corn - Common Rust",
    "Corn - Northern Leaf Blight",
    "Corn - Healthy",
    "Grape - Black Rot",
    "Grape - Esca (Black Measles)",
    "Grape - Leaf Blight",
    "Grape - Healthy",
    "Orange - Haunglongbing (Citrus Greening)",
    "Peach - Bacterial Spot",
    "Peach - Healthy",
    "Pepper Bell - Bacterial Spot",
    "Pepper Bell - Healthy",
    "Potato - Early Blight",
    "Potato - Late Blight",
    "Potato - Healthy",
    "Raspberry - Healthy",
    "Soybean - Healthy",
    "Squash - Powdery Mildew",
    "Strawberry - Leaf Scorch",
    "Strawberry - Healthy",
    "Tomato - Bacterial Spot",
    "Tomato - Early Blight",
    "Tomato - Late Blight",
    "Tomato - Leaf Mold",
    "Tomato - Septoria Leaf Spot",
    "Tomato - Spider Mites",
    "Tomato - Target Spot",
    "Tomato - Yellow Leaf Curl Virus",
    "Tomato - Mosaic Virus",
    "Tomato - Healthy"
]

# Disease precautions dictionary
disease_solutions = {
    "Pepper Bell - Bacterial Spot": [
        "Remove infected leaves immediately.",
        "Avoid overhead watering.",
        "Use copper-based fungicide.",
        "Ensure proper air circulation."
    ],
    "Tomato - Early Blight": [
        "Remove affected leaves.",
        "Apply appropriate fungicide.",
        "Rotate crops yearly.",
        "Avoid excess moisture."
    ],
    "Potato - Late Blight": [
        "Remove infected plants.",
        "Use certified disease-free seeds.",
        "Apply fungicide regularly.",
        "Avoid water stagnation."
    ]
}

def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    return predicted_class, confidence


@app.route('/')
def home():
    return render_template("home.html")


@app.route('/upload')
def upload():
    return render_template("upload.html")


@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No file selected"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    pred_class, confidence = predict_disease(filepath)

    if pred_class < len(class_names):
        prediction = class_names[pred_class]
    else:
        prediction = "Unknown Disease"

    confidence_percent = round(confidence * 100, 2)

    # Background logic
    if "healthy" in prediction.lower():
        bg_class = "healthy-bg"
        message = "🌿 Your plant looks healthy! Keep providing proper sunlight, water, and nutrients."
        precautions = []
    else:
        if confidence_percent < 50:
            bg_class = "low-disease-bg"
        else:
            bg_class = "high-disease-bg"

        message = "⚠️ Disease detected! Please follow the precautions below:"
        precautions = disease_solutions.get(
            prediction,
            [
                "Remove affected leaves.",
                "Avoid overwatering.",
                "Maintain proper plant spacing.",
                "Consult an agricultural expert if condition worsens."
            ]
        )

    return render_template(
        "result.html",
        prediction=prediction,
        confidence=confidence_percent,
        image_path="uploads/" + file.filename,
        bg_class=bg_class,
        message=message,
        precautions=precautions
    )


if __name__ == '__main__':
    app.run(debug=True)