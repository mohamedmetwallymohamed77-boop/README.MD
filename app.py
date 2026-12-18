import os
import numpy as np
from flask import Flask, render_template, request
from PIL import Image
import tensorflow as tf

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "digit_cnn.keras")
model = None

def load_model():
    global model
    if model is None and os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
    return model

def preprocess_image(file):
    image = Image.open(file).convert("L")
    # MNIST digits are white strokes on a black background.
    arr = np.array(image)
    if arr.mean() > 127:
        arr = 255 - arr
    image = Image.fromarray(arr).resize((28, 28))
    arr = np.array(image).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error = None
    if request.method == "POST":
        uploaded = request.files.get("image")
        if not uploaded or uploaded.filename == "":
            error = "من فضلك اختر صورة أولاً."
        elif not uploaded.filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            error = "صيغة الصورة يجب أن تكون PNG أو JPG أو BMP."
        else:
            try:
                loaded = load_model()
                if loaded is None:
                    error = "ملف الموديل غير موجود. شغّل train_model.py أولاً."
                else:
                    x = preprocess_image(uploaded)
                    probs = loaded.predict(x, verbose=0)[0]
                    prediction = int(np.argmax(probs))
                    confidence = round(float(np.max(probs)) * 100, 2)
            except Exception as exc:
                error = "تعذر تحليل الصورة. جرّب صورة أوضح لرقم واحد."
                app.logger.exception(exc)
    return render_template("index.html", prediction=prediction,
                           confidence=confidence, error=error)

if __name__ == "__main__":
    app.run(debug=True)
