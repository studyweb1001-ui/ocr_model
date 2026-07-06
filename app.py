from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = load_model("ocr_model_final.keras")

with open("labels.txt", "r", encoding="utf8") as f:
    labels = [x.strip() for x in f.readlines()]


def predict_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img, (64, 64))
    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)

    idx = np.argmax(pred)
    confidence = float(np.max(pred))

    return labels[idx], confidence


@app.route("/", methods=["GET", "POST"])
def home():
    results = []

    if request.method == "POST":
        single_files = request.files.getlist("single_images")
        folder_files = request.files.getlist("folder_images")

        files = single_files + folder_files

        for file in files:
            if file.filename == "":
                continue

            filename = os.path.basename(file.filename)

            path = os.path.join(
                UPLOAD_FOLDER,
                filename
            )

            file.save(path)

            char, conf = predict_image(path)

            results.append({
                "name": file.filename,
                "char": char,
                "conf": round(conf * 100, 2)
            })

            # Xóa file sau khi nhận dạng xong
            try:
                os.remove(path)
            except:
                pass

    return render_template(
        "index.html",
        results=results
    )


if __name__ == "__main__":
    app.run(debug=True)