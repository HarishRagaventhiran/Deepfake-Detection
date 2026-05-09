import os
import numpy as np
import cv2
import sqlite3
import webbrowser
import threading
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

# 🔹 Load trained model
model = load_model("model/deepfake_model.h5")

IMG_SIZE = 224

# 🔹 Create uploads folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# 🔹 Database insert function
def insert_data(filename, prediction, confidence):
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            prediction TEXT,
            confidence REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute(
        "INSERT INTO results (filename, prediction, confidence) VALUES (?, ?, ?)",
        (filename, prediction, confidence)
    )

    conn.commit()
    conn.close()


# 🔹 Home page
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # 🔹 Preprocess image
            image = cv2.imread(filepath)
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            image = np.array(image) / 255.0
            image = np.expand_dims(image, axis=0)

            # 🔹 Prediction
            pred = model.predict(image)[0][0]

            print("Prediction value:", pred)  # DEBUG

            # ✅ FIXED LOGIC
            if pred > 0.5:
                result = "Fake"
                confidence = float(pred)
            else:
                result = "Real"
                confidence = float(1 - pred)

            # 🔹 Save to DB
            insert_data(file.filename, result, confidence)

            return render_template(
                "index.html",
                result=result,
                confidence=round(confidence, 3),
                filename=file.filename
            )

    return render_template("index.html")


# 🔹 History page
@app.route("/history")
def history():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM results ORDER BY created_at DESC")
    data = cursor.fetchall()

    conn.close()

    return render_template("history.html", data=data)


# 🔹 Auto open browser
def open_browser():
    webbrowser.open("http://127.0.0.1:5000/")


# 🔹 Run app
if __name__ == "__main__":
    threading.Timer(1, open_browser).start()
    app.run(debug=True)