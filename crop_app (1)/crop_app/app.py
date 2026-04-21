
# app.py
# This is the main web server.
# Run with: python app.py

import os
from flask import Flask, render_template, request
import pickle
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "crop_app", "crop_app", "model", "crop_model.pkl")
app = Flask(__name__)

# --- Load the saved ML model once when server starts ---
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# --- Crop info dictionary (Telugu + English descriptions) ---
crop_info = {
    "rice": {
        "telugu": "వరి",
        "description": "Rice is ideal for West Godavari's delta region with high rainfall and clay soil.",
        "tips": "Best sown in June-July. Needs flooded fields. Use Samba or BPT 5204 varieties."
    },
    "maize": {
        "telugu": "మొక్కజొన్న",
        "description": "Maize grows well in well-drained sandy loam soils.",
        "tips": "Sow in June or October. Space plants 60cm apart. Needs moderate water."
    },
    "banana": {
        "telugu": "అరటి",
        "description": "Banana thrives in West Godavari's warm humid climate.",
        "tips": "Plant in Feb-March. Needs windbreaks. Use Dwarf Cavendish or Robusta varieties."
    },
    "coconut": {
        "telugu": "కొబ్బరి",
        "description": "Coconut suits coastal sandy loam soils of West Godavari.",
        "tips": "Plant at 7.5m spacing. Needs regular irrigation in summer. West Coast Tall variety is best."
    },
    "groundnut": {
        "telugu": "వేరుశెనగ",
        "description": "Groundnut does well in sandy loam soil with moderate rainfall.",
        "tips": "Sow in June-July. Gypsum application improves pod filling. Harvest in 110-120 days."
    },
    "sugarcane": {
        "telugu": "చెరకు",
        "description": "Sugarcane suits loamy soils with good irrigation.",
        "tips": "Plant in Feb-March. Needs 1500mm water. Co 86032 variety is recommended."
    }
}

# --- Home page (shows the input form) ---
@app.route("/")
def home():
    return render_template("index.html")

# --- Prediction route (handles form submission) ---
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values entered by farmer
        N         = float(request.form["N"])
        P         = float(request.form["P"])
        K         = float(request.form["K"])
        temp      = float(request.form["temperature"])
        humidity  = float(request.form["humidity"])
        ph        = float(request.form["ph"])
        rainfall  = float(request.form["rainfall"])

        # Create input array for model
        features = np.array([[N, P, K, temp, humidity, ph, rainfall]])

        # Get prediction
        prediction = model.predict(features)[0]

        # Get extra info for the predicted crop
        info = crop_info.get(prediction, {
            "telugu": "",
            "description": "Good choice for your soil conditions.",
            "tips": "Consult your local agriculture officer for more details."
        })

        return render_template(
            "result.html",
            crop=prediction,
            telugu=info["telugu"],
            description=info["description"],
            tips=info["tips"],
            N=N, P=P, K=K,
            temperature=temp,
            humidity=humidity,
            ph=ph,
            rainfall=rainfall
        )

    except Exception as e:
        return render_template("index.html", error=f"Error: {str(e)}. Please check your inputs.")

# --- Run the app ---
if __name__ == "__main__":
    app.run(debug=True)