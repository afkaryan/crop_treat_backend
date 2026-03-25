from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import joblib

from tensorflow.keras.applications.efficientnet import preprocess_input as eff_pre
from tensorflow.keras.applications.densenet import preprocess_input as dense_pre
from tensorflow.keras.applications.xception import preprocess_input as xcep_pre

app = Flask(__name__)

crop_model = joblib.load("models/crop_classifier.pkl")

maize_dense = tf.keras.models.load_model("models/maize_densenet.h5")
maize_eff = tf.keras.models.load_model("models/maize_efficientnet.h5")
maize_xcep = tf.keras.models.load_model("models/maize_xception.h5")

sugar_dense = tf.keras.models.load_model("models/sugarcane_densenet.h5")
sugar_eff = tf.keras.models.load_model("models/sugarcane_efficientnet.h5")
sugar_xcep = tf.keras.models.load_model("models/sugarcane_xception.h5")

maize_classes = [
"Blight",
"Common Rust",
"Gray Leaf Spot",
"Healthy"
]

sugarcane_classes = [
"banded_chlorosis",
"brown_rust",
"brown_spot",
"dried_leaves",
"grassy_shoot",
"healthy",
"pokkah_boeng",
"sett_rot",
"smut",
"viral_disease",
"yellow_leaf"
]

def preprocess_crop(img):
    img = cv2.resize(img,(64,64))
    img = img.flatten()/255.0
    img = img.reshape(1,-1)
    return img

def preprocess_for_models(img):
    img = cv2.resize(img,(224,224))
    img = np.array(img)
    img = np.expand_dims(img,axis=0)
    return img

@app.route("/")
def home():
    return "Crop Disease Detection API is running"

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    crop_input = preprocess_crop(img)
    crop_pred = crop_model.predict(crop_input)
    crop_index = crop_pred[0]

    base = preprocess_for_models(img)

    if crop_index == 0:

        crop = "maize"

        p1 = maize_dense.predict(dense_pre(base))
        p2 = maize_eff.predict(eff_pre(base))
        p3 = maize_xcep.predict(xcep_pre(base))

        disease_pred = (p1+p2+p3)/3

        disease_index = int(np.argmax(disease_pred))
        disease_name = maize_classes[disease_index]

    else:

        crop = "sugarcane"

        p1 = sugar_dense.predict(dense_pre(base))
        p2 = sugar_eff.predict(eff_pre(base))
        p3 = sugar_xcep.predict(xcep_pre(base))

        disease_pred = (p1+p2+p3)/3

        disease_index = int(np.argmax(disease_pred))
        disease_name = sugarcane_classes[disease_index]

    confidence = float(np.max(disease_pred))

    return jsonify({
        "crop": crop,
        "disease": disease_name,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(debug=True)