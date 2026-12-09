import io
import json
import os
import zipfile

from flask import Flask, render_template, request
import h5py
import joblib
import numpy as np


# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "ann_model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")


class KerasNumpyModel:
    """Lightweight NumPy inference wrapper for Sequential Dense .keras models."""

    _ACTIVATIONS = {
        None: lambda x: x,
        "linear": lambda x: x,
        "relu": lambda x: np.maximum(x, 0.0),
        "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
        "tanh": np.tanh,
    }

    def __init__(self, model_path):
        self.layers = []
        with zipfile.ZipFile(model_path, "r") as archive:
            config = json.loads(archive.read("config.json").decode("utf-8"))
            weights_bytes = io.BytesIO(archive.read("model.weights.h5"))

        with h5py.File(weights_bytes, "r") as weights_file:
            for layer in config.get("config", {}).get("layers", []):
                class_name = layer.get("class_name")
                if class_name == "InputLayer":
                    continue
                if class_name != "Dense":
                    raise ValueError(f"Unsupported layer type for NumPy fallback: {class_name}")

                layer_cfg = layer["config"]
                name = layer_cfg["name"]
                activation = layer_cfg.get("activation")
                if activation not in self._ACTIVATIONS:
                    raise ValueError(f"Unsupported activation for NumPy fallback: {activation}")

                kernel = weights_file[f"layers/{name}/vars/0"][...].astype(np.float32)
                bias = (
                    weights_file[f"layers/{name}/vars/1"][...].astype(np.float32)
                    if layer_cfg.get("use_bias", True)
                    else None
                )
                self.layers.append((kernel, bias, self._ACTIVATIONS[activation]))

    def predict(self, inputs, verbose=0):
        x = np.asarray(inputs, dtype=np.float32)
        for kernel, bias, activation_fn in self.layers:
            x = x @ kernel
            if bias is not None:
                x = x + bias
            x = activation_fn(x)
        return x


def load_ann_model(model_path):
    """Load the Keras model via TensorFlow, falling back to NumPy if TF DLLs cannot load."""
    try:
        from tensorflow.keras.models import load_model

        return load_model(model_path)
    except (ImportError, OSError) as exc:
        print(f"TensorFlow unavailable ({exc}); using lightweight NumPy Keras loader.")
        return KerasNumpyModel(model_path)


# ==========================================
# CREATE FLASK APPLICATION
# ==========================================

app = Flask(__name__)


# ==========================================
# LOAD SCALER
# ==========================================

scaler = joblib.load(SCALER_PATH)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = load_ann_model(MODEL_PATH)


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    
    return render_template(
        "index.html",
        prediction=None
    )


# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get values from HTML form

        crim = float(request.form["crim"])

        zn = float(request.form["zn"])

        indus = float(request.form["indus"])

        chas = float(request.form["chas"])

        nox = float(request.form["nox"])

        rm = float(request.form["rm"])

        age = float(request.form["age"])

        dis = float(request.form["dis"])

        rad = float(request.form["rad"])

        tax = float(request.form["tax"])

        ptratio = float(request.form["ptratio"])

        b = float(request.form["b"])

        lstat = float(request.form["lstat"])


        # ==========================================
        # CREATE NUMPY ARRAY
        # ==========================================

        input_data = np.array([[
            
            crim,
            zn,
            indus,
            chas,
            nox,
            rm,
            age,
            dis,
            rad,
            tax,
            ptratio,
            b,
            lstat

        ]])


        # ==========================================
        # SCALE INPUT
        # ==========================================

        input_scaled = scaler.transform(
            input_data
        )


        # ==========================================
        # PREDICTION
        # ==========================================

        prediction = model.predict(
            input_scaled,
            verbose=0
        )


        predicted_price = prediction[0][0]


        return render_template(
            "index.html",
            prediction=round(
                float(predicted_price),
                2
            )
        )


    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )