import gradio as gr
import pickle
import numpy as np
import pandas as pd
import os

# ---------------- SAFE MODEL LOADING ----------------
def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    if os.path.getsize(path) == 0:
        raise ValueError(f"{path} is empty or corrupted")
    with open(path, "rb") as f:
        return pickle.load(f)

cart_model = load_model("cart_model.pkl")
id3_model = load_model("id3_model.pkl")

# ---------------- CONSTANTS ----------------
CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]

FEATURES_CANONICAL = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

FEATURES_SKLEARN = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

# ---------------- MODEL PICKER ----------------
def _get_model(model_type):
    return cart_model if model_type == "CART (Gini)" else id3_model

# ---------------- SINGLE PREDICTION ----------------
def predict_single(sepal_length, sepal_width, petal_length, petal_width, model_type):
    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    model = _get_model(model_type)

    probs = model.predict_proba(X)[0]
    idx = int(np.argmax(probs))

    return {
        "Chosen model": model_type,
        "Predicted class": CLASS_NAMES[idx],
        "Probabilities": {
            "Setosa": float(probs[0]),
            "Versicolor": float(probs[1]),
            "Virginica": float(probs[2]),
        },
    }

# ---------------- BATCH PREDICTION ----------------
def predict_batch(file, model_type):
    if file is None:
        return pd.DataFrame({"error": ["Please upload a CSV file"]})

    try:
        df = pd.read_csv(file.name)
    except Exception as e:
        return pd.DataFrame({"error": [str(e)]})

    if all(col in df.columns for col in FEATURES_SKLEARN):
        df = df.rename(columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        })

    if not all(col in df.columns for col in FEATURES_CANONICAL):
        return pd.DataFrame({"error": ["Invalid CSV columns"]})

    X = df[FEATURES_CANONICAL].astype(float).to_numpy()
    model = _get_model(model_type)

    probs = model.predict_proba(X)
    preds = np.argmax(probs, axis=1)

    result = df.copy()
    result["predicted_class"] = [CLASS_NAMES[i] for i in preds]
    result["prob_setosa"] = probs[:, 0]
    result["prob_versicolor"] = probs[:, 1]
    result["prob_virginica"] = probs[:, 2]

    return result

# ---------------- BATCH DOWNLOAD ----------------
def predict_batch_and_save(file, model_type):
    df = predict_batch(file, model_type)
    path = "batch_predictions.csv"
    df.to_csv(path, index=False)
    return path

# ---------------- GRADIO UI ----------------
with gr.Blocks() as demo:
    gr.Markdown("# 🌸 Iris Decision Tree Classifier (CART vs ID3)")

    with gr.Tab("Single Prediction"):
        sl = gr.Number(5.1, label="Sepal Length")
        sw = gr.Number(3.5, label="Sepal Width")
        pl = gr.Number(1.4, label="Petal Length")
        pw = gr.Number(0.2, label="Petal Width")

        model_type = gr.Radio(
            ["CART (Gini)", "ID3 (Entropy)"],
            value="CART (Gini)",
            label="Model",
        )

        btn = gr.Button("Predict")
        output = gr.JSON()

        btn.click(
            predict_single,
            inputs=[sl, sw, pl, pw, model_type],
            outputs=output,
        )

    with gr.Tab("Batch Prediction"):
        file = gr.File(file_types=[".csv"])
        model_type_b = gr.Radio(
            ["CART (Gini)", "ID3 (Entropy)"],
            value="CART (Gini)",
        )

        btn_b = gr.Button("Run Batch Prediction")
        table = gr.Dataframe()

        download = gr.DownloadButton("Download CSV")

        btn_b.click(predict_batch, [file, model_type_b], table)
        download.click(predict_batch_and_save, [file, model_type_b], download)

# ---------------- ENTRY POINT ----------------
if __name__ == "__main__":
    demo.launch()
