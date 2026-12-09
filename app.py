from pathlib import Path
import os
import gradio as gr
import joblib

BASE = Path(__file__).resolve().parent
model = joblib.load(BASE / "model.pkl")
vectorizer = joblib.load(BASE / "vectorizer.pkl")

def predict(headline):
    headline = headline.strip()
    if not headline:
        return "Please enter an English news headline."

    features = vectorizer.transform([headline])
    if features.nnz == 0:
        return "No known words found. Please try another English headline."

    return str(model.predict(features)[0])

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="English News Headline"),
    outputs=gr.Textbox(label="Predicted Category"),
    title="News Category Classifier",
    description="Enter an English news headline to classify it as CRIME or COMEDY."
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False
    )
