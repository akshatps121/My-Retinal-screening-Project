# RetinaAI — retinal image screening research prototype

A Streamlit dashboard with a five-class Keras model, image-quality statistics, Grad-CAM visualization, screening history, and PDF report export.

## Deploy online
Follow [DEPLOY_ON_STREAMLIT_CLOUD.md](DEPLOY_ON_STREAMLIT_CLOUD.md). A public URL is not created until the repository is deployed successfully.

## Run locally (Windows)
```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Model
- Input: 224 × 224 × 3 RGB
- Output: five softmax units
- Model file: `models/retinal_dr_screening_model.keras`
- The model graph contains pixel scaling (`x / 127.5 - 1`); the app passes RGB values in the 0–255 range.

## Limitations
The five-class label order assumed by the app is No DR, Mild, Moderate, Severe, Proliferative DR. Verify this against the training notebook. Accuracy, sensitivity, specificity, calibration, and clinical validity have not been independently verified. This is an academic prototype only, not a medical device or diagnostic tool. Use only fictional or de-identified patient details. Local SQLite history on Streamlit Community Cloud is not durable storage.
