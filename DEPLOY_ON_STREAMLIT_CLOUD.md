# Publish RetinaAI on Streamlit Community Cloud

This project is prepared for deployment. A public URL is created only after you upload the project to a GitHub repository and deploy it from Streamlit Community Cloud.

## 1. Create a GitHub repository
1. Sign in to https://github.com/ (create an account if needed).
2. Click **New repository**.
3. Name it `retinaai-screening-dashboard`.
4. Choose **Public** (required for the simplest free deployment flow) and create it.
5. Upload the contents of this project folder to the repository. Make sure `app.py`, `requirements.txt`, `.python-version`, `.streamlit/config.toml`, and `models/retinal_dr_screening_model.keras` are at the repository root / expected paths. Do not upload patient data or a real screening-history database.

## 2. Deploy
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Select **Create app**.
3. Choose repository `retinaai-screening-dashboard`, branch `main`, and main file path `app.py`.
4. Select **Deploy** and wait for the build to finish.
5. When the app opens successfully, copy its `https://...streamlit.app` URL. That is the URL to encode into the QR code.

## 3. Before sharing
- Test with non-identifiable sample images and verify the five output labels against the training class-index mapping.
- The model file is included, but this package's model predictions and clinical performance have not been independently validated.
- Streamlit Community Cloud has ephemeral local storage. The app's SQLite screening history may reset when the app restarts or redeploys; do not use it as a permanent patient record system.
- Do not upload identifiable patient data. This is an academic research prototype, not a diagnostic device or substitute for an eye-care professional.

## Troubleshooting
- If the build fails, open **Manage app → Logs** in Streamlit Community Cloud and share the complete error text.
- If the app says the model is missing, confirm the model is committed at `models/retinal_dr_screening_model.keras`.
