# Autism Prediction System — Streamlit Frontend

This workspace contains a Streamlit frontend (`app.py`) that wraps the model and preprocessing from the notebook `Autism_Prediction_System.ipynb`.

Files
- `Autism_Prediction_System.ipynb` — original notebook used for exploration and training. It saves `encoders.pkl` and `best_model.pkl` when run.
- `app.py` — Streamlit app. It expects `best_model.pkl` and `encoders.pkl` in the project root.
- `requirements.txt` — Python packages required to run the app.

How to run
1. Install dependencies (preferably in a venv):

```bash
pip install -r requirements.txt
```

2. Ensure the trained model and encoders are available in the repository root, or upload them in the app's sidebar:

- `best_model.pkl` (or rename your model file to this name)
- `encoders.pkl`

If you don't have these, open and run `Autism_Prediction_System.ipynb` to train and save them. Alternatively, when the Streamlit app runs you can upload the two `.pkl` files in the sidebar.

3. Start the Streamlit app:

```bash
streamlit run app.py
```

Notes & next steps
- The app attempts to reuse the label encoders saved by the notebook. If an unseen category is entered, the app adds it temporarily to the encoder classes (not persisted).
- If you want a more robust production pipeline, consider exporting a single pipeline (preprocessing + model) using sklearn's Pipeline and saving it.
