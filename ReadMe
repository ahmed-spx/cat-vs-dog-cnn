# 🐱🐶 Cat vs. Dog Classifier — AI-Powered Cloud Web Service

A web service that uses a Convolutional Neural Network (CNN) to tell whether an uploaded image is a cat or a dog. The model is served through a Flask API and deployed on Azure App Service.

**🔗 Live demo:** https://catdog-ahmed-a7hqd0ejgghnc4gv.belgiumcentral-01.azurewebsites.net/

---

## How It Works

```
User uploads image (web page)
        │
        ▼
Flask server (/predict)
  1. Validates the upload (type, size, dimensions)
  2. Converts to RGB, resizes to 256×256, scales pixels to 0–1
  3. Runs the CNN model
        │
        ▼
Returns JSON → {"label": "dog", "score": 0.91}
        │
        ▼
Web page displays the label
```

A score below 0.5 means **cat**, and 0.5 or above means **dog**.

---

## Model

- **Dataset:** [Dogs vs. Cats (Kaggle)](https://www.kaggle.com/datasets/salader/dogsvscats): 20,000 training images, 5,000 test images
- **Architecture:** 3 convolutional blocks (Conv2D → BatchNormalization → MaxPooling) followed by dense layers with dropout and a sigmoid output
- **Training:** 10 epochs, Adam optimizer, binary cross-entropy loss
- **Result:** ~82% validation accuracy

Training accuracy reached ~98% while validation accuracy leveled off around 80% after epoch 3, which shows some overfitting.

---

## Security Checks

The `/predict` endpoint rejects bad input with clear error messages:

| Check | Response |
|---|---|
| No file uploaded | 400 – No image file provided |
| Empty file selection | 400 – No selected file |
| File larger than 5 MB | 413 – File too large |
| File is not a valid image | 400 – Invalid image file |
| Format is not JPEG or PNG (checked by file content, not name) | 400 – Only JPEG or PNG allowed |
| Image smaller than 50×50 or larger than 5000×5000 | 400 – Image too small / too large |
| Image fails to convert or resize | 400 – Could not process image |
| Model prediction error | 500 – Model prediction failed |

---

## Project Structure

```
ai-powered-web-service/
├── train_model.py          # Loads data, builds and trains the CNN, saves the model
├── predict.py              # Tests the saved model on a single image
├── shrink_model.py         # Removes optimizer data to shrink the model (170 MB → 57 MB)
└── webapp/                 # Everything deployed to Azure
    ├── app.py              # Flask server (/ and /predict routes)
    ├── templates/
    │   └── index.html      # Web client
    ├── cat_dog_model.keras # Trained model
    └── requirements.txt    # Python dependencies
```

---

## Run Locally

**Requirements:** Python 3.13

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Install dependencies
pip install -r webapp/requirements.txt

# 3. Start the server
cd webapp
python app.py
```

Then open http://127.0.0.1:5000

**Test the API directly:**
```bash
curl -F "image=@path/to/cat.jpg" http://127.0.0.1:5000/predict
```

---

## Deployment (Azure App Service)

- **Plan:** Linux, Basic B1 (1.75 GB RAM). The free F1 tier doesn't have enough memory or storage for TensorFlow.
- **Startup command:** `gunicorn --bind=0.0.0.0 --timeout 600 --workers 1 app:app`
  - One worker so only one copy of the model is loaded into memory
- **Environment variables:**
  - `SCM_DO_BUILD_DURING_DEPLOYMENT=true` installs dependencies on deploy
  - `WEBSITES_CONTAINER_START_TIME_LIMIT=600` allows extra startup time for loading TensorFlow
- Deployed from VS Code using the Azure App Service extension

---

## Tech Stack

Python · TensorFlow / Keras · Flask · Pillow · NumPy · Gunicorn · HTML / JavaScript · Azure App Service

---

## Credits

Model based on [Cat vs Dog Image Classification using CNN](https://medium.com/@officialbishtpratham/cat-vs-dog-image-classification-using-cnn-a29aab7ba9b9) by Pratham Bisht.