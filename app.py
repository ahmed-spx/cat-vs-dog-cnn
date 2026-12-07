from flask import Flask, request, jsonify, render_template
import numpy as np
from PIL import Image
from keras.models import load_model

app = Flask(__name__)

app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024

model = load_model('cat_dog_model.keras')

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File is too large. Maximum file size is 5MB.'}), 413

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided.'}), 400
    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400

    try:
        img = Image.open(file.stream)
    except Exception:
        return jsonify({'error': 'Invalid image file.'}), 400

    if img.format not in ['JPEG', 'PNG']:
        return jsonify({'error': 'Only JPEG or PNG images are allowed.'}), 400

    if img.width < 50 or img.height < 50:
        return jsonify({'error': 'Image is too small (min 50x50).'}), 400

    if img.width > 5000 or img.height > 5000:
        return jsonify({'error': 'Image is too large (max 5000x5000).'}), 400

    try:
        img = img.convert('RGB')
        img = img.resize((256, 256))
    except Exception:
        return jsonify({'error': 'Could not process image.'}), 400
    
    arr = np.array(img) / 255.0
    arr = arr.reshape(1, 256, 256, 3)

    try:
        score = float(model.predict(arr)[0][0])
    except Exception:
        return jsonify({'error': 'Model prediction failed.'}), 500

    if score < 0.5:
        label = 'cat'
    else:
        label = 'dog'

    return jsonify({'label': label, 'score': score})

if __name__ == '__main__':
    app.run(debug=True)