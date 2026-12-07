import numpy as np
from PIL import Image
from keras.models import load_model

model = load_model('cat_dog_model.keras')

img = Image.open('contents/test/cats/cat.10.jpg')

img = img.convert('RGB')
img = img.resize((256, 256))
arr = np.array(img) / 255.0
arr = arr.reshape(1, 256, 256, 3)

prediction = model.predict(arr)
score = prediction[0][0]

if score < 0.5:
    print("cat", score)
else:
    print("dog", score)