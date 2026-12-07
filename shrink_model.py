from keras.models import load_model

model = load_model('cat_dog_model.keras', compile=False)
model.save('webapp/cat_dog_model.keras')