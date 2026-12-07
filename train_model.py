import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from keras import Sequential
from keras import Input
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, BatchNormalization, Dropout

train_ds = tf.keras.utils.image_dataset_from_directory('contents/train',
                                                       labels='inferred',
                                                       label_mode='int',
                                                       batch_size=32,
                                                       image_size=(256, 256)
)

validation_ds = tf.keras.utils.image_dataset_from_directory('contents/test',
                                                       labels='inferred',
                                                       label_mode='int',
                                                       batch_size=32,
                                                       image_size=(256, 256)
)

def process(image, label):
    image = tf.cast(image/255,tf.float32)
    return image, label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)

model = Sequential()
input_layer = Input(shape=(256, 256, 3))

model.add(Conv2D(32, kernel_size=(3, 3), padding = 'valid', activation = 'relu', input_shape=(256, 256, 3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='valid'))

model.add(Conv2D(64, kernel_size=(3, 3), padding='valid', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='valid'))

model.add(Conv2D(128, kernel_size=(3, 3), padding='valid', activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='valid'))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(1, activation='sigmoid'))

model.summary()

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(train_ds, epochs=10, validation_data=validation_ds)

plt.plot(history.history['accuracy'], color='red', label='train')
plt.plot(history.history['val_accuracy'], color='blue', label='validation')
plt.legend()
plt.show()

model.save('cat_dog_model.keras')