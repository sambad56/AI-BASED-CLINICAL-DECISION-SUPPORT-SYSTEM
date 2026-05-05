import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# 🔹 Image size
IMG_SIZE = 100

# 🔹 Load data function
def load_data(folder):
    data = []
    labels = []
    
    for label in ["NORMAL", "PNEUMONIA"]:
        path = os.path.join(folder, label)
        class_num = 0 if label == "NORMAL" else 1
        
        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                
                data.append(resized)
                labels.append(class_num)
            except:
                pass
    
    return np.array(data), np.array(labels)

# 🔹 Load training data
X_train, y_train = load_data("chest_xray/train")

# 🔹 Load test data
X_test, y_test = load_data("chest_xray/test")

# 🔹 Normalize
X_train = X_train / 255.0
X_test = X_test / 255.0

# 🔹 Reshape for CNN
X_train = X_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
X_test = X_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# 🔹 Build CNN model
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# 🔹 Compile
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 🔹 Train
history = model.fit(
    X_train, y_train,
    epochs=5,
    validation_data=(X_test, y_test)
)

# 🔹 Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("✅ X-ray Accuracy:", acc)

# 🔹 Plot graph
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.legend()
plt.title("X-ray Model Accuracy")
plt.show()

model.save("xray_model.h5")