import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# File paths 
TRAIN_DIR = "dataset/chest_xray/train"
VAL_DIR = "dataset/chest_xray/val"
IMG_SIZE = (224, 224)

# 1. Advanced Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255, 
    rotation_range=15, 
    zoom_range=0.15, 
    horizontal_flip=True # Flips X-rays to teach the model mirror-image lungs
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE, class_mode='binary', batch_size=32)
val_generator = val_datagen.flow_from_directory(VAL_DIR, target_size=IMG_SIZE, class_mode='binary', batch_size=32)

# 2. Handle Class Imbalance (Kaggle has way more Pneumonia than Normal)
# This forces the AI to pay 3x more attention when it sees a Normal X-Ray
class_weights = {0: 3.0, 1: 1.0} 

# 3. Base Model: DenseNet121 (State-of-the-art for Medical Images)
base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False # Freeze base layers

# 4. Custom Classification Layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# 5. Compile and Train
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

print("✅ Training Advanced X-Ray Model (DenseNet121)...")
model.fit(train_generator, validation_data=val_generator, epochs=5, class_weight=class_weights)

# 6. Save Model
model.save("xray_model_advanced.h5")
print("✅ Advanced X-Ray Model Saved!")