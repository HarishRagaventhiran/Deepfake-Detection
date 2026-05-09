import os
import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split

IMG_SIZE = 224

def load_data(data_dir):
    data = []
    labels = []

    for label in ["real", "fake"]:
        path = os.path.join(data_dir, label)
        class_num = 0 if label == "real" else 1

        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                image = cv2.imread(img_path)

                if image is None:
                    continue

                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                data.append(image)
                labels.append(class_num)
            except:
                pass

    return np.array(data) / 255.0, np.array(labels)


# 🔹 Load dataset
X, y = load_data("dataset")

print("Total images:", len(X))
print("Real:", sum(y == 0))
print("Fake:", sum(y == 1))


# 🔹 Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)

# 🔹 Load pretrained model
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

for layer in base_model.layers:
    layer.trainable = False

# 🔹 Custom layers
x = Flatten()(base_model.output)
x = Dense(128, activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# 🔹 Compile
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 🔹 Train (INCREASED epochs)
model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

# 🔹 Save model
os.makedirs("model", exist_ok=True)
model.save("model/deepfake_model.h5")

print("✅ Model trained and saved!")