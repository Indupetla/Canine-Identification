import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
from tensorflow.keras.applications.efficientnet import preprocess_input

MODEL_PATH = "dog10_model.keras"
CLASS_NAMES_PATH = "dog10_class_names.json"
IMAGE_FILENAME = "testdog.jpg"   # change this for each test image
IMG_SIZE = 224


def load_model_and_classes():
    print(f"🔁 Loading model from '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print(f"🔁 Loading class names from '{CLASS_NAMES_PATH}'...")
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)

    print(f"✅ Loaded {len(class_names)} class names.")
    return model, class_names


def preprocess_image(image_path: str):
    print(f"📷 Opening image: {image_path}")
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    arr = np.array(img).astype("float32")
    arr = preprocess_input(arr)  # SAME preprocessing as training
    arr = np.expand_dims(arr, axis=0)
    print("✅ Image preprocessed (resized + EfficientNet normalized).")
    return arr


def pretty_breed_name(raw_name: str) -> str:
    # Convert e.g. 'n02088364-beagle' -> 'beagle'
    if "-" in raw_name:
        raw_name = raw_name.split("-", 1)[1]
    return raw_name.replace("_", " ")


def main():
    if not os.path.isfile(IMAGE_FILENAME):
        print(f"❌ '{IMAGE_FILENAME}' not found in current folder.")
        return

    model, class_names = load_model_and_classes()
    img_array = preprocess_image(IMAGE_FILENAME)

    print("🔮 Running prediction...")
    preds = model.predict(img_array)[0]  # shape: (10,)

    top_idx = int(np.argmax(preds))
    conf = float(preds[top_idx])
    raw = class_names[top_idx]
    nice = pretty_breed_name(raw)

    print("\n===== RESULT =====")
    print(f"Raw label:   {raw}")
    print(f"Breed name:  {nice}")
    print(f"Confidence:  {conf:.2f}")

    print("\nTop-3 predictions:")
    for idx in np.argsort(preds)[-3:][::-1]:
        r = class_names[int(idx)]
        n = pretty_breed_name(r)
        c = float(preds[int(idx)])
        print(f" - {n:25s} ({c:.2f})")


if __name__ == "__main__":
    main()
