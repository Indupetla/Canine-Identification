# convert_model.py
#
# This script:
# - Loads the existing TensorFlow SavedModel from the folder "dog_breed_model"
# - Wraps it using Keras TFSMLayer
# - Saves a new Keras 3 .keras file: "dog_breed_model.keras"

import tensorflow as tf
import keras  # if this fails, install with: pip install keras
import os

IMG_SIZE = 224  # must match your training input size

def main():
    if not os.path.isdir("dog_breed_model"):
        print("❌ Folder 'dog_breed_model' not found in project directory.")
        print("   Make sure your trained model folder is here.")
        return

    print("🔁 Loading SavedModel from 'dog_breed_model' using TFSMLayer...")
    # Wrap the SavedModel as a Keras layer
    tfsmlayer = keras.layers.TFSMLayer(
        "dog_breed_model",
        call_endpoint="serving_default"
    )

    print("🔁 Building a new Keras Model around the TFSMLayer...")
    # Define a new Keras input with the same shape
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    outputs = tfsmlayer(inputs)

    # If the SavedModel returns a dictionary (name -> tensor), pick the first value
    if isinstance(outputs, dict):
        outputs = list(outputs.values())[0]

    model = keras.Model(inputs=inputs, outputs=outputs)

    print("💾 Saving new Keras 3 model to 'dog_breed_model.keras'...")
    model.save("dog_breed_model.keras")
    print("✅ Conversion complete! You now have 'dog_breed_model.keras'.")

if __name__ == "__main__":
    main()
