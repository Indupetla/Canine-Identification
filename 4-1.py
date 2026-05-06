import tensorflow as tf
import tensorflow_datasets as tfds
import json
import os
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input

IMG_SIZE = 224
BATCH_SIZE = 32
HEAD_EPOCHS = 10
FINE_EPOCHS = 10

# Use a large part of the dataset, but not 100% (keeps CPU training reasonable)
TRAIN_SPLIT = "train[:80%]"
TEST_SPLIT = "test[:80%]"

MODEL_PATH = "dog10_model.keras"
CLASS_NAMES_PATH = "dog10_class_names.json"


def build_filtered_datasets():
    # Load subset of stanford_dogs
    (ds_train, ds_test), ds_info = tfds.load(
        "stanford_dogs",
        split=[TRAIN_SPLIT, TEST_SPLIT],
        shuffle_files=True,
        as_supervised=True,
        with_info=True,
    )

    all_names = ds_info.features["label"].names

    # Helper: find the first label whose name contains the substring
    def find_label(substring: str):
        substring = substring.lower()
        for i, name in enumerate(all_names):
            if substring in name.lower():
                return i, name
        return None, None

    # 10 target breeds (substrings that match the TFDS label names)
    # These are guaranteed to exist in the official label list:
    #  beagle                -> n02088364-beagle
    #  chihuahua             -> n02085620-Chihuahua
    #  golden_retriever      -> n02099601-golden_retriever
    #  labrador_retriever    -> n02099712-Labrador_retriever
    #  german_shepherd       -> n02106662-German_shepherd
    #  boxer                 -> n02108089-boxer
    #  rottweiler            -> n02106550-Rottweiler
    #  pug                   -> n02110958-pug
    #  samoyed               -> n02111889-Samoyed
    #  pomeranian            -> n02112018-Pomeranian
    target_substrings = [
        "beagle",
        "chihuahua",
        "golden_retriever",
        "labrador_retriever",
        "german_shepherd",
        "boxer",
        "rottweiler",
        "pug",
        "samoyed",
        "pomeranian",
    ]

    target_indices = []
    target_names = []

    print("Searching for 10 target breeds in label list...")
    for s in target_substrings:
        idx, nm = find_label(s)
        if idx is None:
            # If this ever triggers, it will tell you which substring failed
            raise ValueError(f"Could not find any label containing substring: {s}")
        target_indices.append(idx)
        target_names.append(nm)

    if len(target_indices) != 10:
        raise ValueError(f"Expected 10 breeds, but found {len(target_indices)}")

    print("\nUsing these labels (10 breeds):")
    for i, nm in zip(target_indices, target_names):
        print(f"  id={i:3d}  name={nm}")

    # Tensor for filtering & re-labeling
    target_indices_tensor = tf.constant(target_indices, dtype=tf.int64)

    def filter_by_label(image, label):
        # keep only if label is in target_indices
        return tf.reduce_any(tf.equal(label, target_indices_tensor))

    def relabel(image, label):
        # map original label id -> 0..9
        one_hot = tf.cast(tf.equal(label, target_indices_tensor), tf.int32)
        new_label = tf.argmax(one_hot)  # position within target_indices
        return image, new_label

    def preprocess(image, label):
        image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
        image = tf.cast(image, tf.float32)
        image = preprocess_input(image)
        return image, label

    def augment(image, label):
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.1)
        image = tf.image.random_contrast(image, 0.9, 1.1)
        return image, label

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = (
        ds_train
        .filter(filter_by_label)
        .map(relabel, num_parallel_calls=AUTOTUNE)
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .map(augment, num_parallel_calls=AUTOTUNE)
        .shuffle(1000)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    test_ds = (
        ds_test
        .filter(filter_by_label)
        .map(relabel, num_parallel_calls=AUTOTUNE)
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    num_classes = len(target_indices)
    return train_ds, test_ds, target_names, num_classes


def build_model(num_classes: int):
    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base_model


def main():
    if os.path.exists(MODEL_PATH):
        try:
            os.remove(MODEL_PATH)
            print(f"Deleted old model file: {MODEL_PATH}")
        except PermissionError:
            print(f"⚠️ Could not delete old model ({MODEL_PATH}), will overwrite when saving.")

    train_ds, test_ds, target_names, num_classes = build_filtered_datasets()
    print(f"\nNumber of classes (filtered): {num_classes}")
    print("Class names used (0..9):")
    for idx, nm in enumerate(target_names):
        print(f"  {idx}: {nm}")

    model, base_model = build_model(num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    print("\n=== PHASE 1: Train classifier head ===")
    model.fit(
        train_ds,
        epochs=HEAD_EPOCHS,
        validation_data=test_ds,
        callbacks=callbacks,
    )

    # Fine-tune: unfreeze top half of EfficientNet
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) // 2
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n=== PHASE 2: Fine-tune EfficientNet top layers ===")
    model.fit(
        train_ds,
        epochs=FINE_EPOCHS,
        validation_data=test_ds,
        callbacks=callbacks,
    )

    print("\n=== FINAL EVALUATION ON TEST DATA (10 breeds) ===")
    loss, acc = model.evaluate(test_ds)
    print(f"Final test accuracy (10 breeds): {acc:.4f}, loss={loss:.4f}")

    # Save the 10 class names in order 0..9
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(target_names, f)
    print(f"Saved 10-breed class names to {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    main()
