import cv2
import numpy as np
import os
import sys
import tensorflow as tf

from sklearn.model_selection import train_test_split

EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    # Get image datasets directly (loads in batches during training, not all at once)
    train_dataset, val_dataset = load_data(sys.argv[1])

    # Get a compiled neural network
    model = get_model()

    # Fit model on training data
    model.fit(train_dataset, epochs=EPOCHS, validation_data=val_dataset)
    #model.fit(train_dataset, epochs=35, validation_data=val_dataset, batch_size=22)
    
    # Evaluate neural network performance
    # Create test dataset using the same method that supports .ppm files
    test_images, test_labels = load_images_and_labels(sys.argv[1])
    test_labels_cat = tf.keras.utils.to_categorical(test_labels, NUM_CATEGORIES)
    test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_labels_cat))
    test_dataset = test_dataset.batch(32).prefetch(tf.data.AUTOTUNE)
    
    model.evaluate(test_dataset, verbose=2)

    # Save model to file
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    """
    Load image data from directory `data_dir`.

    This loads images in batches during training rather than preloading all images into memory,
    which significantly reduces startup time.

    Assume `data_dir` has one directory named after each category, numbered
    0 through NUM_CATEGORIES - 1. Inside each category directory will be some
    number of image files (including .ppm files).

    Return tuple `(train_dataset, val_dataset)`. Both are tf.data.Dataset objects
    that yield batches of images and labels.
    """
    # Collect all image paths and labels
    images = []
    labels = []
    
    for category in range(NUM_CATEGORIES):
        category_dir = os.path.join(data_dir, str(category))
        if not os.path.isdir(category_dir):
            continue
            
        for filename in os.listdir(category_dir):
            if filename.lower().endswith(('.ppm', '.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                image_path = os.path.join(category_dir, filename)
                images.append(image_path)
                labels.append(category)
    
    if not images:
        raise ValueError(f"No images found in directory {data_dir}")
    
    print(f"Found {len(images)} images belonging to {NUM_CATEGORIES} classes.")
    
    # Convert to numpy arrays
    images_np = []
    for image_path in images:
        # Load image using OpenCV (supports .ppm)
        img = cv2.imread(image_path)
        if img is None:
            print(f"Warning: Could not load image {image_path}")
            continue
        # Resize to target size
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images_np.append(img)
    
    images_np = np.array(images_np)
    labels_np = np.array(labels)
    
    # Convert labels to categorical (one-hot encoding)
    labels_cat = tf.keras.utils.to_categorical(labels_np, NUM_CATEGORIES)
    
    # Split into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        images_np, labels_cat, test_size=TEST_SIZE, random_state=123
    )
    
    # Create TensorFlow datasets
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    
    # Batch the datasets
    train_dataset = train_dataset.batch(32).prefetch(tf.data.AUTOTUNE)
    val_dataset = val_dataset.batch(32).prefetch(tf.data.AUTOTUNE)

    return train_dataset, val_dataset


def load_images_and_labels(data_dir):
    """
    Load all images and labels from directory `data_dir`.
    
    Returns tuple `(images_np, labels_np)` where both are numpy arrays.
    """
    # Collect all image paths and labels
    images = []
    labels = []
    
    for category in range(NUM_CATEGORIES):
        category_dir = os.path.join(data_dir, str(category))
        if not os.path.isdir(category_dir):
            continue
            
        for filename in os.listdir(category_dir):
            if filename.lower().endswith(('.ppm', '.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                image_path = os.path.join(category_dir, filename)
                images.append(image_path)
                labels.append(category)
    
    if not images:
        raise ValueError(f"No images found in directory {data_dir}")
    
    # Convert to numpy arrays
    images_np = []
    for image_path in images:
        # Load image using OpenCV (supports .ppm)
        img = cv2.imread(image_path)
        if img is None:
            print(f"Warning: Could not load image {image_path}")
            continue
        # Resize to target size
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images_np.append(img)
    
    return np.array(images_np), np.array(labels)


def get_model():
    """
    Returns a compiled convolutional neural network model. Assume that the
    `input_shape` of the first layer is `(IMG_WIDTH, IMG_HEIGHT, 3)`.
    The output layer should have `NUM_CATEGORIES` units, one for each category.
    """
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # needed to convert to fully connected layers part
        tf.keras.layers.Flatten(),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(192, activation="relu"),

        tf.keras.layers.Dense(96, activation="relu"),

        tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax") # output layer with NUM_CATEGORIES units and softmax activation for multiple class classification

    ])

    model.summary()

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    return model


if __name__ == "__main__":
    main()

