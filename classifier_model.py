# --- Importing Required Libraries ---
import os  # For directory and file handling
import tensorflow as tf  # Deep learning library
from tensorflow.keras.models import Sequential  # For building sequential models
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout  # Layers used in model
from tensorflow.keras.applications import MobileNetV2  # Pretrained CNN model for transfer learning
from tensorflow.keras.optimizers import Adam  # Optimizer
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping  # Training callbacks
import matplotlib.pyplot as plt  # For plotting graphs
import numpy as np  # For array operations
import seaborn as sns  # For beautiful plots
from sklearn.metrics import classification_report, confusion_matrix  # For model evaluation

# Custom utility functions for dataset download and preprocessing
from utils.data_loader import download_and_extract_trashnet, prepare_dataset_for_training

# --- Configuration Constants ---
IMG_HEIGHT, IMG_WIDTH = 128, 128  # Image size for input to model
BATCH_SIZE = 32  # Number of images per training batch
EPOCHS = 20  # Maximum number of training epochs
MODEL_SAVE_PATH = 'models/waste_classifier_model.h5'  # Path to save the best model

# --- Function to Build the CNN Model using Transfer Learning ---
def build_transfer_learning_model(num_classes, img_height, img_width):
    print("Building transfer learning model (MobileNetV2)...")

    # Load pretrained MobileNetV2 as the base model without the top layer
    base_model = MobileNetV2(
        input_shape=(img_height, img_width, 3),
        include_top=False,  # Remove original output layer
        weights='imagenet')  # Use weights trained on ImageNet dataset

    base_model.trainable = False  # Freeze base model to retain learned features

    # Create a new model by stacking custom layers on top of base model
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),  # Reduce dimensions
        Dense(128, activation='relu'),  # Fully connected layer
        Dropout(0.3),  # Dropout to reduce overfitting
        Dense(num_classes, activation='softmax')  # Final output layer for classification
    ])

    # Compile the model with optimizer, loss function, and evaluation metric
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',  # Use for multi-class classification
        metrics=['accuracy']
    )

    model.summary()  # Print model architecture
    return model

# --- Function to Train the Model ---
def train_model(model, train_ds, val_ds, epochs, model_save_path):
    print(f"Starting model training for {epochs} epochs...")

    # Save the best model based on validation accuracy
    checkpoint = ModelCheckpoint(
        filepath=model_save_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    # Stop training early if validation accuracy doesn't improve for 5 epochs
    early_stop = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        mode='max',
        verbose=1,
        restore_best_weights=True
    )

    # Start training the model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[checkpoint, early_stop]  # Use callbacks to manage training
    )

    print("Model training complete.")
    return history  # Return training history for plotting

# --- Function to Evaluate the Model ---
def evaluate_model(model, test_ds, class_names):
    print("\nEvaluating model on test set...")

    # Evaluate model performance on test dataset
    loss, accuracy = model.evaluate(test_ds)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    print("\nGenerating predictions...")
    y_pred_probs = model.predict(test_ds)  # Get prediction probabilities
    y_pred_classes = np.argmax(y_pred_probs, axis=1)  # Convert to predicted class labels
    y_true_labels = test_ds.classes  # True labels from the test set

    # Print classification report (precision, recall, F1-score)
    print("\n--- Classification Report ---")
    print(classification_report(y_true_labels, y_pred_classes, target_names=class_names))

    # Generate confusion matrix
    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_true_labels, y_pred_classes)

    # Plot confusion matrix as heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.show()

# --- Function to Plot Training Metrics ---
def plot_training_history(history):
    # Extract accuracy and loss from history
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    # Plot accuracy
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Train Accuracy')
    plt.plot(epochs_range, val_acc, label='Val Accuracy')
    plt.legend()
    plt.title('Accuracy')
    plt.grid(True)

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Train Loss')
    plt.plot(epochs_range, val_loss, label='Val Loss')
    plt.legend()
    plt.title('Loss')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# --- Main Execution Starts Here ---
if __name__ == '__main__':
    print("Starting waste classifier model training...")

    # Create 'models' directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    # Set dataset download path and source URL
    base_data_path = 'data'
    trashnet_url = 'https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip'

    # Download and extract dataset
    dataset_path = download_and_extract_trashnet(data_dir=base_data_path, url=trashnet_url)

    if not dataset_path:
        print("Dataset download/extract failed.")
        exit()

    # Preprocess dataset into training, validation, and test sets
    train_ds, val_ds, test_ds, class_names = prepare_dataset_for_training(
        raw_dataset_path=dataset_path,
        img_height=IMG_HEIGHT,
        img_width=IMG_WIDTH,
        batch_size=BATCH_SIZE
    )

    if not all([train_ds, val_ds, test_ds, class_names]):
        print("Dataset preparation failed.")
        exit()

    # Build the model
    model = build_transfer_learning_model(len(class_names), IMG_HEIGHT, IMG_WIDTH)

    # Train the model and plot training graphs
    history = train_model(model, train_ds, val_ds, EPOCHS, MODEL_SAVE_PATH)
    plot_training_history(history)

    # Load the best model saved by ModelCheckpoint
    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)

    # Evaluate the best model on test data
    evaluate_model(best_model, test_ds, class_names)

    print("Training and evaluation complete.")
