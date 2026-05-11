import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Input, Dense, Flatten, LSTM, TimeDistributed, GlobalAveragePooling2D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam

def build_resnext_lstm_model(input_shape=(5, 224, 224, 3), num_classes=1):
    """
    Build a combined ResNeXt-LSTM model for deepfake detection.
    
    Args:
        input_shape: Tuple of (sequence_length, height, width, channels)
        num_classes: Number of output classes (1 for binary classification)
        
    Returns:
        Compiled Keras model
    """
    # Use ResNet50 as a base model (since pure ResNeXt is not available in keras)
    # In a production environment, you'd want to use actual ResNeXt via custom implementation
    # or libraries like timm in PyTorch
    
    # Define input shape for a sequence of frames
    sequence_input = Input(shape=input_shape)
    
    # Create base CNN model (pretrained on ImageNet)
    base_model = ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape[1:]
    )
    
    # Freeze early layers to prevent overfitting
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    # Apply TimeDistributed wrapper to process each frame independently
    encoded_frames = TimeDistributed(base_model)(sequence_input)
    encoded_frames = TimeDistributed(GlobalAveragePooling2D())(encoded_frames)
    
    # Apply LSTM to capture temporal dynamics across frames
    encoded_sequence = LSTM(256, return_sequences=True)(encoded_frames)
    encoded_sequence = LSTM(128)(encoded_sequence)
    
    # Add dense layers for classification
    x = Dense(64, activation='relu')(encoded_sequence)
    outputs = Dense(num_classes, activation='sigmoid')(x)
    
    # Create and compile the model
    model = Model(inputs=sequence_input, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def save_model(model, filepath='deepfake_model.h5'):
    """Save the model to a file."""
    model.save(filepath)
    print(f"Model saved to {filepath}")

def load_deepfake_model(filepath='deepfake_model.h5'):
    """Load the model from a file."""
    if os.path.exists(filepath):
        return load_model(filepath)
    else:
        print(f"Model file {filepath} not found. Building a new model.")
        model = build_resnext_lstm_model()
        save_model(model, filepath)
        return model

# Example usage for training (would be removed in production)
if __name__ == "__main__":
    # This is just placeholder code for demonstration
    # In a real scenario, you would load your dataset and train the model
    
    model = build_resnext_lstm_model()
    print(model.summary())
    
    # Example training data (random)
    X_train = np.random.random((10, 5, 224, 224, 3))
    y_train = np.random.randint(0, 2, (10, 1))
    
    # Train for a few epochs
    model.fit(X_train, y_train, epochs=3, batch_size=2)
    
    # Save the model
    save_model(model)