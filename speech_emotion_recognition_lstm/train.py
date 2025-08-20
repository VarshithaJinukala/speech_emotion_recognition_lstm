import numpy as np 
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from preprocess import load_data, encode_labels
import pickle
from tensorflow.keras.utils import to_categorical  # Import the function for one-hot encoding
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# Load and preprocess the data
dataset_path = r"C:\Users\AKHILA THOTLA\Downloads\speech_emotion_recognition_lstm (1)\archive (1)\TESS Toronto emotional speech set data"  # Change to your dataset path
X, y = load_data(dataset_path)

# Encode the labels (emotions)
y_encoded, label_encoder = encode_labels(y)

# One-hot encode the labels
y_encoded = to_categorical(y_encoded)  # This will make the labels (32,) into (32, 14)

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Reshape the input data to fit the LSTM model's input shape (samples, time steps, features)
X_train = np.expand_dims(X_train, axis=2)
X_test = np.expand_dims(X_test, axis=2)

# Define the LSTM model
model = models.Sequential()

# Add LSTM layers
model.add(layers.LSTM(256, activation='relu', return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(layers.BatchNormalization())  # Add batch normalization
model.add(layers.LSTM(128, activation='relu'))
model.add(layers.BatchNormalization())  # Add batch normalization

# Dropout layer for regularization
model.add(layers.Dropout(0.7))  # Increased dropout to prevent overfitting

# Dense layers
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(len(label_encoder.classes_), activation='softmax'))  # Output layer for classification

# Compile the model with a lower learning rate using Adam optimizer
optimizer = Adam(learning_rate=0.0001)  # Using a lower learning rate to help convergence
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

# Set early stopping to avoid overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model with more epochs and early stopping
history = model.fit(X_train, y_train, epochs=100, batch_size=64, validation_data=(X_test, y_test), callbacks=[early_stopping])

# Save the trained model
model.save('models/speech_emotion_model.keras')

# Save the label encoder
with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f'Accuracy: {accuracy * 100:.2f}%')

# Visualization of Accuracy and Loss graphs
# Plot Accuracy
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Show the plots
plt.tight_layout()
plt.show()
