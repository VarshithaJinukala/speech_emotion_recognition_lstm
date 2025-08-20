import os
import librosa
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder

# Function to load and extract features from the dataset
def load_data(dataset_path):
    X = []
    y = []
    
    # Traverse through each subfolder (emotion folders) in the dataset path
    for emotion in os.listdir(dataset_path):
        emotion_path = os.path.join(dataset_path, emotion)
        
        if os.path.isdir(emotion_path):
            # Loop through each audio file in the emotion folder
            for file in os.listdir(emotion_path):
                if file.endswith('.wav'):  # Only process .wav files
                    file_path = os.path.join(emotion_path, file)
                    
                    # Extract features from the audio file
                    features = extract_features(file_path)
                    X.append(features)
                    y.append(emotion)  # Append the corresponding emotion label
    
    # Convert the feature list and labels into numpy arrays
    X = np.array(X)
    y = np.array(y)
    
    return X, y

# Function to extract MFCC features from an audio file
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)  # Load the audio file
    
    # Extract MFCC (Mel-frequency cepstral coefficients) features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Take the mean of the MFCC features across the time axis (axis=1)
    mfcc = np.mean(mfcc, axis=1)
    
    return mfcc

# Function to encode labels (emotion names) into numerical values
def encode_labels(y):
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)  # Convert labels into numerical values
    return y_encoded, label_encoder
