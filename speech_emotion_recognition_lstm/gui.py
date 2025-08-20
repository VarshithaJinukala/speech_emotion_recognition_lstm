import tkinter as tk
from tkinter import ttk
from tkinter import filedialog
from tensorflow.keras.models import load_model
import librosa
import numpy as np
import os
import pickle
import sounddevice as sd
import soundfile as sf
from PIL import Image, ImageTk
import threading
from preprocess import extract_features

model = load_model('models/speech_emotion_model.keras')
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

selected_file = None
recorded_file = "temp_recording.wav"

# ====== Auto-stop Recording Based on Silence =======
def record_audio():
    global selected_file
    fs = 16000
    duration = 10  # max length if silence not found
    silence_threshold = 0.01
    silence_duration = 2
    silence_samples = int(fs * silence_duration)

    clear_output()
    status_label.config(text="Recording... Speak now", fg="#0277BD")
    root.update()

    buffer = []
    silent_count = 0

    def callback(indata, frames, time, status):
        nonlocal buffer, silent_count, stream
        volume_norm = np.linalg.norm(indata)
        buffer.append(indata.copy())
        if volume_norm < silence_threshold:
            silent_count += frames
        else:
            silent_count = 0
        if silent_count >= silence_samples:
            stream.abort()

    stream = sd.InputStream(callback=callback, channels=1, samplerate=fs)
    stream.start()
    sd.sleep(int(duration * 1000))
    stream.stop()

    if buffer:
        recorded_data = np.concatenate(buffer, axis=0)
        sf.write(recorded_file, recorded_data, fs)
        selected_file = recorded_file
        status_label.config(text="Recording completed ✔️", fg="#558B2F")
        play_btn.config(state=tk.NORMAL)
    else:
        status_label.config(text="No audio detected!", fg="#C62828")

# ========== Play Audio Without Progress Bar ==========
def play_audio():
    if selected_file and os.path.exists(selected_file):
        data, fs = sf.read(selected_file, dtype='float32')
        sd.play(data, fs)
        sd.wait()
    else:
        status_label.config(text="No audio to play!", fg="#C62828")

# ===== Predict Emotion from Audio =====
def predict_emotion(file_path):
    try:
        features = extract_features(file_path)
        features = np.expand_dims(features, axis=0)
        features = np.expand_dims(features, axis=2)
        prediction = model.predict(features)
        predicted_class = np.argmax(prediction, axis=1)
        full_label = label_encoder.inverse_transform(predicted_class)[0]
        emotion = full_label.split('_')[-1]
        confidence = float(np.max(prediction)) * 100
        save_result(emotion, confidence)
        update_result_label(emotion.capitalize(), confidence)
    except Exception:
        result_label.config(text="Error predicting emotion. Please try again.", fg="#C62828")

def save_result(emotion, confidence):
    with open("results.txt", "a") as f:
        f.write(f"Predicted Emotion: {emotion.capitalize()}, Confidence: {confidence:.2f}%\n")

def upload_file():
    global selected_file
    file_path = filedialog.askopenfilename(filetypes=(("WAV Files", "*.wav"),))
    if file_path:
        clear_output()
        selected_file = file_path
        status_label.config(text="Audio file selected ✔️", fg="#558B2F")
        play_btn.config(state=tk.NORMAL)

def on_predict():
    if selected_file and os.path.exists(selected_file):
        predict_emotion(selected_file)
    else:
        result_label.config(text="No audio file found. Please upload or record.", fg="#C62828")

def clear_output():
    result_label.config(text="", fg="#333333")
    status_label.config(text="", fg="#333333")
    play_btn.config(state=tk.DISABLED)

def update_result_label(emotion_text, confidence):
    result_label.config(
        text=f"Predicted Emotion: {emotion_text}\nConfidence: {confidence:.2f}%",
        fg="#4E342E"
    )

# ========== GUI Setup ==========

root = tk.Tk()
root.title("Speech Emotion Recognition")
root.geometry("750x600")
root.resizable(True, True)

bg_image = Image.open("background.png")
bg_image = bg_image.resize((root.winfo_width(), root.winfo_height()), Image.Resampling.LANCZOS)
bg_photo = ImageTk.PhotoImage(bg_image)
bg_label = tk.Label(root, image=bg_photo)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

def update_background(event):
    bg_image = Image.open("background.png")
    bg_image = bg_image.resize((root.winfo_width(), root.winfo_height()), Image.Resampling.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_image)
    bg_label.config(image=bg_photo)
    bg_label.image = bg_photo

root.bind("<Configure>", update_background)

main_frame = tk.Frame(root, bg="#ffffff", bd=2, width=700, height=500)
main_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

title = tk.Label(main_frame, text="Speech Emotion Recognition", font=("Helvetica", 18, "bold"), bg="#ffffff", fg="#333333")
title.pack(pady=20)

button_frame = tk.Frame(main_frame, bg="#ffffff")
button_frame.pack(pady=20)

upload_btn = tk.Button(button_frame, text="Upload Audio File", command=upload_file,
                       bg="#A5D6A7", fg="#333333", font=("Arial", 12), width=20)
upload_btn.grid(row=0, column=0, padx=20)

or_label = tk.Label(button_frame, text="OR", font=("Arial", 14, "bold"), bg="#ffffff", fg="#666666")
or_label.grid(row=0, column=1)

record_btn = tk.Button(button_frame, text="Record Audio", command=record_audio,
                       bg="#90CAF9", fg="#333333", font=("Arial", 12), width=20)
record_btn.grid(row=0, column=2, padx=20)

# Play Button
play_btn = tk.Button(main_frame, text="Play Audio", command=play_audio,
                     bg="#FFE082", fg="#333333", font=("Arial", 12), width=22, state=tk.DISABLED)
play_btn.pack(pady=5)

# Predict Button
predict_btn = tk.Button(main_frame, text="Predict Emotion", command=on_predict,
                        bg="#FFCCBC", fg="#333333", font=("Arial", 14), width=22)
predict_btn.pack(pady=20)

status_label = tk.Label(main_frame, text="", font=("Arial", 12), bg="#ffffff")
status_label.pack()

result_label = tk.Label(main_frame, text="", font=("Arial", 14, "bold"), bg="#ffffff")
result_label.pack(pady=15)

# Start GUI
root.mainloop()
