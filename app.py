import gradio as gr
import numpy as np
import keras
import nltk
import tensorflow
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
from keras.preprocessing.text import one_hot

# Load the trained model
model = load_model("tweet_lstm_weights.h5")

# Parameters (must match training)
vocab_size = 10000
sentence_length = 20

# Preprocessing function
def preprocess_text(text):
    one_hot_rep = [one_hot(text, vocab_size)]
    return pad_sequences(one_hot_rep, maxlen=sentence_length, padding='pre')


def predict_sentiment(audio_text):
    # audio_text comes as recognized speech
    processed = preprocess_text(audio_text)
    pred = model.predict(processed)
    label = np.argmax(pred, axis=1)[0]

    classes = {0: "Negative", 1: "Neutral", 2: "Positive"}
    result = classes[label]

    return f"The sentiment is: {result}"


with gr.Blocks() as demo:
    gr.Markdown("## 🎤 Voice Sentiment Analyzer (LSTM Model)")

    # Voice input
    voice_input = gr.Audio(source="microphone", type="filepath")

    # Convert speech → text
    text_output = gr.Textbox(label="Recognized Text")
    prediction = gr.Textbox(label="Prediction")


    # Pipeline
    def speech_to_prediction(audio):
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)

        # Predict
        result = predict_sentiment(text)
        return text, result


    voice_input.change(fn=speech_to_prediction, inputs=voice_input, outputs=[text_output, prediction])

demo.launch()
