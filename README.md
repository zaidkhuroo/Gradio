# Local Voice Bot (Whisper + FLAN-T5 + Gradio)

A fully local voice-based chatbot using **Whisper** for speech-to-text, **FLAN-T5-small** for text generation, and **gTTS** for text-to-speech.  
Runs without any external API keys.

## Features
- Local transcription via **openai-whisper**
- Local LLM via **google/flan-t5-small**
- Text-to-speech via **gTTS**
- Gradio UI with microphone input
- Predefined Q→A matching
- Fully local execution (except gTTS)

## Requirements
- Python 3.11
- FFmpeg installed
- CPU or GPU

## Setup Instructions (Windows)
### Install Python 3.11
https://www.python.org/downloads/release/python-3110/

### Virtual environment
py -3.11 -m venv venv
.\venv\Scripts\activate

### Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -U openai-whisper transformers sentencepiece gradio requests gTTS pydub

### FFmpeg
Install from https://ffmpeg.org/download.html

## Run
.\venv\Scripts\activate
python app.py

Go to:
http://127.0.0.1:7860

## Customize
Edit PREDEFINED_QA, WHISPER_SIZE, LLM_LOCAL_ID.

## Troubleshooting
pip install -U openai-whisper
pip install torch --index-url https://download.pytorch.org/whl/cpu

Add ffmpeg/bin to PATH.
