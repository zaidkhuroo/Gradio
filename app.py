# app.py — Gradio voice-bot scaffold (fully local: Whisper ASR + local Flan-T5 LLM)
# - Local ASR: openai-whisper (PyTorch)
# - Local LLM: google/flan-t5-small (transformers)
#
# Requirements (run inside your venv):
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install -U openai-whisper transformers sentencepiece gradio requests gTTS pydub
# Ensure ffmpeg is installed and on PATH.
#
# Run:
# python app.py

import os
import re
import tempfile
import difflib
from gtts import gTTS
import gradio as gr

# Whisper (OpenAI) for local transcription
try:
    import whisper
except Exception as e:
    raise RuntimeError("Please install openai-whisper and torch (pip install -U openai-whisper torch).") from e

# Local LLM (transformers)
try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
except Exception as e:
    raise RuntimeError("Please install transformers and torch (pip install -U transformers torch).") from e

# -----------------------
# Config
# -----------------------
WHISPER_SIZE = "small"            # options: tiny, base, small, medium, large (pick based on resources)
LLM_LOCAL_ID = "google/flan-t5-small"
MATCH_CUTOFF = 0.6                # higher -> stricter matching
MAX_MATCHES = 1

# -----------------------
# Predefined Q -> A map
# -----------------------
PREDEFINED_QA = {
    "what should we know about your life story in a few sentences": (
        "I grew up in Srinagar, where I learned early on how much I enjoy building things that solve real problems. "
        "I later studied computer science and started experimenting with small AI and voice-based projects, which "
        "helped me understand how technology can feel genuinely helpful to people. My journey has mostly been about "
        "learning by doing, staying curious, and trying to improve a bit every day. Would you like to know more?"
    ),

    "what's your #1 superpower": (
        "My strongest superpower is taking messy, unclear problems and breaking them down into simple, actionable steps. "
        "I stay calm when things are ambiguous, and I focus on finding practical paths forward rather than getting stuck "
        "in complexity. It helps me deliver results consistently even when the starting point isn’t obvious. "
        "Would you like to know more?"
    ),

    "what are the top 3 areas you'd like to grow in": (
        "First, I want to get better at deploying AI systems in production with strong reliability and observability. "
        "Second, I want to deepen my skills in prompt engineering, fine-tuning, and improving model behavior. "
        "Third, I want to grow into leadership—managing small teams, mentoring others, and driving end-to-end projects. "
        "Would you like to know more?"
    ),

    "what misconception do your coworkers have about you": (
        "People sometimes think I’m quiet or reserved, but the truth is I like listening first so I can understand the "
        "problem fully before speaking. Once I have clarity, I’m very proactive and I communicate directly and openly. "
        "That initial calmness can look like shyness, but it’s really just how I stay focused. Would you like to know more?"
    ),

    "how do you push your boundaries and limits": (
        "I push myself by setting small, time-boxed challenges that intentionally stretch my abilities. "
        "Instead of waiting for perfect conditions, I build a quick version, test it in the real world, and iterate "
        "based on what I learn. It keeps me growing steadily without burning out. Would you like to know more?"
    ),
}

NORMALIZED_QS = {re.sub(r"[^\w\s]", "", k).lower(): v for k, v in PREDEFINED_QA.items()}

# Preset questions displayed as clickable buttons
PRESET_QUESTIONS = [
    "What should we know about your life story in a few sentences?",
    "What’s your #1 superpower?",
    "What are the top 3 areas you’d like to grow in?",
    "What misconception do your coworkers have about you?",
    "How do you push your boundaries and limits?"
]

# -----------------------
# Load models (once)
# -----------------------
print(f"Loading Whisper model '{WHISPER_SIZE}' (this may take a moment)...")
ASR_MODEL = whisper.load_model(WHISPER_SIZE)
print("Whisper loaded.")

print(f"Loading local LLM '{LLM_LOCAL_ID}' (this may take a moment)...")
tokenizer = AutoTokenizer.from_pretrained(LLM_LOCAL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(LLM_LOCAL_ID)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("Local LLM loaded. Device:", device)

# -----------------------
# Helpers
# -----------------------
def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

def match_predefined_answer(transcript: str):
    normalized = normalize_text(transcript)
    if not normalized:
        return None
    keys = list(NORMALIZED_QS.keys())
    matches = difflib.get_close_matches(normalized, keys, n=MAX_MATCHES, cutoff=MATCH_CUTOFF)
    if matches:
        return NORMALIZED_QS[matches[0]]
    for k in keys:
        if k in normalized or normalized in k:
            return NORMALIZED_QS[k]
    return None

# -----------------------
# ASR (local Whisper)
# -----------------------
def transcribe_audio_local(audio_file_path: str) -> str:
    """Transcribe locally using openai-whisper."""
    try:
        result = ASR_MODEL.transcribe(audio_file_path)
        text = result.get("text", "").strip()
        return text
    except Exception as e:
        raise RuntimeError(f"Local transcription failed: {e}") from e

# -----------------------
# Local generation (flan-t5-small)
# -----------------------
def generate_reply_local(prompt: str, system_persona: str) -> str:
    input_text = f"Persona:\n{system_persona}\n\nUser: {prompt}\nAssistant:"
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        num_beams=4,
        early_stopping=True,
    )
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    return decoded.strip()

# -----------------------
# TTS (gTTS)
# -----------------------
def text_to_speech(text: str, lang: str = "en") -> str:
    tts = gTTS(text=text, lang=lang)
    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp_name = tmp.name
    tmp.close()
    tts.save(tmp_name)
    return tmp_name

# -----------------------
# Persona
# -----------------------
DEFAULT_PERSONA = (
    "You are a concise, professional AI assistant representing the applicant."
    " Answer in first person as the applicant would. Keep tone friendly, humble, and direct."
    " When asked about life story, provide 2-3 short sentences. For strengths and growth areas, list them clearly."
)

# -----------------------
# Handlers
# -----------------------
def handle_voice_input(audio, selected_question: str):
    """
    Behavior:
    - If audio is present: transcribe and use transcription.
    - If audio is None but selected_question is provided: use the selected_question as the transcript/prompt (text-only flow).
    - If neither present: return an error message in transcript output.
    """
    if audio is None and (not selected_question or not selected_question.strip()):
        return "", "[No audio or preset question provided] Please record a question or click a preset.", None

    # Determine transcript: prefer audio transcription if audio was provided
    transcript = ""
    if audio:
        audio_path = audio if isinstance(audio, str) else getattr(audio, "name", None)
        if not audio_path:
            return "", "[Transcription error] invalid audio input", None
        try:
            transcript = transcribe_audio_local(audio_path)
        except Exception as e:
            transcript = f"[Transcription error] {e}"
            return transcript, transcript, None
    else:
        # use selected question directly as transcript/prompt
        transcript = selected_question.strip()

    # Attempt to match predefined short answers first
    predefined = match_predefined_answer(transcript)
    if predefined:
        reply = predefined
    else:
        try:
            reply = generate_reply_local(transcript, DEFAULT_PERSONA)
        except Exception as e:
            reply = f"[Generation error] {e}"

    try:
        audio_file = text_to_speech(reply)
    except Exception:
        audio_file = None
    return transcript, reply, audio_file

# -----------------------
# UI (audio-only input + preset question buttons)
# -----------------------
with gr.Blocks() as demo:
    gr.Markdown("# Voice-bot demo — Stage 1 assessment scaffold (local, audio-only)")
    gr.Markdown(
        "Record a question with the microphone and click **Ask (voice)**. "
        "You may also refer to the preset questions listed below and read them aloud while recording."
    )

    with gr.Row():
        with gr.Column(scale=2):
            mic = gr.Audio(sources=["microphone"], type="filepath",
                           label="Record your question (microphone)", format="wav")
            btn = gr.Button("Ask (voice)")

            # No preset question selection — keep hidden state blank always
            selected_state = gr.State(value="")

        with gr.Column(scale=2):
            transcript_out = gr.Textbox(label="Transcript", interactive=False)
            reply_out = gr.Textbox(label="Bot reply (text)", interactive=False)
            audio_out = gr.Audio(label="Bot reply (audio)", type="filepath", autoplay=True)

    # Display preset questions as bullet list (not buttons)
    gr.Markdown("### Preset questions (for reference)")
    gr.Markdown("""
- What should we know about your life story in a few sentences?  
- What’s your #1 superpower?  
- What are the top 3 areas you’d like to grow in?  
- What misconception do your coworkers have about you?  
- How do you push your boundaries and limits?  
""")

    btn.click(
        fn=handle_voice_input,
        inputs=[mic, selected_state],   # selected_state stays empty
        outputs=[transcript_out, reply_out, audio_out]
    )

    gr.Markdown("---\nNotes: this runs fully locally (no HF API token required). Edit PREDEFINED_QA to change fixed answers.")

if __name__ == "__main__":
    demo.launch()
