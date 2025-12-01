#!/usr/bin/env python3
"""
alex_pi_zero2w.py
Run on Raspberry Pi Zero 2 W.

Features:
- Local Whisper (tiny) for STT
- Soft wake via short chunk transcription ("alex")
- Conversation mode: respond to utterances, end session after 40s inactivity
- Tool-calling: model can call `take_photo` -> script captures camera image
- TTS with OpenAI audio.speech -> saved WAV -> played with aplay
- Uses arecord/aplay for robust audio capture/playback on Pi

Requirements:
- set OPENAI_API_KEY env var
- ffmpeg installed
- pip packages: openai, openai-whisper, numpy, soundfile, opencv-python-headless
"""

import os
import time
import tempfile
import wave
import subprocess
import base64
from pathlib import Path

import numpy as np
import whisper
import cv2
import soundfile as sf
from openai import OpenAI

# ---------- CONFIG ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY environment variable")

client = OpenAI(api_key=OPENAI_API_KEY)

# STT local model (use "tiny" on Pi Zero 2 W for speed)
WHISPER_MODEL = "tiny"

CHAT_MODEL = "gpt-4.1-mini"  # change if you want
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICE = "alloy"

WAKE_WORD = "alex"
WAKE_CHUNK_SECONDS = 2.5

SESSION_INACTIVITY_TIMEOUT = 40.0
FRAME_SECONDS = 0.5
ENERGY_THRESHOLD = 800.0
UTTERANCE_SILENCE_SECONDS = 1.0
MAX_UTTERANCE_SECONDS = 25.0

SYSTEM_PROMPT = (
    "You are Alex, a short and helpful voice assistant running on a Raspberry Pi. "
    "You may call a 'take_photo' tool when asked to look at the camera image."
)

CAM_INDEX = 0
AUDIO_DEVICE = None

# ---------- GLOBALS ----------
whisper_model = whisper.load_model(WHISPER_MODEL)
print(f"[startup] Whisper model '{WHISPER_MODEL}' loaded")


# ---------- UTIL: arecord/aplay wrappers ----------
def record_to_wav(path: Path, seconds: float, rate: int = 16000, channels: int = 1):
    """Use arecord to capture audio to WAV (mono 16-bit)."""
    cmd = [
        "arecord",
        "-f", "cd",
        "-r", str(rate),
        "-c", str(channels),
        "-d", str(int(seconds)),
        "-t", "wav",
        "-q",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def play_wav_with_aplay(path: Path):
    """Play WAV via aplay (ALSA)."""
    cmd = ["aplay", "-q", str(path)]
    subprocess.run(cmd, check=True)


# ---------- AUDIO ENERGY ----------
def wav_rms_energy(path: Path) -> float:
    """Compute RMS energy of WAV file."""
    try:
        data, _ = sf.read(str(path))
        if data.size == 0:
            return 0.0
        if data.ndim > 1:
            data = data.mean(axis=1)
        return float(np.sqrt(np.mean(np.square(data))))
    except Exception:
        return 0.0


# ---------- CAMERA ----------
def capture_camera_image(path: Path, cam_index: int = CAM_INDEX):
    """Capture one frame using OpenCV and save as JPEG."""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera (index {cam_index})")

    frame = None
    for _ in range(5):  # warm-up frames
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Failed to capture frame from camera")

    cap.release()
    cv2.imwrite(str(path), frame)


# ---------- STT ----------
def transcribe_whisper(path: Path) -> str:
    """Transcribe a WAV file using local Whisper."""
    result = whisper_model.transcribe(str(path), fp16=False)
    return result.get("text", "").strip()


# ---------- Chat + tool-calling ----------
def chat_with_camera_tool(user_text: str) -> str:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "take_photo",
                "description": "Capture an image from the camera and analyze it",
                "parameters": {
                    "type": "object",
                    "properties": {"reason": {"type": "string"}},
                    "required": ["reason"],
                },
            },
        }
    ]

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        tools=tools,
        tool_choice="auto",
    )

    msg = resp.choices[0].message

    # No tool call → return normal response
    if not msg.tool_calls:
        return msg.content

    # Tool call exists but not take_photo → ignore
    if not any(call.function.name == "take_photo" for call in msg.tool_calls):
        return msg.content

    # Tool call → capture photo → second pass
    with tempfile.TemporaryDirectory() as td:
        imgp = Path(td) / "snap.jpg"
        capture_camera_image(imgp)

        with open(imgp, "rb") as f:
            b64 = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

        final = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": b64}},
                    ],
                },
            ],
        )

        return final.choices[0].message.content


# ---------- TTS ----------
def tts_and_play(text: str):
    """Synthesize speech via OpenAI and play via aplay."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "reply.wav"

        with client.audio.speech.with_streaming_response.create(
            model=TTS_MODEL,
            voice=TTS_VOICE,
            input=text,
        ) as response:
            response.stream_to_file(str(out))

        play_wav_with_aplay(out)


# ---------- WAKE WORD ----------
def detect_wake_chunk() -> str:
    """Record small wake chunk and check if wake word exists."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "wake.wav"
        record_to_wav(p, WAKE_CHUNK_SECONDS)

        try:
            txt = transcribe_whisper(p)
        except Exception as e:
            print("[wake] whisper failed:", e)
            return ""

    print("[wake chunk]", txt)
    return txt if WAKE_WORD in txt.lower() else ""


# ---------- UTTERANCE RECORDING ----------
def record_utterance_by_energy(
    max_total_seconds=MAX_UTTERANCE_SECONDS,
    frame_seconds=FRAME_SECONDS,
    energy_threshold=ENERGY_THRESHOLD,
    utterance_silence_seconds=UTTERANCE_SILENCE_SECONDS,
):
    """Record utterance using simple energy-based VAD."""
    frames = []
    start_time = time.time()
    last_active = time.time()
    in_speech = False
    silence_accum = 0.0

    while True:
        if time.time() - start_time > max_total_seconds:
            break

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "block.wav"
            record_to_wav(p, frame_seconds)

            data, _ = sf.read(str(p), dtype="int16")
            if data.ndim > 1:
                mono = data.mean(axis=1)
            else:
                mono = data

            block_energy = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0

            if block_energy > energy_threshold:
                frames.append(mono.astype(np.int16))
                in_speech = True
                last_active = time.time()
                silence_accum = 0.0
            else:
                if in_speech:
                    silence_accum += frame_seconds
                    if silence_accum >= utterance_silence_seconds:
                        break

        if time.time() - last_active > SESSION_INACTIVITY_TIMEOUT:
            return None

    if not frames:
        return None

    return np.concatenate(frames, axis=0)


# ---------- CONVERSATION SESSION ----------
def conversation_session(initial_text: str | None):
    print("[session] started")
    last_speech_time = time.time()

    if initial_text:
        print("[You initial]", initial_text)
        answer = chat_with_camera_tool(initial_text)
        print("[Alex]", answer)
        tts_and_play(answer)
        last_speech_time = time.time()

    while True:
        if time.time() - last_speech_time > SESSION_INACTIVITY_TIMEOUT:
            print("[session] ended due to inactivity")
            break

        utterance = record_utterance_by_energy()
        if utterance is None:
            continue

        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "query.wav"

            with wave.open(str(q), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(utterance.tobytes())

            try:
                text = transcribe_whisper(q)
            except Exception as e:
                print("[session] whisper failed:", e)
                continue

        if text.strip():
            print("[You]", text)
            last_speech_time = time.time()

            answer = chat_with_camera_tool(text)
            print("[Alex]", answer)
            tts_and_play(answer)

            last_speech_time = time.time()


# ---------- MAIN LOOP ----------
def main_loop():
    print("=== Alex on Raspberry Pi Zero 2 W ===")
    print("Listening for wake word (say 'Alex')...")

    try:
        while True:
            wake_txt = detect_wake_chunk()
            if not wake_txt:
                continue

            lower = wake_txt.lower()
            idx = lower.find(WAKE_WORD)
            after = wake_txt[idx + len(WAKE_WORD):].strip(" ,.?")

            initial = after if after else None
            conversation_session(initial)

            print("[main] back to idle (waiting for wake)")
    except KeyboardInterrupt:
        print("Exiting...")


if __name__ == "__main__":
    main_loop()
