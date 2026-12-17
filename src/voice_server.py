"""HTTP endpoint that transcribes and classifies Telegram audio."""

import json
import os
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from vosk import KaldiRecognizer, Model, SetLogLevel

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16_000
UPLOAD_LIMIT = 20 * 1024 * 1024
CLASS_NAMES = ("clickbait", "spam")
DISPLAY_NAMES = {"clickbait": "Кликбейт", "spam": "Спам"}


def audio_to_pcm(audio):
    process = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=audio,
        capture_output=True,
        timeout=90,
        check=True,
    )
    return process.stdout


def transcribe(model, audio):
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    segments = []
    pcm = audio_to_pcm(audio)
    for offset in range(0, len(pcm), 8000):
        if recognizer.AcceptWaveform(pcm[offset : offset + 8000]):
            segments.append(json.loads(recognizer.Result())["text"])
    segments.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(segment for segment in segments if segment)


def load_classifier(directory, selected):
    if selected == "tfidf":
        model = joblib.load(directory / "text_model.joblib")

        def predict(text):
            return model.predict_proba([clean_text(text)])[0]

    elif selected == "cnn":
        import torch

        from train_rnn_cnn_ensemble import CNNClassifier, encode

        checkpoint = torch.load(
            directory / "text_cnn.pt", map_location="cpu", weights_only=True
        )
        vocabulary = checkpoint["vocabulary"]
        model = CNNClassifier(len(vocabulary), embed_dim=64, n_filters=64)
        model.load_state_dict(checkpoint["state"])
        model.eval()

        def predict(text):
            tokens = torch.tensor([encode(clean_text(text), vocabulary)])
            with torch.inference_mode():
                return model(tokens).softmax(dim=1)[0].tolist()

    elif selected == "bert":
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        tokenizer = AutoTokenizer.from_pretrained(directory / "text_bert")
        model = AutoModelForSequenceClassification.from_pretrained(
            directory / "text_bert"
        )
        model.eval()

        def predict(text):
            inputs = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=48
            )
            with torch.inference_mode():
                return model(**inputs).logits.softmax(dim=1)[0].tolist()

    else:
        raise ValueError(f"Unknown classifier: {selected}")
    return predict


@asynccontextmanager
async def lifespan(app):
    directory = Path(os.getenv("CLASSIFIER_DIR", ROOT / "results" / "final"))
    metrics = json.loads(
        (directory / "final_metrics.json").read_text(encoding="utf-8")
    )
    app.state.selected = metrics["selected"]
    app.state.classify = load_classifier(directory, app.state.selected)
    SetLogLevel(-1)
    model_path = os.getenv("VOSK_MODEL_PATH")
    app.state.asr = (
        Model(model_path)
        if model_path
        else Model(model_name="vosk-model-small-ru-0.22")
    )
    yield


app = FastAPI(title="Telegram voice classification", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.selected}


@app.post("/classify")
def classify(request: Request, audio: UploadFile = File(...)):
    payload = audio.file.read(UPLOAD_LIMIT + 1)
    if len(payload) > UPLOAD_LIMIT:
        raise HTTPException(413, "Аудиофайл слишком большой.")
    if not payload:
        raise HTTPException(422, "Аудиофайл пуст.")

    try:
        transcript = transcribe(request.app.state.asr, payload)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, "Не удалось декодировать аудио.") from error
    if not transcript:
        raise HTTPException(422, "Речь в сообщении не распознана.")

    probabilities = request.app.state.classify(transcript)
    index = max(range(len(CLASS_NAMES)), key=probabilities.__getitem__)
    label = CLASS_NAMES[index]
    return {
        "label": label,
        "category": DISPLAY_NAMES[label],
        "transcript": transcript,
        "confidence": float(probabilities[index]),
    }
