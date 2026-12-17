"""Generate train-only audio transcripts with Windows SAPI and Vosk."""

import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from vosk import Model, SetLogLevel

from final_training import CLASS_NAMES, SEED, load_splits
from preprocessing import MENTION_RE, URL_RE, clean_text
from voice_server import transcribe

SYNTHESIZE = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$directory = $env:VOICE_AUGMENTATION_WORK
$items = Get-Content -Raw -Encoding UTF8 (Join-Path $directory 'items.json') |
    ConvertFrom-Json
$speech = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speech.SelectVoice('Microsoft Irina Desktop')
    foreach ($item in $items) {
        $speech.SetOutputToWaveFile((Join-Path $directory "$($item.id).wav"))
        $speech.Speak($item.text)
        $speech.SetOutputToNull()
    }
} finally {
    $speech.Dispose()
}
"""


def main():
    train, val, test = load_splits(Path("data/dataset.csv"))
    known = set(pd.concat([train, val, test])["clean_text"])
    sample = train.groupby("target").sample(n=32, random_state=SEED)
    items = [
        {
            "id": index,
            "text": re.sub(
                r"\s+", " ", MENTION_RE.sub(" ", URL_RE.sub(" ", row.text))
            ).strip(),
        }
        for index, row in sample.iterrows()
    ]
    SetLogLevel(-1)
    model = Model(model_name="vosk-model-small-ru-0.22")
    accepted = []
    with TemporaryDirectory(prefix="topic4-tts-") as directory:
        work = Path(directory)
        (work / "items.json").write_text(
            json.dumps(items, ensure_ascii=False), encoding="utf-8"
        )
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                SYNTHESIZE,
            ],
            env={**os.environ, "VOICE_AUGMENTATION_WORK": directory},
            check=True,
        )
        for item in items:
            index = item["id"]
            audio = (work / f"{index}.wav").read_bytes()
            transcript = transcribe(model, audio)
            normalized = clean_text(transcript)
            original_tokens = set(sample.loc[index, "clean_text"].split())
            overlap = len(original_tokens.intersection(normalized.split()))
            if normalized in known or overlap < 0.55 * len(original_tokens):
                continue
            known.add(normalized)
            accepted.append(
                {
                    "source_index": index,
                    "text": transcript,
                    "label": CLASS_NAMES[sample.loc[index, "target"]],
                }
            )

    pd.DataFrame(accepted, columns=["source_index", "text", "label"]).to_csv(
        "data/voice_augmentation.csv", index=False, encoding="utf-8"
    )
    print(f"Accepted {len(accepted)} of {len(items)} synthesized examples.")


if __name__ == "__main__":
    main()
