# RubySpeech — Automatic Speech Recognition in Pure Ruby

> **Projet de Fin d'Études** — LLM-Assisted Design of an ASR Pipeline for Automatic Speech Recognition

A complete ASR system built entirely in Ruby with **zero gem dependencies**, featuring a custom GMM-HMM acoustic model, a 4-gram language model with Kneser-Ney smoothing, a native C extension for 10× speedup, and pre-trained Vosk/Kaldi DNN-HMM integration — all wrapped in a sleek web GUI for live microphone recognition.

![Ruby](https://img.shields.io/badge/Ruby-3.0%2B-red?logo=ruby)
![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20Gems-brightgreen)
![License](https://img.shields.io/badge/License-Unlicense-blue)

---

## Features

- **Custom GMM-HMM Acoustic Model** — Trained from scratch using Baum-Welch EM (3-state left-to-right HMMs, up to 16 Gaussian mixtures)
- **4-gram Language Model** — Kneser-Ney smoothing, 50K vocabulary, binary fast-loading format
- **Native C Extension** — AVX2 + OpenMP accelerated MFCC, GMM, and Viterbi (10× faster)
- **Vosk DNN-HMM Integration** — Pre-trained Kaldi nnet3 chain model via Ruby Fiddle (FFI), zero gems
- **Two-Pass Rescoring** — Vosk N-best + custom LM rescoring for improved accuracy
- **Web GUI** — Dark-themed browser interface with live waveform, microphone recording, file upload
- **Pure Ruby stdlib** — No RubyGems required

---

## Demo — Web GUI

The web GUI provides:
- Live **microphone recording** with real-time waveform visualization
- **File upload** recognition (WAV, FLAC, WebM, MP3)
- **Mode toggle**: Vosk only vs. Vosk + LM rescoring
- Recognition history with timing stats

---

## Quick Start

### 1. Prerequisites

| Requirement | Notes |
|-------------|-------|
| **Ruby 3.0+** | Tested on 3.0 – 3.4 |
| **ffmpeg** | For audio decoding (`choco install ffmpeg` on Windows, `brew install ffmpeg` on macOS) |
| **Vosk model** | Download [vosk-model-small-en-us-0.15](https://alphacephei.com/vosk/models) (~40 MB) |
| **Vosk library** | Download `libvosk` from [Vosk releases](https://github.com/alphacep/vosk-api/releases) |

### 2. Setup Vosk (required for web GUI)

> **Note:** The Vosk model and native library are **not included** in this repository (too large for Git). You must download them manually before running the web server.

1. **Download the Vosk model** (~40 MB):
   - Get [vosk-model-small-en-us-0.15](https://alphacephei.com/vosk/models)
   - Extract to: `models/vosk/vosk-model-small-en-us-0.15/`

2. **Download the Vosk native library**:
   - Get from [Vosk releases](https://github.com/alphacep/vosk-api/releases)
   - **Windows**: extract `vosk-win64-*.zip` contents into `ext/vosk/vosk-win64-0.3.45/`
   - **Linux**: place `libvosk.so` in `ext/vosk/`
   - **macOS**: place `libvosk.dylib` in `ext/vosk/`

### 3. (Optional) Train the Language Model

If you want LM rescoring (improves accuracy):

```bash
# Download LibriSpeech LM corpus into data/text_corpus/
# Then train:
ruby bin/train_language_model.rb --order=4 --max=500000

# Convert to binary for fast loading:
ruby bin/convert_lm_to_binary.rb
```

The trained LM will be saved to `models/trained/language/ngram.bin.lm`.

### 4. Start the Web Server

```bash
cd ruby_speech
ruby bin/asr_server.rb
```

Then open **http://localhost:8080** in your browser.

Options:
```bash
ruby bin/asr_server.rb --port=3000    # Custom port
ruby bin/asr_server.rb --no-lm        # Skip LM loading (faster startup)
```

---

## Command-Line Usage

```bash
# Recognize from a file (Vosk)
ruby bin/recognize_vosk.rb --file=path/to/audio.wav

# Recognize from microphone (Vosk)
ruby bin/recognize_vosk_mic.rb

# Recognize with custom GMM-HMM (requires training)
ruby bin/recognize.rb --file=path/to/audio.wav
ruby bin/recognize.rb   # live microphone
```

---

## Experiments & Results

| # | System | Dataset | WER | Accuracy |
|---|--------|---------|-----|----------|
| 1 | Custom GMM-HMM | FSDD single-speaker | **0%** | **100%** |
| 2 | Custom GMM-HMM | FSDD multi-speaker | **1.3%** | **98.7%** |
| 3 | Custom GMM-HMM | AN4 connected speech | — | **82.3%** |
| 4 | Custom GMM-HMM | LibriSpeech | 98.5% | 1.5% |
| 5 | Vosk DNN-HMM | LibriSpeech | 15.9% | 84.1% |
| **6** | **Vosk + Our 4-gram LM** | **LibriSpeech** | **15.0%** | **85.0%** |

Run experiments:
```bash
ruby bin/exp4_librispeech.rb --skip-train
ruby bin/exp5_vosk_librispeech.rb
ruby bin/exp6_vosk_rescore.rb
```

---

## Architecture

### Two-Pass Pipeline (Vosk + LM Rescoring)

```
 Audio Input (mic / file)
        │
        ▼
 ┌─────────────┐     ┌────────────────┐
 │  Audio I/O   │ ──▶ │  ffmpeg decode  │   16kHz mono PCM
 └─────────────┘     └───────┬────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │  Vosk DNN-HMM       │   Pass 1: Kaldi nnet3
                   │  (via Ruby Fiddle)  │   → N-best hypotheses
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │  4-gram LM Rescore  │   Pass 2: Kneser-Ney
                   │  S = (1−λ)·P_vosk   │   λ = 0.8
                   │    + λ·P_lm         │
                   └──────────┬──────────┘
                              │
                              ▼
                       Recognized Text
```

### Custom GMM-HMM Pipeline

```
 Audio → MFCC (39-dim) → Viterbi Decoder → Text
                              ▲     ▲
                 CMU Dict ────┘     └──── 4-gram LM
               (word→phones)         (Kneser-Ney)
                              ▲
                    GMM-HMM Acoustic Model
                    (3-state HMM per phone)
```

---

## Project Structure

```
ruby_speech/
├── bin/                          # Executables
│   ├── asr_server.rb             #   Web GUI server (port 8080)
│   ├── recognize_vosk.rb         #   Vosk file recognition
│   ├── recognize_vosk_mic.rb     #   Vosk live microphone
│   ├── recognize.rb              #   Custom GMM-HMM recognition
│   ├── train_acoustic_model.rb   #   Train GMM-HMM
│   ├── train_language_model.rb   #   Train N-gram LM
│   └── exp*.rb                   #   Experiment scripts
├── lib/                          # Core library
│   ├── features/mfcc.rb          #   MFCC extraction
│   ├── acoustic_model/           #   GMM, HMM, Trainer
│   ├── language_model/ngram.rb   #   N-gram LM
│   ├── decoder/viterbi_decoder.rb#   Viterbi beam search
│   ├── vosk/vosk_ffi.rb          #   Vosk FFI bindings
│   └── dictionary/               #   CMU dict loader
├── ext/
│   ├── ruby_speech_native/       #   C extension (AVX2 + OpenMP)
│   └── vosk/                     #   Vosk shared library (gitignored)
├── web/
│   └── index.html                #   Browser GUI
├── config/
│   └── default.yml               #   All parameters
├── data/                         #   Datasets (gitignored, download separately)
│   ├── audio/                    #   LibriSpeech, FSDD, AN4
│   ├── dictionary/cmudict.dict   #   CMU pronunciation dictionary (tracked)
│   └── text_corpus/              #   LM training text
├── models/                       #   Trained models (gitignored)
│   ├── vosk/                     #   Pre-trained Vosk model
│   └── trained/                  #   Custom GMM-HMM + LM
├── docs/                         #   Documentation
└── results/                      #   Experiment outputs
```

---

## Training

### Acoustic Model (Custom GMM-HMM)

```bash
ruby bin/train_acoustic_model.rb \
  --dataset=librispeech \
  --max=500 \
  --workers=4
```

Training process: Load dictionary → Load audio → Extract MFCC → Flat-start init → Baum-Welch EM → Gaussian splitting (1→2→4→8) → Save model.

### Language Model (4-gram Kneser-Ney)

```bash
ruby bin/train_language_model.rb \
  --order=4 \
  --max=500000
```

---

## Configuration

All parameters in `config/default.yml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `audio.sample_rate` | 16000 | Sample rate (Hz) |
| `mfcc.num_cepstra` | 13 | Cepstral coefficients (×3 with deltas = 39) |
| `mfcc.frame_size` | 0.025 | Window size (25 ms) |
| `acoustic_model.num_states` | 3 | HMM states per phoneme |
| `language_model.order` | 4 | N-gram order |
| `language_model.smoothing` | kneser_ney | Smoothing method |
| `decoder.beam_width` | 1e-50 | Viterbi beam pruning |
| `decoder.lm_weight` | 1.0 | LM scaling factor |

---

## Building the C Extension (Optional, 10× Speedup)

```bash
cd ext/ruby_speech_native
ruby extconf.rb
make
```

Requires a C compiler with AVX2 and OpenMP support (GCC, Clang, or MSVC).

---

## Dataset Setup

### LibriSpeech

1. Download from https://www.openslr.org/12/ (`train-clean-100`, ~6.3 GB)
2. Extract to `data/audio/librispeech/train-clean-100/`

### LM Text Corpus

1. Download `librispeech-lm-norm.txt.gz` from https://www.openslr.org/11/ (4.6 GB)
2. Place in `data/text_corpus/`

### Vosk Model

1. Download [vosk-model-small-en-us-0.15](https://alphacephei.com/vosk/models) (~40 MB)
2. Extract to `models/vosk/vosk-model-small-en-us-0.15/`

### Vosk Library

1. Download from [Vosk releases](https://github.com/alphacep/vosk-api/releases)
2. Extract to `ext/vosk/`

---

## How It Works

### MFCC Feature Extraction
Pre-emphasis → Framing (25ms/10ms) → Hamming window → FFT (512-pt) → Mel filterbank (26 filters) → Log energy → DCT → 13 cepstra + Δ + ΔΔ = **39-dim feature vectors**

### GMM-HMM (Custom)
Each phoneme = 3-state left-to-right HMM with GMM emissions. Trained via Baum-Welch (embedded Viterbi E-step + GMM M-step), with Gaussian splitting from 1→16 components.

### DNN-HMM (Vosk/Kaldi)
Pre-trained nnet3 chain model. WFST-based Viterbi decoding. Integrated via Ruby Fiddle FFI to `libvosk` — zero gems.

### Two-Pass Rescoring
1. Vosk generates 10-best hypotheses
2. Each scored by our 4-gram Kneser-Ney language model
3. Combined: `S(h) = (1−λ)·P_vosk + λ·P_lm` (λ=0.8)
4. Best combined hypothesis wins

---

## License

Unlicensed. Free to use.
