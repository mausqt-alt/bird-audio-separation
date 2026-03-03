# Bird Audio Separation Pipeline

This project implements an automatic pipeline for separating bird sounds from environmental noise in park recordings.

## Pipeline Overview

1. Source Separation using MixIT Bird (bioacoustics_model_zoo)
2. Automatic stem classification using BirdNET
3. Reconstruction of:
   - Bird.wav (bird-dominant stems)
   - Noise.wav (remaining stems)

## Folder Structure

input_wavs/        -> Original recordings  
stems/             -> Generated stems (not tracked in git)  
outputs/           -> Final Bird.wav / Noise.wav  
checkpoints/       -> MixIT checkpoints (not tracked)  

## Requirements

Two environments are required:

### Python 3.9 (MixIT separation)
pip install bioacoustics-model-zoo
pip install soundfile numpy pandas


### Python 3.11 (BirdNET)

pip install -e BirdNET-Analyzer


## Usage

1. Run separation:

python separate_stems.py


2. Run BirdNET analysis:

python -m birdnet_analyzer.analyze stems/test -o outputs/birdnet_test --rtype csv --combine_results


3. Generate Bird.wav / Noise.wav:

python mix_from_birdnet_csv.py


## Description

This project combines unsupervised source separation (MixIT) with supervised bird detection (BirdNET) to perform structural denoising of environmental recordings.