# Dynamic Relative Transfer Matrix (ReTM) Estimation Using FuSNet and Kalman Filtering

## Overview

This repository contains the implementation of a **dynamic Relative Transfer Matrix (ReTM) estimation framework** for reverberant acoustic environments with moving sound sources. The project extends the deep-learning-based **FuSNet (Convolutional Filter and Summation Network)** ReTM estimator by incorporating a **Kalman Filter** to recursively adapt ReTM coefficients as acoustic transfer paths vary over time.

The Relative Transfer Matrix (ReTM) is a source-independent acoustic representation that describes the relationship between two groups of microphones in multi-source environments. While existing ReTM estimation approaches assume stationary acoustic conditions, practical applications such as robot audition, speech enhancement, teleconferencing systems, and smart acoustic spaces often involve moving sound sources that continuously alter the room impulse responses and acoustic transfer paths.

**Research Paper** - [Dynamic Relative Transfer Matrix (ReTM) Estimation Using FuSNet and Kalman Filtering](https://github.com/RPX2001/fusnet_kalman_code/blob/main/research_paper.pdf)

To address this challenge, a two-stage framework is proposed:

1. **Static ReTM Estimation using FuSNet**
   - A pretrained FuSNet model estimates the initial ReTM from multichannel microphone recordings.
   - The learned convolution filters represent the acoustic relationship between Group A and Group B microphone arrays.

2. **Dynamic ReTM Tracking using Kalman Filtering**
   - The FuSNet-estimated ReTM is used to initialize a Kalman Filter.
   - The ReTM is modeled as a hidden state and recursively updated using incoming microphone observations.
   - This enables continuous adaptation to source movement without retraining the neural network.

The framework has been evaluated using simulated reverberant environments generated with the Habets Room Impulse Response Generator and microphone configurations derived from the BRUDEX dataset. Experiments include moving speech, music, and environmental noise sources under different source trajectories and motion speeds.

---
<img width="656" height="269" alt="image" src="https://github.com/user-attachments/assets/e49d391c-222b-491f-a450-6471ebc62c67" />


## Key Features

- Deep-learning-based ReTM estimation using FuSNet.
- Recursive Kalman Filter for dynamic ReTM tracking.
- Support for moving-source acoustic environments.
- Multi-microphone processing with configurable microphone groups.
- Evaluation using SDR, MSE, and Covariance Similarity (CovSim).
- Support for both 13-microphone and 16-microphone configurations.
- GPU acceleration through PyTorch CUDA support.

---

## System Overview

The processing pipeline consists of the following stages:

```text
Multichannel Microphone Signals
                │
                ▼
         FuSNet Inference
                │
                ▼
      Initial ReTM Estimate
                │
                ▼
      Kalman Filter Initialization
                │
                ▼
       Recursive ReTM Tracking
                │
                ▼
    Reconstructed Group A Signals
                │
                ▼
      SDR / MSE / CovSim Evaluation
```

---

## Repository Entry Points

The current entry points are:

```text
run_mic13.py    13-mic setup: Group A = 5 target mics, Group B = 8 input mics
run_mic16.py    16-mic setup: Group A = 7 target mics, Group B = 9 input mics
```

The Kalman implementation is located in:

```text
retm_kalman/kalman_filter.py
```

The primary Kalman tracking class is:

```python
ReTMKalmanFilterFromFuSNet
```

---

## Repository Layout

```text
.
├── run_mic13.py
├── run_mic16.py
├── plot.py
├── calc_covsim.py
└── retm_kalman/
    ├── kalman_filter.py
    ├── fusnet_inference_13.py
    ├── fusnet_inference_16.py
    ├── fusnet_model_13.py
    ├── fusnet_model_16.py
    └── io_utils.py
```

### File Descriptions

| File | Description |
|--------|-------------|
| `run_mic13.py` | Main execution script for the 13-microphone configuration |
| `run_mic16.py` | Main execution script for the 16-microphone configuration |
| `plot.py` | Generates waveform and performance plots |
| `calc_covsim.py` | Computes covariance similarity metrics |
| `kalman_filter.py` | Kalman-based ReTM tracking implementation |
| `fusnet_inference_*.py` | FuSNet inference utilities |
| `fusnet_model_*.py` | FuSNet model definitions |
| `io_utils.py` | Audio loading and preprocessing functions |

---

# FuSNet + Kalman Filter

This repository runs FuSNet baseline inference and then adapts the FuSNet ReTM filters with a Kalman filter, sample by sample, for moving-source microphone recordings.

The current entry points are:

```text
run_mic13.py    13-mic setup: Group A = 5 target mics, Group B = 8 input mics
run_mic16.py    16-mic setup: Group A = 7 target mics, Group B = 9 input mics
```

The Kalman implementation is in:

```text
retm_kalman/kalman_filter.py
```

The main class is:

```python
ReTMKalmanFilterFromFuSNet
```

## Repository Layout

```text
.
├── run_mic13.py
├── run_mic16.py
├── plot.py
├── calc_covsim.py
└── retm_kalman/
    ├── kalman_filter.py
    ├── fusnet_inference_13.py
    ├── fusnet_inference_16.py
    ├── fusnet_model_13.py
    ├── fusnet_model_16.py
    └── io_utils.py
```

## Requirements

Install Python packages with CUDA-enabled PyTorch if you want GPU acceleration:

```bash
pip install numpy torch torchaudio matplotlib
```

The code automatically uses CUDA when available:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

## Input Data

Each sequence directory must contain one WAV file per microphone:

```text
mic_1.wav
mic_2.wav
mic_3.wav
...
```

For `run_mic13.py`:

```text
Group A target mics: mic_1.wav to mic_5.wav
Group B input mics : mic_6.wav to mic_13.wav
```

For `run_mic16.py`:

```text
Group A target mics: mic_1.wav to mic_7.wav
Group B input mics : mic_8.wav to mic_16.wav
```

All WAV files are loaded with `torchaudio`, converted to mono if needed, resampled to 16 kHz, trimmed to the same length, and normalized together.

## Before Running

Open the runner you want to use and edit these paths near the top of `main()`.

For 13 microphones:

```python
seq_dir = Path("/path/to/sequence/folder")
checkpoint_path = Path("/path/to/best_checkpoint_A1_1_FUSENet_13_M.pth")
out_dir = Path("results_fusnet_retm_kalman_M_1")
```

For 16 microphones:

```python
seq_dir = Path("/path/to/sequence/folder")
checkpoint_path = Path("/path/to/best_checkpoint_A1_1_FUSENet_16_P.pth")
out_dir = Path("results_fusnet_retm_kalman_P_1_16")
```

Also check that the microphone groups match your dataset:

```python
qa_mics = [...]
qb_mics = [...]
```

## Running

Run the 13-mic version:

```bash
python run_mic13.py
```

Run the 16-mic version:

```bash
python run_mic16.py
```

The script performs these steps:

1. Loads the Group A and Group B WAV files.
2. Loads the trained FuSNet checkpoint.
3. Runs baseline FuSNet inference.
4. Initializes the Kalman filter from the FuSNet convolution weights.
5. Runs sample-wise Kalman updates.
6. Saves NumPy arrays, WAV files, metrics, and the adapted model checkpoint.

<!-- ## Important Settings

The main signal settings are:

```python
context = 4096
filter_length = 2 * context + 1
window_size = 16384
stride = 8192
batch_size_for_baseline = 8
```

The main Kalman settings are:

```python
block_length = 64
transition = 0.995
process_noise = 1e-7
observation_noise = 1e-2
initial_covariance = 1e-3
adaptive_noise = True
adaptive_alpha = 0.999
adaptive_noise_floor = 1e-4
adaptive_noise_ceil = 1.0
innovation_momentum = 0.3
update_stride = 1
```

Common tuning changes:

```text
Increase process_noise if the filter adapts too slowly.
Decrease transition if old filter estimates should be forgotten faster.
Increase observation_noise if Kalman updates are too aggressive.
Increase update_stride to update less often and run faster.
``` -->

## Outputs

Each run creates files in `out_dir`:

```text
mA_target.npy
mB_input.npy
mA_fusnet_baseline.npy
mA_kalman.npy
error_kalman.npy
error_trace_rms.npy
R_adapted.npy
metrics.json
adapted_fusnet_kalman.pth
target_mic_*.wav
baseline_mic_*.wav
kalman_mic_*.wav
```

`metrics.json` contains SDR and MSE values for the baseline FuSNet output and the FuSNet + Kalman output.

## Plotting Results

Edit `RESULT_DIR` in `plot.py` so it points to the output directory you want to inspect:

```python
RESULT_DIR = Path("results_fusnet_retm_kalman_P_1_16")
```

Then run:

```bash
python plot.py
```

Plots are saved in:

```text
<RESULT_DIR>/plots_target_kalman/
```

## Covariance Similarity

Edit `RESULT_DIR` in `calc_covsim.py`:

```python
RESULT_DIR = Path("results_fusnet_retm_kalman_P_1_16")
```

Then run:

```bash
python calc_covsim.py
```

The script compares covariance similarity for the FuSNet baseline and the Kalman output when the expected `.npy` files are available.

## Notes

The current runners use hardcoded paths instead of command-line arguments. If you move datasets or checkpoints, update `seq_dir`, `checkpoint_path`, and `out_dir` before running.

Existing result folders are experiment outputs and are not required for a new run.
