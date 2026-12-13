# Automatic Modulation Recognition with PlutoSDR

**Software-defined radio · Analog modulation · Complex I/Q processing · Residual neural networks**

A radio receiver that **identifies the modulation of an unknown RF signal using a residual convolutional neural network (CNN)** and complex I/Q samples acquired with ADALM-PLUTO. The receiver is given no modulation label; it must distinguish five AM/FM formats from the waveform itself. The project includes a selectable-modulation transmitter for controlled tests, a receiver, synthetic dataset generation, network training and channel-performance evaluation.

The central challenge is to recognize signals sent by an independent transmitter, even when noise, carrier-frequency mismatch and receiver gain alter their appearance.

| Independent simulated windows | Unseen message family | Echo channel | Rate-converted bursts |
| :---: | :---: | :---: | :---: |
| **94.2%** (942/1,000) | **92.9%** (929/1,000) | **87.7%** (877/1,000) | **98.3%** (59/60) |

![Recognition performance across SNR](examples/accuracy_vs_snr.png)

*These are digital channel experiments with generated messages and known ground truth, not over-the-air measurements. The two-radio interface accepts independent PlutoSDR device addresses.*

## Receiver architecture: RF to modulation label

The project treats waveform generation, sample-rate conversion, radio I/O and classification as separate stages. The transmit software creates complex baseband directly; the radio's local oscillator translates it to RF. On reception, complex I/Q samples are converted back to the classifier's sample rate before prediction. This avoids representing a gigahertz carrier numerically at the baseband sample rate.

```mermaid
flowchart LR
    A[Generated test message] --> B[Band-limit and normalize]
    B --> C[AM or FM baseband]
    C --> D[Polyphase interpolation]
    D --> E[Pluto TX]
    E --> F[RF link]
    F --> G[Pluto RX]
    G --> H[Offset correction and decimation]
    H --> I[1024-sample I/Q windows]
    I --> J[Residual CNN]
    J --> K[Modulation label]
```

A recorded or digitally generated I/Q file can enter the same receive path without radio hardware. The prediction is formed from the mean class probabilities of complete windows within a burst; this is a closed-set classifier, not an arbitrary-signal detector.

## Waveform design

Let $m[n]$ be the real message, normalized to unit peak, and $a[n]=m[n]+j\mathcal{H}\{m[n]\}$ its analytic representation. The Hilbert transform suppresses the negative-frequency sideband when forming the single-sideband waveform.

| Class | Complex baseband |
|---|---|
| AM-DSB-WC | $1+0.7m[n]$ |
| AM-DSB-SC | $m[n]$ |
| AM-SSB-WC | $1+a[n]$ |
| AM-SSB-SC | $a[n]$ |
| FM | $\exp(j2\pi\Delta f\sum_{k=0}^{n}m[k]/f_s)$ |

![Five modulation spectra generated from the same message](examples/baseband_spectra.png)

The DSB signals retain both sidebands; SSB uses the analytic message to retain one sideband. Carrier-present AM has an additional DC component in complex baseband. FM has constant ideal envelope and encodes the message in the derivative of phase. The transmitter uses a nominal peak deviation of 1 kHz; training varies it between 700 and 1,300 Hz. Waveform tests independently check sideband suppression, carrier presence and the FM envelope.

### Signal and receiver configuration

| Parameter | Value |
|---|---|
| Radio | Analog Devices ADALM-PLUTO, one TX and one RX device |
| Radio sample rate | 2 MS/s |
| Baseband/classifier rate | 16 kS/s |
| Message bandwidth | 1.5 or 3 kHz |
| Classifier input | 1024 × 2 real-valued I/Q samples (64 ms) |
| Training SNR | −10 to 30 dB |
| Training residual CFO | −100 to +100 Hz |
| Training phase and amplitude | Random phase; gain from 0.1 to 10 |

Polyphase interpolation and decimation use the exact rational rate ratio. The receiver discards filter-edge samples and incomplete windows. The radio configuration uses a finite cyclic transmission and a finite capture; external radio addresses and an authorized RF center frequency are supplied by the operator.

## Neural network and dataset

The classifier uses a one-dimensional residual CNN. Each input window is energy-normalized so an unknown receiver gain does not change the normalized representation. A strided convolution reduces temporal resolution, followed by residual blocks with batch normalization and increasing dilation. Global average pooling aggregates temporal features, and a five-unit softmax returns the class probabilities.

Training uses independent randomized band-limited multitone messages with random phase, residual CFO, AWGN, gain and bandwidth. The validation and independent test sets use separate random seeds. A noise-message experiment probes a different message family; a delayed complex echo adds a short reflected component. All reported scores use synthetic I/Q; no over-the-air recordings are included in these scores.

| Dataset | Windows | Purpose |
|---|---:|---|
| Training | 3,000 | 600 per class; optimize model weights |
| Validation | 400 | Select best checkpoint over 26 epochs |
| Independent test | 1,000 | Estimate generalization within the simulated model |
| Noise-message stress | 1,000 | Test an unseen message distribution |
| Echo stress | 1,000 | Test a short simulated reflection |

The included Keras checkpoint is selected by validation accuracy and is ready to run without retraining.

![Training and validation accuracy](examples/training.png)

## Experimental results

![Independent test confusion matrix](examples/confusion_matrix.png)

| Modulation | Recall | Correct / 200 |
|---|---:|---:|
| AM-DSB-WC | 94.5% | 189 |
| AM-DSB-SC | 99.5% | 199 |
| AM-SSB-WC | 99.0% | 198 |
| AM-SSB-SC | 98.5% | 197 |
| FM | 79.5% | 159 |

FM is the most challenging class in this experiment; its errors are retained in the confusion matrix rather than hidden in the aggregate accuracy. For the independent test set, accuracy is 68.5% at −10 to −5 dB, 91.3% at −5 to 0 dB and 97.6% at 0 to 5 dB. A factor-of-four increase or decrease in received amplitude preserves the full predicted probability vector within numerical tolerance.

### Rate conversion and carrier offset

Sixty independent simulated bursts pass through the same modulation, 16 kS/s to 2 MS/s interpolation, phase/CFO and receiver decimation pipeline used by the radio scripts. Approximate post-decimation SNR is controlled by scaling the injected radio-rate noise. At nominal 0, 10 and 20 dB, the receiver identifies 19/20, 20/20 and 20/20 bursts, respectively. These are finite burst counts, not guaranteed success probabilities.

![Carrier offset stress test](examples/offset_stress.png)

| Applied CFO | Uncompensated accuracy | Known offset removed |
|---:|---:|---:|
| 0 Hz | 93.8% | 93.8% |
| 100 Hz | 98.8% | 93.8% |
| 300 Hz | 41.2% | 93.8% |
| 1 kHz | 30.4% | 93.8% |
| 3 kHz | 19.8% | 93.8% |

This stress test uses 500 fixed windows at 10 dB SNR. It demonstrates why independent radio oscillators require frequency alignment: a large residual offset changes spectral features learned by the CNN. The receiver accepts a **measured** offset (`--offset-hz`) for compensation before decimation; it does not estimate an unknown CFO automatically. Hardware noise, IQ imbalance, interference, generalization to real transmitted messages and oscillator drift require separate measured evaluation.

[Per-window predictions](examples/predictions.csv) · [SNR results](examples/snr_bins.csv) · [Burst results](examples/rate_converted_bursts.csv) · [CFO results](examples/offset_stress.csv)

### Clean generated-message regression

The included checkpoint correctly classified all 20 clean bursts (four independent multitone-message seeds × five modulation classes). Each burst is interpolated to the radio rate and then decimated and split into three complete classifier windows. `test_recognition.py` checks the predicted label for every burst. This deterministic smoke test complements the larger noisy-signal evaluation above; it is not an estimate of over-the-air accuracy. [Per-burst results](examples/generated_message_checks.csv).

## Run the experiment

Use Python 3.11 and install the numerical and neural-network dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_modem test_recognition
```

Generate and classify a complete burst without hardware:

```bash
python transmitter.py --mode AM-DSB-SC --output transmit_iq.npy
python receiver.py --capture transmit_iq.npy
```

The transmitter selects the waveform with `--mode` and generates a reproducible test message by default. An optional `--wav examples/message.wav` argument uses a file as the message source instead. The receiver does not take a modulation label; it prints its predicted modulation, number of windows and mean probabilities as JSON. To reproduce the complete evaluation and plots:

```bash
python evaluate.py --output evaluation
python offset_study.py --output evaluation
```

Optional retraining:

```bash
python train_classifier.py --per-class 600 --epochs 26 --output training
python evaluate.py --model training/model.keras --output evaluation
```

The training and inference scripts use Keras with the PyTorch backend. The standalone dataset generator can also save an NPZ file for numerical inspection.

### Two-radio setup

Install `requirements-hardware.txt` and the Analog Devices IIO drivers. Connect separate TX and RX devices, set both to the same authorized RF frequency, and start the receiver while the transmitter is active. The RF channel must be a permitted laboratory setup, with suitable attenuation and gain to avoid receiver overload. Use each device's own IIO URI. For example, substitute the actual addresses and authorized center frequency for `TX_URI`, `RX_URI` and `CENTER_HZ` below:

```text
python transmitter.py --mode AM-DSB-SC --uri TX_URI --center-hz CENTER_HZ --seconds 10
python receiver.py --uri RX_URI --center-hz CENTER_HZ --offset-hz 0
```

The second command stores a received I/Q file for subsequent analysis. Determine any required frequency correction from the laboratory measurement. The numerical tests exercise the common modem functions and radio configuration with mock devices; hardware operation requires the actual two-radio setup.

## Repository map

| File | Responsibility |
|---|---|
| `modem.py` | Test-message generation, optional WAV conditioning, five complex waveforms, rational resampling and I/Q window formation |
| `transmitter.py` | Generate a transmit file or configure and transmit with PlutoSDR |
| `receiver.py` | Capture or read I/Q, remove measured CFO and classify windows |
| `generate_dataset.py` | Independent randomized labeled examples |
| `train_classifier.py` | Residual CNN architecture and training |
| `evaluate.py` | Channel stress tests, rate-converted bursts and evaluation plots |
| `offset_study.py` | Controlled CFO sensitivity experiment |
| `test_modem.py` | Waveform properties, rates, input checks and mock radio configuration |
| `test_recognition.py` | Saved-model inference on 20 generated bursts across all five classes |
| `examples/` | Trained model, optional example message, plots and numerical results |

Research reference: T. J. O’Shea, T. Roy and T. C. Clancy, *Over-the-Air Deep Learning Based Radio Signal Classification*, IEEE Journal of Selected Topics in Signal Processing, 2018.

References: [ADALM-PLUTO](https://wiki.analog.com/university/tools/pluto), [pyadi-iio documentation](https://analogdevicesinc.github.io/pyadi-iio/), and [Keras](https://keras.io/).



Sina Zehtaban & Oguzhan Oguz

