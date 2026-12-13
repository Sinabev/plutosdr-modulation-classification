"""Analog modulation and receiver-rate conversion for complex I/Q samples."""
from math import gcd
import numpy as np
from scipy.signal import hilbert, resample_poly, butter, sosfiltfilt
from scipy.io import wavfile

FS = 16000
RADIO_FS = 2000000
WINDOW = 1024
MODES = ('AM-DSB-WC', 'AM-DSB-SC', 'AM-SSB-WC', 'AM-SSB-SC', 'FM')


def change_rate(x, source_rate, target_rate):
    if int(source_rate) != source_rate or int(target_rate) != target_rate or min(source_rate, target_rate) <= 0:
        raise ValueError('Sample rates must be positive integers')
    g = gcd(int(source_rate), int(target_rate))
    return resample_poly(x, int(target_rate)//g, int(source_rate)//g)


def audio_source(path, bandwidth=3000):
    rate, message = wavfile.read(path)
    message = np.asarray(message, dtype=float)
    if message.ndim == 2:
        message = message.mean(axis=1)
    message = change_rate(message, rate, FS)
    return condition_audio(message, bandwidth)


def condition_audio(message, bandwidth):
    if bandwidth not in (1500, 3000):
        raise ValueError('Choose a 1500 or 3000 Hz message bandwidth')
    if len(message) < WINDOW or not np.isfinite(message).all():
        raise ValueError('Audio must have at least 1024 finite samples')
    message = sosfiltfilt(butter(5, bandwidth, fs=FS, output='sos'), message)
    message -= np.mean(message)
    peak = np.max(abs(message))
    if peak < 1e-12:
        raise ValueError('Silent audio')
    return message/peak


def generated_message(seed=42, bandwidth=3000, seconds=0.25):
    """Produce a reproducible band-limited test message without an input file."""
    if bandwidth not in (1500, 3000):
        raise ValueError('Choose a 1500 or 3000 Hz message bandwidth')
    if not np.isfinite(seconds) or seconds < (WINDOW + 128)/FS:
        raise ValueError('Message is too short for a classifier window')
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds*FS))/FS
    frequencies = rng.uniform(100, 0.83*bandwidth, 6)
    phases = rng.uniform(0, 2*np.pi, (6, 1))
    message = np.cos(2*np.pi*frequencies[:, None]*t + phases).sum(axis=0)
    return condition_audio(message, bandwidth)


def analog_modulator(message, mode, fm_deviation=1000):
    if mode == 'AM-DSB-WC':
        return (1 + .7*message).astype(complex)
    if mode == 'AM-DSB-SC':
        return message.astype(complex)
    if mode == 'AM-SSB-WC':
        return 1 + hilbert(message)
    if mode == 'AM-SSB-SC':
        return hilbert(message)
    if mode == 'FM':
        return np.exp(2j*np.pi*fm_deviation*np.cumsum(message)/FS)
    raise ValueError('Unknown modulation')


def receiver_windows(iq, sample_rate=FS):
    iq = np.asarray(iq)
    if iq.ndim != 1 or not np.iscomplexobj(iq) or not np.isfinite(iq).all():
        raise ValueError('Expected finite one-dimensional complex I/Q')
    iq = change_rate(iq, sample_rate, FS)
    # Ignore filter transients at both ends, including burst boundaries.
    iq = iq[64:-64]
    count = len(iq)//WINDOW
    if count == 0:
        raise ValueError('Capture too short for a complete classifier window')
    iq = iq[:count*WINDOW].reshape(count, WINDOW)
    if np.any(np.mean(abs(iq)**2,axis=1)<1e-16):
        raise ValueError('Silent I/Q window')
    return np.stack((iq.real,iq.imag),axis=-1).astype('float32')
