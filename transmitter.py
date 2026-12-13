"""Generate a selectable AM/FM waveform for PlutoSDR transmission."""
import argparse
import time
import numpy as np
from modem import generated_message, audio_source, analog_modulator, change_rate, MODES, FS, RADIO_FS


def configure_tx(device, iq, center_hz, gain_db, rate=RADIO_FS):
    if not np.isfinite(iq).all() or np.max(abs(iq)) <= 0:
        raise ValueError("Invalid transmit waveform")
    device.sample_rate = int(rate)
    device.tx_lo = int(center_hz)
    device.tx_rf_bandwidth = 200000
    device.tx_hardwaregain_chan0 = float(gain_db)
    device.tx_cyclic_buffer = True
    # Pluto expects DAC-scale complex values rather than unit-amplitude floats.
    device.tx((iq / np.max(abs(iq)) * 0.6 * 2**14).astype(np.complex64))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wav', help='Optional WAV message source; otherwise generate a test message')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--message-seconds',type=float,default=0.25)
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--bandwidth',type=int,choices=(1500,3000),default=3000)
    p.add_argument('--uri'); p.add_argument('--center-hz',type=int)
    p.add_argument('--gain-db',type=float,default=-50); p.add_argument('--seconds',type=float,default=5)
    p.add_argument('--output',default='transmit_iq.npy'); a=p.parse_args()
    message = audio_source(a.wav,a.bandwidth) if a.wav else generated_message(a.seed,a.bandwidth,a.message_seconds)
    iq=change_rate(analog_modulator(message,a.mode),FS,RADIO_FS)
    np.save(a.output,iq.astype(np.complex64))
    print(f'Saved {len(iq)} complex samples at {RADIO_FS} Hz')
    if not a.uri: return
    if not a.center_hz or a.seconds<=0: p.error('Hardware needs an authorized center frequency and positive duration')
    import adi
    device=adi.Pluto(a.uri)
    try:
        configure_tx(device,iq,a.center_hz,a.gain_db)
        time.sleep(a.seconds)
    finally:
        device.tx_destroy_buffer()

if __name__=='__main__': main()
