"""Classify recorded I/Q or acquire a finite burst from a second PlutoSDR."""
import argparse, os, json
from pathlib import Path
import numpy as np
from modem import receiver_windows, RADIO_FS, MODES
os.environ.setdefault('KERAS_BACKEND','torch')


def configure_rx(device, center_hz, gain_db, rate=RADIO_FS):
    device.sample_rate=int(rate)
    device.rx_lo=int(center_hz)
    device.rx_rf_bandwidth=200000
    device.gain_control_mode_chan0='manual'
    device.rx_hardwaregain_chan0=float(gain_db)
    device.rx_buffer_size=262144


def classify(iq, sample_rate, model, offset_hz=0):
    if offset_hz:
        iq = iq * np.exp(-2j*np.pi*offset_hz*np.arange(len(iq))/sample_rate)
    x=receiver_windows(iq,sample_rate)
    probabilities=model.predict(x,verbose=0)
    mean=probabilities.mean(axis=0)
    return MODES[int(mean.argmax())], dict(zip(MODES,map(float,mean))), len(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--capture');group.add_argument('--uri')
    p.add_argument('--sample-rate',type=int,default=RADIO_FS);p.add_argument('--center-hz',type=int)
    p.add_argument('--offset-hz',type=float,default=0,help='Measured carrier offset to remove before rate conversion');p.add_argument('--gain-db',type=float,default=20);p.add_argument('--buffers',type=int,default=8)
    p.add_argument('--model',type=Path,default=Path(__file__).parent/'examples/model.keras');a=p.parse_args()
    if a.capture: iq=np.load(a.capture,allow_pickle=False)
    else:
        if not a.center_hz or a.buffers<1:p.error('Supply center frequency and positive buffer count')
        import adi
        dev=adi.Pluto(a.uri);configure_rx(dev,a.center_hz,a.gain_db,a.sample_rate)
        try:
            dev.rx();iq=np.concatenate([dev.rx() for _ in range(a.buffers)])
        finally: dev.rx_destroy_buffer()
        np.save('received_iq.npy',iq)
    import keras
    label, scores,n=classify(iq,a.sample_rate,keras.models.load_model(a.model),a.offset_hz)
    print(json.dumps({'predicted':label,'windows':n,'mean_probabilities':scores},indent=2))

if __name__=='__main__': main()
