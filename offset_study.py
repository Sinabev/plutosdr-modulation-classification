"""Measure sensitivity to carrier offset beyond the training range."""
import os,argparse,csv
from pathlib import Path
os.environ.setdefault('KERAS_BACKEND','torch')
import keras
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from modem import MODES,FS,WINDOW
from generate_dataset import sample

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('examples'));a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    model=keras.models.load_model(Path(__file__).parent/'examples/model.keras');rng=np.random.default_rng(99)
    x=np.array([sample(mode,rng,10,3000,0) for mode in MODES for _ in range(100)]);labels=np.repeat(np.arange(5),100);z=x[:,:,0]+1j*x[:,:,1];rows=[]
    for hz in (0,100,300,1000,3000):
        phase=np.exp(2j*np.pi*hz*np.arange(WINDOW)/FS); shifted=z*phase
        for label,signal in [('uncompensated',shifted),('known_offset_removed',shifted*np.conj(phase))]:
            v=np.stack((signal.real,signal.imag),axis=-1).astype('float32');acc=float(np.mean(model.predict(v,verbose=0).argmax(1)==labels));rows.append((hz,label,len(labels),acc))
    with (a.output/'offset_stress.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['offset_hz','condition','windows','accuracy']);w.writerows(rows)
    fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained')
    for label in ('uncompensated','known_offset_removed'):
        v=np.array([[r[0],r[3]] for r in rows if r[1]==label]);ax.plot(v[:,0],100*v[:,1],'o-',label=label.replace('_',' '))
    ax.set(title='Carrier offset stress test at 10 dB SNR',xlabel='Applied offset (Hz)',ylabel='Accuracy (%)',ylim=(0,105));ax.grid(alpha=.3);ax.legend();fig.savefig(a.output/'offset_stress.png',dpi=150);plt.close(fig)
    print(rows)
