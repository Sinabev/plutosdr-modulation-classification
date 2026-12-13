"""Independent randomized audio-like signals, with known modulation labels."""
import numpy as np
from modem import FS, WINDOW, MODES, analog_modulator, condition_audio


def sample(mode, rng, snr, bandwidth, cfo, family='tones', channel='awgn'):
    n=WINDOW+512;t=np.arange(n)/FS
    if family=='tones':
        f=rng.uniform(80,bandwidth, rng.integers(3,10)); phase=rng.uniform(0,2*np.pi,len(f))
        m=np.cos(2*np.pi*f[:,None]*t+phase[:,None]).T@rng.uniform(.2,1,len(f))
    elif family=='noise':
        m=rng.normal(size=n)
    else: raise ValueError('Unknown message family')
    m=condition_audio(m,bandwidth)
    z=analog_modulator(m,mode,rng.uniform(700,1300))
    z=z[256:-256]
    if channel=='echo': z=z+.35*np.exp(1j*.7)*np.roll(z,3)
    z=z*np.exp(1j*(rng.uniform(-np.pi,np.pi)+2*np.pi*cfo*np.arange(WINDOW)/FS))
    power=np.mean(abs(z)**2);noise=(rng.normal(size=WINDOW)+1j*rng.normal(size=WINDOW))*np.sqrt(power/(2*10**(snr/10)))
    z=(z+noise)*10**rng.uniform(-1,1)
    return np.stack((z.real,z.imag),axis=-1).astype('float32')


def dataset(per_class, seed, snrs=(-10,30), family='tones', channel='awgn'):
    rng=np.random.default_rng(seed);x=[];y=[];meta=[]
    for i,mode in enumerate(MODES):
        for _ in range(per_class):
            snr=rng.uniform(*snrs); bw=int(rng.choice([1500,3000]));cfo=rng.uniform(-100,100)
            x.append(sample(mode,rng,snr,bw,cfo,family,channel));y.append(i);meta.append((snr,bw,cfo))
    perm=rng.permutation(len(y));return np.array(x)[perm],np.array(y)[perm],np.array(meta)[perm]

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--per-class',type=int,default=400);p.add_argument('--seed',type=int,default=42);p.add_argument('--output',default='dataset.npz');a=p.parse_args()
    x,y,meta=dataset(a.per_class,a.seed);np.savez_compressed(a.output,x=x,y=y,meta=meta)
