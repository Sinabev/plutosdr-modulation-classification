"""Evaluate the saved classifier on fresh simulated signals and rate-converted bursts."""
import argparse, csv, json, os
from pathlib import Path
os.environ.setdefault('KERAS_BACKEND','torch')
import numpy as np
import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from scipy.signal import welch
from scipy.io import wavfile
from generate_dataset import dataset
from modem import FS,RADIO_FS,MODES,analog_modulator,condition_audio,change_rate,receiver_windows
from receiver import classify


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,default=Path(__file__).parent/'examples/model.keras');p.add_argument('--output',type=Path,default=Path('evaluation'));p.add_argument('--per-class',type=int,default=200);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    model=keras.models.load_model(a.model);rng=np.random.default_rng(2027);rows=[];bins=[];predictions=[]
    for tag,seed,family,ch in [('independent',2027,'tones','awgn'),('unseen_noise_message',2028,'noise','awgn'),('echo',2029,'tones','echo')]:
        x,y,meta=dataset(a.per_class,seed,family=family,channel=ch);prob=model.predict(x,verbose=0);pred=prob.argmax(1);acc=float(np.mean(pred==y));rows.append((tag,len(y),acc))
        predictions.extend((tag,MODES[i],MODES[j],*m) for i,j,m in zip(y,pred,meta))
        if tag=='independent':
            for gain in (.25,4):
                alt=model.predict(x*gain,verbose=0);np.testing.assert_allclose(alt,prob,atol=5e-6,rtol=3e-5);rows.append((f'gain_{gain}',len(y),float(np.mean(alt.argmax(1)==y))))
            cm=confusion_matrix(y,pred,labels=np.arange(5));fig,ax=plt.subplots(figsize=(7,5),layout='constrained');im=ax.imshow(cm,cmap='Blues');ax.set_xticks(range(5),MODES,rotation=35,ha='right');ax.set_yticks(range(5),MODES);ax.set(xlabel='Predicted',ylabel='Actual',title='Independent simulated test set');fig.colorbar(im,ax=ax)
            for i in range(5):
                for j in range(5):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
            fig.savefig(a.output/'confusion_matrix.png',dpi=150);plt.close(fig)
            (a.output/'classification_report.json').write_text(json.dumps(classification_report(y,pred,target_names=MODES,output_dict=True,zero_division=0),indent=2))
        for lo in range(-10,30,5):
            mask=(meta[:,0]>=lo)&(meta[:,0]<lo+5)
            if mask.any():bins.append((tag,lo,lo+5,int(mask.sum()),float(np.mean(pred[mask]==y[mask]))))
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for tag in ('independent','unseen_noise_message','echo'):
        b=np.array([[r[1]+2.5,r[4]] for r in bins if r[0]==tag]);ax.plot(b[:,0],100*b[:,1],'o-',label=tag.replace('_',' '))
    ax.set(title='Accuracy under channel and message changes',xlabel='SNR (dB)',ylabel='Accuracy (%)',ylim=(0,105));ax.grid(alpha=.3);ax.legend();fig.savefig(a.output/'accuracy_vs_snr.png',dpi=150);plt.close(fig)
    # Full TX rate conversion, complex phase/CFO and independent RX rate conversion.
    t=np.arange(FS//4)/FS;bursts=[]
    for mode in MODES:
        for k in range(12):
            freq=rng.uniform(100,2500,6);m=condition_audio(np.cos(2*np.pi*freq[:,None]*t+rng.uniform(0,2*np.pi,(6,1))).sum(axis=0),3000)
            tx=change_rate(analog_modulator(m,mode),FS,RADIO_FS);cfo=rng.uniform(-100,100);rx=tx*np.exp(1j*(rng.uniform(-np.pi,np.pi)+2*np.pi*cfo*np.arange(len(tx))/RADIO_FS))
            # Noise at the radio rate; target SNR is approximately after decimation.
            snr=(0,10,20)[k%3];noise=(rng.normal(size=len(rx))+1j*rng.normal(size=len(rx)))*np.sqrt(np.mean(abs(rx)**2)*RADIO_FS/FS/(2*10**(snr/10)))
            pred,_,n=classify(rx+noise,RADIO_FS,model);bursts.append((mode,pred,snr,cfo,n));
    for snr in (0,10,20):
        b=[r for r in bursts if r[2]==snr];rows.append((f'rate_converted_burst_{snr}dB',len(b),sum(r[0]==r[1] for r in b)/len(b)))
    fig,axes=plt.subplots(3,2,figsize=(10,8),layout='constrained');m=condition_audio(np.cos(2*np.pi*400*t)+.5*np.cos(2*np.pi*1100*t),1500)
    wavfile.write(a.output/'message.wav',FS,(m*25000).astype('int16'))
    for ax,mode in zip(axes.flat,MODES):
        z=analog_modulator(m,mode);f,pow=welch(z,fs=FS,nperseg=1024,return_onesided=False,detrend=False);ax.plot(np.fft.fftshift(f)/1000,10*np.log10(np.maximum(np.fft.fftshift(pow),1e-14)));ax.set(title=mode,xlabel='Frequency (kHz)',ylabel='PSD (dB/Hz)',xlim=(-4,4));ax.grid(alpha=.3)
    axes.flat[-1].axis('off');fig.savefig(a.output/'baseband_spectra.png',dpi=150);plt.close(fig)
    for name,header,data in [('metrics.csv',['condition','samples','accuracy'],rows),('snr_bins.csv',['condition','lower_db','upper_db','samples','accuracy'],bins),('predictions.csv',['condition','actual','predicted','snr_db','bandwidth','cfo_hz'],predictions),('rate_converted_bursts.csv',['actual','predicted','nominal_snr_db','cfo_hz','windows'],bursts)]:
        with (a.output/name).open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(data)
    for row in rows:print(*row)

if __name__=='__main__':main()
