import unittest
import numpy as np
from modem import *
from transmitter import configure_tx
from receiver import configure_rx

class ModemTests(unittest.TestCase):
    def test_waveforms(self):
        m=np.cos(2*np.pi*500*np.arange(FS)/FS)
        z=analog_modulator(m,'AM-SSB-SC');p=abs(np.fft.fft(z))**2;f=np.fft.fftfreq(len(z));self.assertLess(p[f<0].sum()/p[f>0].sum(),1e-20)
        self.assertAlmostEqual(abs(analog_modulator(m,'AM-DSB-WC').mean()),1)
        np.testing.assert_allclose(abs(analog_modulator(m,'FM')),1,atol=1e-12)
    def test_rates(self):
        t=np.arange(FS//4)/FS;z=np.exp(2j*np.pi*600*t);tx=change_rate(z,FS,RADIO_FS);rx=change_rate(tx,RADIO_FS,FS);self.assertEqual(len(tx),RADIO_FS//4);np.testing.assert_allclose(rx[64:-64],z[64:-64],atol=.003);self.assertEqual(receiver_windows(tx,RADIO_FS).shape,(3,1024,2))
    def test_generated_message(self):
        for bandwidth in (1500,3000):
            m = generated_message(42, bandwidth)
            self.assertEqual(len(m), FS//4)
            self.assertAlmostEqual(np.max(abs(m)),1.0)
            np.testing.assert_array_equal(m, generated_message(42, bandwidth))
            self.assertFalse(np.array_equal(m, generated_message(43, bandwidth)))
            for mode in MODES:
                iq = change_rate(analog_modulator(m,mode),FS,RADIO_FS)
                self.assertEqual(receiver_windows(iq,RADIO_FS).shape,(3,1024,2))
    def test_invalid(self):
        for a in (np.zeros(2048,dtype=complex),np.zeros(100,dtype=complex),np.ones(2000)):
            with self.assertRaises(ValueError):receiver_windows(a)
    def test_radio_configuration(self):
        class Mock:
            def tx(self,x):self.samples=x
        tx=Mock();rx=Mock();configure_tx(tx,np.ones(1024,complex),2500000000,-50);configure_rx(rx,2500000000,20)
        self.assertEqual(tx.tx_lo,rx.rx_lo);self.assertEqual(tx.sample_rate,rx.sample_rate);self.assertTrue(tx.tx_cyclic_buffer);self.assertLess(np.max(abs(tx.samples)),2**14)
if __name__=='__main__':unittest.main()
