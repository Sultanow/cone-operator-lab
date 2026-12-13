import unittest
import numpy as np
from decode_lengths import bank
from relative_decoder import length,g
import math
class TestBank(unittest.TestCase):
    def test_roundtrip(self):
        _,B=bank(); d=np.array([2,0,3,-4,2]); np.testing.assert_allclose(np.linalg.lstsq(B,B@d,rcond=None)[0],d,atol=1e-10)
    def test_repetitions(self):
        ts,B=bank(); t=ts[-1]; l=length(3)
        self.assertAlmostEqual(B[-1,0],sum(l/math.sinh(q*l/2)*float(g(q*l,t-.25,.25,4)) for q in (1,2)))
        self.assertAlmostEqual(2*l,length(7))
    def test_invalid_support(self):
        with self.assertRaises(ValueError): bank(T=4.2)
if __name__=='__main__':unittest.main()
