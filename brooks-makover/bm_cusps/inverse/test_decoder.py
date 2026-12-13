import json,unittest,math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from relative_decoder import g,h,weight,decode,ELL3,ELL4

class Test(unittest.TestCase):
    def test_filter(self):
        self.assertAlmostEqual(weight(),.4972325992250564,places=11)
        self.assertAlmostEqual(float(g(0)),1)
        self.assertEqual(float(g(ELL4)),0)
        self.assertEqual(float(g(2*ELL3)),0)
        for r in (0,.5,2,5):
            val=quad(lambda u: 2*float(g(u))*math.cos(r*u),0,2.55,epsabs=1e-8)[0]
            self.assertAlmostEqual(val,float(h(.25+r*r)),places=6)
        self.assertGreater(float(h(0)),float(h(.25)))
    def test_data(self):
        root=Path(__file__).parent/'results'
        ref=json.loads((root/'reference_h012.json').read_text())
        for name,truth in [('target_h012.json',2),('control0_h012.json',0),('control1_h012.json',1)]:
            x=json.loads((root/name).read_text()); self.assertEqual(decode(x,ref,0)['nearest_integer'],truth)
        with self.assertRaises(ValueError): decode(dict(ref,h=.9),ref,0)
        self.assertEqual(decode(ref,ref,0)['count_raw'],0)
if __name__=='__main__': unittest.main()
