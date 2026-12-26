import unittest
import numpy as np
from experiments.ink.tones import coverage,guide,threshold,early_ink
from experiments.ink.layout import match


class InkTests(unittest.TestCase):
    def test_subpixels(self):
        blocks=[np.array([255]*i+[0]*(4-i),'B').reshape(2,2) for i in range(5)]
        m=coverage(np.hstack(blocks),2)
        np.testing.assert_array_equal(m,[[0,.25,.5,.75,1]])
        np.testing.assert_array_equal(guide(np.full((1,5),128,'B'),m),[[192,160,128,96,64]])
        with self.assertRaises(ValueError):coverage(np.zeros((5,6)),2)

    def test_identity_and_polarity(self):
        x=np.arange(256,dtype='B')
        np.testing.assert_array_equal(guide(x,.5),x)
        self.assertTrue(np.all(guide(x,0.)>=x))
        self.assertTrue(np.all(guide(x,1.)<=x))
        np.testing.assert_allclose(threshold(np.full((15,30),200,'B')),170,atol=.01)

    def test_early_ink(self):
        x=np.full(5,128,'B')
        m=np.arange(5)/4
        np.testing.assert_array_equal(early_ink(x,m),[192,119,101,82,64])
        np.testing.assert_array_equal(early_ink(x,m,True),[192,110,73,37,0])
        for black in (True,False):
            ramp=np.arange(256,dtype='B')
            np.testing.assert_array_equal(early_ink(ramp,.125,black),ramp)
            for strength in (.25,.5,.75,1):
                self.assertTrue(np.all(early_ink(ramp,strength,black)<=ramp))

    def test_one_to_one(self):
        b=[0,0,100,20]
        self.assertEqual(len(match([b,b],[b])),1)
        self.assertFalse(match([b],[[0,20,100,40]]))
