import unittest
import numpy as np
from memorylab.information import sensitivity, information
from memorylab.dynamics import propagate


class TestInformation(unittest.TestCase):
    def setUp(self):
        self.p=np.array([1.,-.25,.9,.35,.04])
        self.m,self.j=sensitivity(self.p)

    def test_tangent(self):
        for i in range(2):
            delta=np.eye(5)[i+2]*1e-5
            def f(h):
                return propagate(self.p*np.exp(h),steps=16,dt=12/64)[1:]
            np.testing.assert_allclose((f(delta)-f(-delta))/2e-5,self.j[...,i],atol=3e-9)

    def test_monotone(self):
        full=information(self.m,self.j,256)
        early=information(self.m[:8],self.j[:8],256)
        self.assertGreater(np.linalg.eigvalsh(full-early).min(),0)
        np.testing.assert_allclose(8*full,information(self.m,self.j,2048))

    def test_decoupled(self):
        self.p[2]=0
        _,j=sensitivity(self.p)
        np.testing.assert_allclose(j,0,atol=1e-12)
