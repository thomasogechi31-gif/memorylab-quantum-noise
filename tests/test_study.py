"""Fast analytical, invariant, inference and split checks for both editions."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import expm
from memorylab.dynamics import (generator, propagate, forecast, TIME, OBS, TARGET,
                                minimum_cp, choi, coherence, trace_rms, sphere, backflow)
from memorylab.data import design, observe, COHORT, N
from memorylab.validate import matrix_reference
from memorylab.learn import radius, physical, measure
from memorylab.inference import infer, refine

P = (1.14,-.31,.82,.35,.04)
close = np.testing.assert_allclose


class TestDynamics(unittest.TestCase):
    def test_identity(self):
        close(propagate(P)[0],np.eye(3))

    def test_underdamped(self):
        close(propagate((0,0,1,.2,0))[:,0,0],coherence(TIME,1,.2),atol=1e-12)

    def test_critical(self):
        close(propagate((0,0,.5,.5,.01))[:,1,1],coherence(TIME,.5,.5,.01),atol=1e-12)

    def test_overdamped(self):
        close(propagate((0,0,.3,1,0))[:,1,1],coherence(TIME,.3,1),atol=1e-12)

    def test_static_limit(self):
        close(coherence(TIME,.7,0),np.cos(.7*TIME),atol=1e-14)

    def test_rabi_sign(self):
        close(propagate((1,0,0,1,0),np.pi/2,1)[1,:,2],[0,-1,0],atol=1e-12)

    def test_orthogonal(self):
        m = propagate((.6,.2,0,1,0))
        close(np.linalg.det(m),1,atol=1e-11)

    def test_semigroup_when_uncoupled(self):
        m = propagate((1,.1,0,.6,.025))
        close(m[27]@m[39],m[66],atol=1e-12)

    def test_nonsemigroup(self):
        m = propagate(P)
        self.assertGreater(np.linalg.norm(m[64]@m[64]-m[128]),.01)

    def test_doubling(self):
        close(propagate(P,dt=.07,steps=37)[-1],expm(generator(*P)*.07*37)[:3,:3],atol=1e-12)

    def test_density_reference(self):
        close(matrix_reference(P,TIME[::64]),propagate(P)[::64],rtol=0,atol=1e-9)

    def test_bad_rates(self):
        for v in (-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                generator(1,0,.5,v,0)

    def test_coarse_forecast(self):
        close(forecast(P),propagate(P)[TARGET],atol=1e-11)


class TestChannels(unittest.TestCase):
    def test_choi_identity(self):
        close(np.linalg.eigvalsh(choi(np.eye(3))),[0,0,0,1],atol=1e-12)

    def test_choi_depolarized(self):
        close(choi(np.zeros((3,3))),np.eye(4)/4)

    def test_transposition_not_cp(self):
        self.assertAlmostEqual(minimum_cp(np.diag([1,-1,1])),-.5)

    def test_channel(self):
        self.assertGreater(minimum_cp(propagate(P)).min(),-1e-10)

    def test_partial_trace(self):
        for m in forecast(P):
            close(choi(m).reshape(2,2,2,2).trace(axis1=0,axis2=2),np.eye(2)/2)

    def test_rms(self):
        self.assertAlmostEqual(trace_rms(np.eye(3),np.zeros((3,3))),.5)

    def test_axes(self):
        close(np.linalg.norm(sphere(64),axis=1),1)

    def test_revivals(self):
        self.assertGreater(backflow(propagate((0,0,1,0,0)),sphere(4)),2)
        self.assertLess(backflow(propagate((0,0,0,1,.1)),sphere(4)),1e-11)


class TestLearning(unittest.TestCase):
    def test_time_leakage(self):
        self.assertLess(OBS.max(),TARGET.min())

    def test_groups(self):
        data = pd.read_csv("results/design.csv")
        self.assertTrue(data.uid.is_unique)
        self.assertEqual(len(data),N*len(COHORT))
        self.assertEqual(data.groupby("uid").split.nunique().max(),1)
        self.assertLess(data.query("split=='slow'").switching.max(),.18)
        self.assertGreater(data.query("split=='drive'").omega.min(),1.55)

    def test_rate_map(self):
        close(physical(np.array([[P[0],P[1],P[4]]]),np.log([P[2:4]]))[0],forecast(P))

    def test_shots(self):
        counts = observe(np.array([-1.,1.]),256,np.random.default_rng(1))
        np.testing.assert_array_equal(counts,[0,256])

    def test_invalid_measurement(self):
        with self.assertRaises(ValueError):
            infer(np.array([[1,0,.05]]),np.full((1,16,3,3),300),256,Path("."))

    def test_quantile(self):
        self.assertEqual(radius(np.arange(19)),17)

    def test_zero_loss(self):
        m = np.stack([forecast(P)]*20)
        result = measure(m,m,np.arange(10))
        close(result["mean_error"],0)
        close(result["covered"],1)

    def test_model_reload(self):
        df = pd.read_csv("results/design.csv")
        e = pd.read_csv("results/estimates.csv")
        for s,shots in enumerate((256,2048)):
            ref = e.query("shots==@shots").iloc[::569]
            ids = ref.uid.values
            controls = df.loc[ids,["omega","detuning","gamma"]].values
            with np.load("results/learning.npz") as z:
                x = z["counts"][ids,s]
            close(infer(controls,x,shots,Path(".")),ref[["v_hat","k_hat"]],atol=1e-9)

    def test_noiseless_fit(self):
        m = propagate(P)[OBS]
        v,ok,_ = refine([P[0],P[1],P[4]],(1+m)*1024,2048,[.7,.5])
        self.assertTrue(ok)
        close(v,P[2:4],atol=1e-5)
