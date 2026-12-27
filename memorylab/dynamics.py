"""Conditional Bloch evolution for a classical two-state environment."""
import numpy as np
from scipy.linalg import expm

TIME = np.arange(1025)/64
OBS = np.arange(12,193,12)
TARGET = np.arange(256,1025,64)
INIT = np.vstack([np.eye(3),np.zeros((3,3))])
X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1.,-1.])
PAULI = np.stack([X,Y,Z])
BASIS = np.array([[np.kron(a,b.T) for b in PAULI] for a in PAULI])


def cross(x, y, z):
    """Matrix for h cross r in right-handed Bloch coordinates."""
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def generator(omega, detuning, amplitude, switching, gamma):
    """State order is the sum and difference of unnormalized conditional vectors."""
    if not np.isfinite([omega,detuning,amplitude,switching,gamma]).all():
        raise ValueError("Nonfinite inputs")
    if min(amplitude,switching,gamma)<0:
        raise ValueError("Noise parameters must be nonnegative")
    drift = cross(omega,0.,detuning)-np.diag([gamma,gamma,0.])
    coupling = cross(0,0,amplitude)
    return np.block([[drift,coupling],[coupling,drift-2*switching*np.eye(3)]])


def propagate(params, dt=1/64, steps=1024):
    """All three positive Pauli-axis preparations, one step exponential."""
    if dt<=0 or steps<1:
        raise ValueError("Invalid time grid")
    a = expm(generator(*params)*dt)
    state = np.empty((steps+1,6,3))
    state[0] = INIT
    stride = 1
    while stride<=steps:
        count = min(stride,steps-stride+1)
        state[stride:stride+count] = a@state[:count]
        a = a@a
        stride *= 2
    return state[:,:3]


def forecast(params):
    return propagate(params,dt=1.,steps=16)[4:]


def choi(m):
    """Normalized state (channel tensor identity) acting on |Phi+>."""
    return (np.eye(4)+np.einsum('...ij,ijab->...ab',m,BASIS))/4


def minimum_cp(m):
    return np.linalg.eigvalsh(choi(m))[...,0]


def coherence(t,v,k,gamma=0.):
    """Zero-drive complex coherence envelope, including the repeated-root limit."""
    t = np.asarray(t)
    d = np.sqrt(complex(k*k-v*v))
    if abs(d)<1e-8:
        return np.exp(-(k+gamma)*t)*(1+k*t)
    return (.5*((1+k/d)*np.exp((d-k-gamma)*t)
               +(1-k/d)*np.exp((-d-k-gamma)*t))).real



def trace_rms(reference, estimate):
    """Root mean square trace distance over uniform pure inputs for physical maps."""
    return np.sqrt(np.sum((reference-estimate)**2,axis=(-1,-2))/12)


def backflow(maps, directions):
    """Largest sampled trace-distance revival sum for fixed antipodal inputs."""
    lengths = np.linalg.norm(maps@directions.T,axis=-2)
    gain = np.maximum(0,np.diff(lengths,axis=0)).sum(0)
    return gain.max()


def sphere(n):
    j = np.arange(n)
    z = (j+.5)/n
    phi = np.pi*(3-np.sqrt(5))*j
    a = np.sqrt(1-z*z)
    return np.vstack([np.eye(3),np.column_stack([a*np.cos(phi),a*np.sin(phi),z])])
