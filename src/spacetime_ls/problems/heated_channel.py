"""Analytic reservoir heating data, independent of numerical-reference accuracy."""

from dataclasses import dataclass
from functools import partial
from itertools import product

import ngsolve as ng
import numpy as np

from ..problem import Problem


def positive(x):
    return ng.IfPos(x, x, 0) if isinstance(x, ng.CoefficientFunction) else np.maximum(x, 0)


def ramp(z, derivative=0):
    """Clamped quintic and its analytic first derivative."""
    symbolic = isinstance(z, ng.CoefficientFunction)
    x = ng.IfPos(z, ng.IfPos(1-z, z, 1), 0) if symbolic else np.clip(z, 0, 1)
    if derivative == 0:
        return x**3*(10+x*(-15+6*x))
    if derivative == 1:
        return 30*x*x*(1-x)**2
    raise ValueError('Only ramp derivatives 0 and 1 are supported')


@dataclass(frozen=True)
class HeatedSettings:
    final_time: float = 2.
    tau: float = .08
    a_initial: float = 1.
    a_slope: float = .15
    alpha: float = 4.
    x_interfaces: tuple = (.45, .55)
    y_interfaces: tuple = (.25, .75)
    kappa_y: tuple = (.002, .006, .002)
    kappa_outside: float = .12
    connector_closed: float = .03
    opening_start: float = .9
    opening_duration: float = .6
    heating_duration: float = .5
    bath_center: float = .5
    bath_half_width: float = .25
    modes: int = 64
    degree: int = 6
    x_elements: tuple = (4, 1, 4)
    rtol: float = 2e-9
    atol: float = 2e-11
    time_step: float = .01
    projection_order: int = 256
    root_tolerance: float = 2e-13

    def __post_init__(self):
        for name in ('x_interfaces','y_interfaces','kappa_y','x_elements'):
            object.__setattr__(self,name,tuple(getattr(self,name)))
        if any(not 0<a<b<1 for a,b in (self.x_interfaces,self.y_interfaces)):
            raise ValueError('Invalid heated-channel material interfaces')
        if (self.kappa_y[0]!=self.kappa_y[2] or abs(sum(self.y_interfaces)-1)>1e-14
                or self.bath_center!=.5):
            raise ValueError('The reference requires transverse reflection symmetry')
        if (min(self.tau,self.final_time,self.alpha,self.a_initial,*self.kappa_y,
                self.connector_closed,self.kappa_outside,self.opening_duration,self.heating_duration)>0
                and self.a_slope>=0 and self.connector_closed<=self.kappa_outside):
            pass
        else:
            raise ValueError('Conductivities must be positive and nondecreasing')
        if not 0<self.bath_half_width<=.5 or not 0<self.atol<self.rtol<1e-4:
            raise ValueError('Invalid bath or reference tolerance')
        if (type(self.degree) is not int or self.degree<3 or self.modes<2 or
                any(type(n) is not int or n<1 for n in self.x_elements) or
                not 0<self.time_step<=.05 or self.projection_order<128 or self.root_tolerance<=0):
            raise ValueError('Invalid high-order reference resolution')


def connector(t, s):
    """Smoothly open the resistive strip while keeping conductivity positive."""
    return s.connector_closed+(s.kappa_outside-s.connector_closed)*ramp(
        (t-s.opening_start)/s.opening_duration)


def bath(y,s):
    return positive(1-((y-s.bath_center)/s.bath_half_width)**2)**3


def absorbing(x,y,t,settings):
    return settings.alpha*ramp(t/settings.heating_duration)*bath(y,settings)


def conductivities(x,y,t,s,region=None):
    kc=connector(t,s)
    if region is not None:
        kx=kc if region[0]==1 else s.kappa_outside
        ky=s.kappa_y[region[1]]
    else:
        if isinstance(x,ng.CoefficientFunction):
            kx=ng.IfPos(x-s.x_interfaces[0],ng.IfPos(s.x_interfaces[1]-x,kc,s.kappa_outside),s.kappa_outside)
        else:
            kx=np.where((np.asarray(x)>s.x_interfaces[0])&(np.asarray(x)<s.x_interfaces[1]),kc,s.kappa_outside)
        if isinstance(y,ng.CoefficientFunction):
            ky=ng.IfPos(y-s.y_interfaces[0],ng.IfPos(s.y_interfaces[1]-y,s.kappa_y[1],s.kappa_y[2]),s.kappa_y[0])
        else:
            ky=np.asarray(s.kappa_y)[np.searchsorted(s.y_interfaces,y)]
    a=s.a_initial+s.a_slope*t
    return a*kx,a*ky


def coefficients(x,y,t,settings,region=None):
    kx,ky=conductivities(x,y,t,settings,region)
    return (1,settings.tau/kx,settings.tau/ky),(0,1/kx,1/ky)



def make_problem(alpha=None,settings=None):
    s=settings if isinstance(settings,HeatedSettings) else HeatedSettings(**(settings or {}))
    if alpha is not None and alpha!=s.alpha:
        raise ValueError('alpha must agree with the heated-channel settings')
    return Problem('heated_channel',s.alpha,lambda x,y,t:(0,0,0),lambda x,y,t:(0,0,0),
                   partial(absorbing,settings=s),final_time=s.final_time,
                   coefficients=partial(coefficients,settings=s),
                   material_coefficients=tuple(partial(coefficients,settings=s,region=region)
                                              for region in product(range(3),repeat=2)),
                   x_interfaces=s.x_interfaces,y_interfaces=s.y_interfaces,reference_settings=s)
