"""Independent conforming temperature/flux reference for errors and GIFs."""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre as L
from scipy import __version__ as scipy_version
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, block_diag, csr_matrix, eye

from .modal import modes, quadrature, spatial_values
from .problems.heated_channel import bath, ramp, connector

FORMAT = 'temperature-flux-telegraph-quintic-v2'


def x_discretization(s):
    """Consistent (not lumped) mass/stiffness on fitted Lobatto nodal elements."""
    p=s.degree
    roots=np.real_if_close(L.Legendre.basis(p).deriv().roots())
    if np.iscomplexobj(roots):raise ValueError('Nonreal Lobatto nodes')
    nodes=np.r_[-1.,np.sort(roots),1.]
    transform=np.linalg.inv(L.legvander(nodes,p))
    z,w=L.leggauss(p+2)
    values=L.legvander(z,p)@transform
    derivatives=L.legvander(z,p-1)@L.legder(transform,axis=0)
    bounds=np.array((0.,*s.x_interfaces,1.))
    edges=np.concatenate(([0.],*(np.linspace(a,b,n+1)[1:] for a,b,n in zip(bounds,bounds[1:],s.x_elements))))
    ne=len(edges)-1;size=ne*p+1
    mass=np.zeros((size,size));outside=mass.copy();inside=mass.copy()
    for e,(a,b) in enumerate(zip(edges,edges[1:])):
        ids=np.arange(e*p,e*p+p+1);ix=np.ix_(ids,ids)
        mass[ix]+=(values.T*w)@values*(b-a)/2
        target=inside if s.x_interfaces[0]<(a+b)/2<s.x_interfaces[1] else outside
        target[ix]+=(derivatives.T*w)@derivatives*2/(b-a)
    return edges,transform,mass[1:,1:],outside[1:,1:],inside[1:,1:]


def quintic(value,first,second,times):
    """Endpoint Hermite coefficients in normalized time; derivatives are explicit."""
    h=np.diff(times).reshape((-1,)+(1,)*(value.ndim-1))
    c0=value[:-1];c1=h*first[:-1];c2=h*h*second[:-1]/2
    d=value[1:]-c0-c1-c2;d1=h*first[1:]-c1-2*c2;d2=h*h*second[1:]-2*c2
    return np.stack((c0,c1,c2,10*d-4*d1+d2/2,-15*d+7*d1-d2,6*d-3*d1+d2/2),axis=-1)


class HeatedReference:
    def __init__(self,settings):
        self.settings=settings
        source=Path(__file__).parent
        files=('heated_reference.py','problems/heated_channel.py','modal.py')
        code=b''.join((source/f).read_bytes() for f in files)
        identity=dict(format=FORMAT,problem='heated_channel',physical_and_accuracy=asdict(settings),
                      versions=dict(numpy=np.__version__,scipy=scipy_version),
                      mode_selection='symmetric Neumann modes including constant; ordinary L2 orthonormal')
        self.key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()+code).hexdigest()
        cache=Path('local_dev/reference')/self.key;cache.mkdir(parents=True,exist_ok=True)
        self.cache=cache
        if not all((cache/name).exists() for name in ('reference.npz','metadata.json')):
            arrays,report=self.generate()
            np.savez(cache/'reference.tmp.npz',**arrays)
            (cache/'metadata.json').write_text(json.dumps(dict(**identity,checks=report),indent=2)+'\n')
            (cache/'reference.tmp.npz').replace(cache/'reference.npz')
        with np.load(cache/'reference.npz') as data:self.data={k:data[k] for k in data.files}
        self.report=json.loads((cache/'metadata.json').read_text())['checks']
        self._reconstruct_flux()

    def _reconstruct_flux(self):
        """Integrate heat balance from the reservoir, keeping the flux continuous.

        j_x=sum p_n Y_n, j_y=sum q_n k_y Y'_n. The reservoir fixes p_n(1).
        Differentiating these actual polynomials is used to check the PDE defect.
        """
        d=self.data;s=self.settings;u=d['polys'];q=d['qpolys']
        h=np.diff(d['times'])[:,None,None,None,None]
        ut=np.zeros_like(u);ut[...,:-1]=u[...,1:]*np.arange(1,6)/h
        integrand=ut-d['nu'][None,None,:,None,None]*q
        anti=L.legint(integrand,axis=3)*np.diff(d['xedges'])[None,:,None,None,None]/2
        right=anti.sum(axis=3)
        left=np.einsum('tenkd,k->tend',anti,(-1.)**np.arange(anti.shape[3]))
        whole=right-left
        suffix=np.cumsum(whole[:,::-1],axis=1)[:,::-1]-whole
        z=np.clip(d['times']/s.heating_duration,0,1)
        r=ramp(z);rt=ramp(z,1)/s.heating_duration
        rtt=60*z*(1-z)*(1-2*z)/s.heating_duration**2
        reservoir=quintic(r,rt,rtt,d['times'])
        boundary=s.alpha*(u[:,-1].sum(axis=2)-d['beta'][None,:,None]*reservoir[:,None,:])
        p=-anti
        p[:,:,:,0,:]+=right+suffix+boundary[:,None,:,:]
        # A common x degree simplifies vectorized evaluation of all three fields.
        self.fields=np.stack((np.pad(u,((0,0),(0,0),(0,0),(0,1),(0,0))),p,
                              np.pad(q,((0,0),(0,0),(0,0),(0,1),(0,0)))),axis=3)

    def modal_values(self,x,t,*,dx=0,dt=0):
        """u_n, p_n, q_n at paired x,t points; derivatives of the interpolants."""
        d=self.data;x,t=np.broadcast_arrays(x,t);x=x.ravel();t=t.ravel()
        if (np.any(x<0) or np.any(x>1) or np.any(t<0) or np.any(t>self.settings.final_time)
                or dx not in (0,1) or dt not in (0,1,2)):
            raise ValueError('Invalid reference coordinates or derivative')
        it=np.clip(np.searchsorted(d['times'],t,side='right')-1,0,len(d['times'])-2)
        ix=np.clip(np.searchsorted(d['xedges'],x,side='right')-1,0,len(d['xedges'])-2)
        ne=len(d['xedges'])-1;group=it*ne+ix
        count=len(d['nu'])
        result=np.empty((len(x),count,3))
        for key in np.unique(group):
            chosen=np.flatnonzero(group==key);ti,e=divmod(int(key),ne)
            h=d['times'][ti+1]-d['times'][ti];width=d['xedges'][e+1]-d['xedges'][e]
            z=(t[chosen]-d['times'][ti])/h
            local=2*(x[chosen]-d['xedges'][e])/width-1
            c=self.fields[ti,e]
            if dx:c=L.legder(c,axis=2)*2/width
            for _ in range(dt):c=c[...,1:]*np.arange(1,c.shape[-1])/h
            # Small dense contractions, without allocating a points x modes x degrees tensor.
            basis=(L.legvander(local,c.shape[-2]-1)[:,:,None]*z[:,None,None]**np.arange(c.shape[-1])).reshape(len(chosen),-1)
            result[chosen]=(basis@c.reshape(-1,basis.shape[1]).T).reshape(len(chosen),count,3)
        return result

    def state(self,x,y,t):
        """Stored state (temperature, -j_x, -j_y) at paired NumPy points."""
        x,y,t=np.broadcast_arrays(x,y,t)
        if np.any(y<0) or np.any(y>1):raise ValueError('Invalid reference y coordinate')
        # Tensor-like FE meshes repeat many coordinates. Reuse exactly equal
        # points within each batch, without rounding or truncating the modes.
        xt,ix=np.unique(np.column_stack((x.ravel(),t.ravel())),axis=0,return_inverse=True)
        yy,iy=np.unique(y,return_inverse=True);iy=iy.ravel()
        modes=self.modal_values(*xt.T)[ix]
        Y,F=spatial_values(self.data['nu'],self.data['ystates'],self.data['yb'],self.data['ky'],yy)
        Y,F=Y[:,iy],F[:,iy]
        return np.stack((np.sum(modes[:,:,0]*Y.T,axis=1),
                         -np.sum(modes[:,:,1]*Y.T,axis=1),
                         -np.sum(modes[:,:,2]*F.T,axis=1)),axis=-1).reshape(x.shape+(3,))

    def residual_check(self,order=8):
        """Weighted strong residual of this conforming reference, not an ODE identity.

        Transverse orthogonality integrates y analytically. The boundary tail is
        measured against the unprojected analytic datum. Time derivatives below
        differentiate the actual quintic representation, independently of rhs().
        """
        d=self.data;s=self.settings
        x,wx=quadrature(d['xedges'],s.degree+3)
        times,wt=quadrature(d['times'],order)
        volume=0.;balance=0.;state2=0.
        for t,w in zip(times,wt):
            values=self.modal_values(x,t);deriv=self.modal_values(x,t,dt=1)
            dx=self.modal_values(x,t,dx=1)
            u,p,q=values.transpose(2,0,1);ut,pt,qt=deriv.transpose(2,0,1)
            ux,px,_=dx.transpose(2,0,1)
            a=s.a_initial+s.a_slope*t
            kx=a*np.where((x>s.x_interfaces[0])&(x<s.x_interfaces[1]),connector(t,s),s.kappa_outside)
            r0=ut+px-d['nu']*q
            rx=s.tau*pt+p+kx[:,None]*ux
            ry=s.tau*qt+q+a*u
            volume+=w*float(wx@np.sum(r0*r0+rx*rx/(s.tau*kx[:,None])+d['nu']*ry*ry/(s.tau*a),axis=1))
            balance=max(balance,float(np.max(abs(r0))))
            state2+=w*float(wx@np.sum(u*u+s.tau*p*p/kx[:,None]+s.tau/a*d['nu']*q*q,axis=1))
        boundary=s.alpha*self.report['boundary_profile_tail_L2']**2*float(wt@(ramp(times/s.heating_duration)**2))
        return dict(eta_volume=float(np.sqrt(volume)),eta_absorbing=float(np.sqrt(boundary)),
                    eta=float(np.sqrt(volume+boundary)),heat_balance_max=balance,
                    state_norm=float(np.sqrt(state2)),time_gauss_points=order,x_gauss_points=s.degree+3)

    def diagnostics(self):
        """Cache an independently integrated residual and a conservative state allowance."""
        path=self.cache/'diagnostics.json'
        if path.exists():return json.loads(path.read_text())
        coarse=self.residual_check(8);fine=self.residual_check(10)
        T=self.settings.final_time
        # E' <= E/T + T*||Lw||^2_(M^-1) + ||beta w||^2_G/2, E(0)=0.
        # Integrating Gronwall bounds ||w||^2_L2(M) by the expression below.
        # Dissipativity follows from positive, nondecreasing conductivities.
        state_bound=np.sqrt(np.expm1(1)*(T*T*fine['eta_volume']**2+T/2*fine['eta_absorbing']**2))
        result=dict(kind='numerical conforming temperature and flux reference',cache_key=self.key,
                    parameters=asdict(self.settings),checks=self.report,residual=fine,
                    residual_quadrature_change=abs(fine['eta']-coarse['eta']),
                    state_error_bound=float(state_bound),
                    bound_description='sqrt((exp(1)-1)*(T^2*eta_ref_volume^2+T/2*eta_ref_absorbing^2)); '
                        'zero initial state, conservative traces and M_t-N-N* <= 0; '
                        'numerically integrated bound, not interval-certified; excludes FE error quadrature')
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(result,indent=2)+'\n')
        temporary.replace(path)
        return result

    def generate(self):
        s=self.settings
        yb=np.array((0.,*s.y_interfaces,1.));ky=np.array(s.kappa_y)
        nu,ys,checks=modes(yb,ky,2*s.modes-1,s.root_tolerance,s.projection_order)
        nu,ys=nu[::2],ys[::2]
        def project(order):
            y,w=quadrature(tuple(sorted(set(yb)|{s.bath_center-s.bath_half_width,s.bath_center+s.bath_half_width})),order)
            Y=spatial_values(nu,ys,yb,ky,y)[0]
            beta=Y@(w*bath(y,s))
            tail=float(np.sum(w*(bath(y,s)-beta@Y)**2))
            return beta,tail
        beta,tail=project(s.projection_order);fine,tail_fine=project(2*s.projection_order)
        edges,transform,M,Ao,Ac=x_discretization(s)
        size=len(M);nm=len(nu);e=np.zeros(size);e[-1]=1
        mi=np.linalg.inv(M);out=mi@Ao;inside=mi@Ac
        robin=s.alpha*np.outer(mi@e,e);damp=np.eye(size)+s.tau*robin
        load=mi@e
        def rhs(t,state):
            u,v,q=state.reshape(nm,3,size).transpose(1,0,2)
            a=s.a_initial+s.a_slope*t;kc=connector(t,s)
            force=s.alpha*(ramp(t/s.heating_duration)+s.tau/s.heating_duration*ramp(t/s.heating_duration,1))
            acceleration=(force*beta[:,None]*load-u@(a*(s.kappa_outside*out+kc*inside)+robin).T
                          -a*nu[:,None]*u-v@damp.T)/s.tau
            return np.stack((v,acceleration,(-a*u-q)/s.tau),axis=1).ravel()
        I=eye(size,format='csr');D=csr_matrix(-damp/s.tau)
        def jac(t,state):
            a=s.a_initial+s.a_slope*t;kc=connector(t,s)
            A=csr_matrix(-(a*(s.kappa_outside*out+kc*inside)+robin)/s.tau)
            return block_diag([bmat([[None,I,None],[A-a*n/s.tau*I,D,None],
                                     [-a/s.tau*I,None,-I/s.tau]],format='csc')
                               for n in nu],format='csc')
        landmarks=sorted(set([0.,s.final_time]+[t for t in (s.heating_duration,s.opening_start,s.opening_start+s.opening_duration) if 0<t<s.final_time]))
        times=np.concatenate(([0.],*(np.linspace(a,b,int(np.ceil((b-a)/s.time_step))+1)[1:] for a,b in zip(landmarks,landmarks[1:]))))
        history=np.zeros((len(times),nm,3,size));state=np.zeros(nm*3*size)
        stats=dict(nfev=0,njev=0,nlu=0)
        for start,end in zip(landmarks,landmarks[1:]):
            chosen=np.flatnonzero((times>start+1e-14)&(times<=end+1e-14))
            sol=solve_ivp(rhs,(start,end),state,method='BDF',jac=jac,rtol=s.rtol,atol=s.atol,
                          t_eval=times[chosen],max_step=.04)
            if not sol.success:raise RuntimeError(sol.message)
            history[chosen]=sol.y.T.reshape(-1,nm,3,size);state=sol.y[:,-1]
            for k in stats:stats[k]+=getattr(sol,k)
        first=np.stack([rhs(t,z.ravel()).reshape(nm,3,size) for t,z in zip(times,history)])
        u,v,q=history.transpose(2,0,1,3)
        acceleration=first[:,:,1,:]
        qt=first[:,:,2,:]
        qtt=-(s.a_slope*u+(s.a_initial+s.a_slope*times[:,None,None])*v+qt)/s.tau
        ids=np.arange(len(edges)-1)[:,None]*s.degree+np.arange(s.degree+1)
        # Legendre coefficients in x and quintic coefficients in normalized time.
        def polynomial(value,first,second):
            nodes=np.pad(quintic(value,first,second,times),((0,0),(0,0),(1,0),(0,0)))
            return np.einsum('ij,tnejk->tenik',transform,nodes[:,:,ids,:],optimize=True)
        polys=polynomial(u,v,acceleration)
        qpolys=polynomial(q,qt,qtt)
        return dict(xedges=edges,yb=yb,ky=ky,nu=nu,ystates=ys,times=times,polys=polys,
                    qpolys=qpolys,beta=beta),dict(
            transverse_modes=checks,retained_symmetric_modes=nm,projection_difference=float(np.max(abs(beta-fine))),
            boundary_profile_tail_L2=float(np.sqrt(tail_fine)),tail_quadrature_difference=abs(tail-tail_fine),
            x_degree=s.degree,x_elements=list(s.x_elements),x_free_dofs=size,
            time_intervals=len(times)-1,time_method='BDF, sparse block Jacobian; consistent quintic evaluation',
            **stats)

    def temperature(self,x,y,t):
        """Temperature on a tensor grid, returned with shape (len(y),len(x))."""
        d=self.data;x=np.asarray(x);y=np.asarray(y)
        if (x.ndim!=1 or y.ndim!=1 or not 0<=t<=self.settings.final_time
                or np.any(x<0) or np.any(x>1) or np.any(y<0) or np.any(y>1)):
            raise ValueError('Invalid reference grid or time')
        it=np.clip(np.searchsorted(d['times'],t,side='right')-1,0,len(d['times'])-2)
        z=(t-d['times'][it])/(d['times'][it+1]-d['times'][it])
        coeff=np.einsum('enkd,d->enk',d['polys'][it],z**np.arange(6))
        values=np.zeros((len(d['nu']),len(x)))
        regions=np.clip(np.searchsorted(d['xedges'],x,side='right')-1,0,len(d['xedges'])-2)
        for e in np.unique(regions):
            chosen=regions==e
            local=2*(x[chosen]-d['xedges'][e])/(d['xedges'][e+1]-d['xedges'][e])-1
            values[:,chosen]=coeff[e]@L.legvander(local,coeff.shape[-1]-1).T
        Y=spatial_values(d['nu'],d['ystates'],d['yb'],d['ky'],y)[0]
        return Y.T@values


@lru_cache(maxsize=1)
def reference(settings):
    return HeatedReference(settings)
