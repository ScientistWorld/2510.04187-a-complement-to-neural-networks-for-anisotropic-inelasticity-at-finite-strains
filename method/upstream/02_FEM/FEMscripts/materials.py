import jax
import jax.numpy as jnp
from FEMscripts.helpers_materials import vec2ten, ten2vec, basic_invars, stress_invars, mixed_invars
from FEMscripts.iterate_sqrtm import matrix_sqrt_newton_schulz
from FEMscripts.rotateR import rotate_matrix

class Schroeder2008ani():
    """
    In analogy to:
    https://doi.org/10.1016/j.jmps.2008.08.008
    """
    def __init__(self,
                eq_a, eq_b, eq_c,
                eq_eta, eq_alpha, eq_beta, eq_m,
                neq_a, neq_b, neq_c,
                neq_eta, neq_alpha, neq_beta, neq_m,
                tau):
        """
        Parameters:
        equilibrium branch
        a , b , c

        non-equilibrium branch
        a, b, c
        """
        self.eq_a = eq_a
        self.eq_b = eq_b
        self.eq_c = eq_c
        self.eq_d = 2. * eq_a + 4. * eq_b + 2. * eq_c + 2. * eq_eta

        self.eq_eta   = eq_eta
        self.eq_alpha = eq_alpha
        self.eq_beta  = eq_beta
        self.eq_m     = eq_m

        self.neq_a = neq_a
        self.neq_b = neq_b
        self.neq_c = neq_c
        self.neq_d = 2. * neq_a + 4. * neq_b + 2. * neq_c + 2. * neq_eta

        self.neq_eta   = neq_eta
        self.neq_alpha = neq_alpha
        self.neq_beta  = neq_beta
        self.neq_m     = neq_m

        self.tau = tau

    def psi(self, 
            RCG, 
            a, b, c, d,
            eta, alpha, G):

        # principal invariants
        I1, I2, I3, _, _, _ = basic_invars(RCG)

        # mixed invars
        I4, I5, I1G = mixed_invars(RCG,G) 
            
        return a * I1 + b * I2 + c * I3 - d * .5 * jnp.log(I3) + eta/(alpha * jnp.pow(I1G,alpha)) * (jnp.pow(I4,alpha)+jnp.pow(I5,alpha)) 

    def eq_psi(self, RCGvec):
        # tensor notation
        RCG = vec2ten(RCGvec)

        # Metric
        Gref = jnp.diag(jnp.array([jnp.pow(self.eq_beta,2),1./self.eq_beta,1./self.eq_beta]))
        R = rotate_matrix(self.eq_m)
        G = R @ Gref @ R.T

        return self.psi(RCG, self.eq_a, self.eq_b, self.eq_c, self.eq_d, self.eq_eta, self.eq_alpha, G)
    
    def neq_psi(self, RCGvec, RCGivec):
        # tensor notation
        RCG  = vec2ten(RCGvec)
        RCGi = vec2ten(RCGivec)

        # elastic
        RCGe = RCG @ jnp.linalg.inv(RCGi)

        # Metric
        Gref = jnp.diag(jnp.array([jnp.pow(self.neq_beta,2),1./self.neq_beta,1./self.neq_beta]))
        R = rotate_matrix(self.neq_m)
        G = R @ Gref @ R.T

        # push forward to intermediate
        G_intermediate = RCGi @ G

        return self.psi(RCGe, self.neq_a, self.neq_b, self.neq_c, self.neq_d, self.neq_eta, self.neq_alpha, G_intermediate)
    
    def omega(self,Sigmavec, Ui):

         # tensor notation
        Sigma = vec2ten(Sigmavec)

        # Structural vectors
        v = self.neq_m / jnp.linalg.norm(self.neq_m)
        M = Ui @ jnp.outer(v,v) @ jnp.linalg.inv(Ui)

        # invariants
        I1, J2, _ = stress_invars(Sigma)

        # mixed invars
        I4 = jnp.trace( Sigma @ M )
        I5 = jnp.trace( Sigma @ Sigma @ M )

        return 1./18. * 1./self.neq_c * (I1 ** 2) + 2./(self.neq_a+self.neq_b) * J2 + 1./2. * 1./self.neq_eta * ( I4 ** 2 + I5 )
    
    def PK2vec(self, RCGvec, hist0, dt):
        
        RCG0    = vec2ten(hist0[0:6])
        RCG0    += jnp.eye(3)
        RCG0vec = ten2vec(RCG0)

        Ui0 = vec2ten(hist0[6:13])
        Ui0 += jnp.eye(3)

        RCGi0    = Ui0 @ Ui0
        RCGi0vec = ten2vec(RCGi0)

        Sigma    = - 2. * Ui0 @ vec2ten(jax.grad(self.neq_psi, argnums=1)(RCG0vec, RCGi0vec)) @ Ui0
        Sigmavec = ten2vec(Sigma)

        Di = 1./self.tau * vec2ten(jax.grad(self.omega, argnums=0)(Sigmavec, Ui0))

        RCGi    = Ui0 @ jax.scipy.linalg.expm( 2. * dt * Di ) @ Ui0
        Ui      = matrix_sqrt_newton_schulz(RCGi)
        RCGivec = ten2vec(RCGi)

        PK2 = 2. * vec2ten(jax.grad(self.neq_psi, argnums=0)(RCGvec, RCGivec))
        PK2 += 2. * vec2ten(jax.grad(self.eq_psi, argnums=0)(RCGvec))

        RCG_hist    = vec2ten(RCGvec) - jnp.eye(3)
        RCGvec_hist = ten2vec(RCG_hist)
        Ui_hist     = Ui - jnp.eye(3)
        Uivec_hist  = ten2vec(Ui_hist)

        hist = jnp.concatenate([RCGvec_hist,Uivec_hist])

        return ten2vec(PK2), hist

    def dSdE(self,RCGvec, hist0, dt):
        dSdE, _ = jax.jacfwd(self.PK2vec, argnums=0, has_aux=True)(RCGvec, hist0, dt)
        return 2. * dSdE
    
    def PK2vec_and_dSdE(self,RCGnye, hist0, dt):
        # Indexbereich für symmetrische Schubanteile in Voigt-Notation
        shear_idx = slice(3, 6)
        scale = 1. / jnp.sqrt(2)

        # Transform Nye to sqrt(2) notation
        RCGvec = RCGnye.at[shear_idx].multiply(scale)

        PK2vec, hist = self.PK2vec(RCGvec, hist0, dt)

        # Rücktransformation von sqrt(2) zu Nye-Notation
        PK2nye = PK2vec.at[shear_idx].multiply(scale)

        dSdEvec = self.dSdE(RCGvec, hist0, dt)

        # Transformation für Tensor-Matrix: beide Achsen skalieren
        dSdEnye = dSdEvec.at[:, shear_idx].multiply(scale)
        dSdEnye = dSdEnye.at[shear_idx, :].multiply(scale)

        return PK2nye, dSdEnye, hist
    

class Schroeder2008iso():
    """
    In analogy to:
    https://doi.org/10.1016/j.jmps.2008.08.008
    """
    def __init__(self,
                eq_a, eq_b, eq_c,
                neq_a, neq_b, neq_c,
                tau):
        """
        Parameters:
        equilibrium branch
        a , b , c

        non-equilibrium branch
        a, b, c
        """
        self.eq_a = eq_a
        self.eq_b = eq_b
        self.eq_c = eq_c
        self.eq_d = 2. * eq_a + 4. * eq_b + 2. * eq_c

        self.neq_a = neq_a
        self.neq_b = neq_b
        self.neq_c = neq_c
        self.neq_d = 2. * neq_a + 4. * neq_b + 2. * neq_c

        self.tau = tau

    def psi(self, 
            RCG, 
            a, b, c, d):

        # principal invariants
        I1, I2, I3, _, _, _ = basic_invars(RCG)
            
        return a * I1 + b * I2 + c * I3 - d * .5 * jnp.log(I3)

    def eq_psi(self, RCGvec):
        # tensor notation
        RCG = vec2ten(RCGvec)

        return self.psi(RCG, self.eq_a, self.eq_b, self.eq_c, self.eq_d)
    
    def neq_psi(self, RCGvec, RCGivec):
        # tensor notation
        RCG  = vec2ten(RCGvec)
        RCGi = vec2ten(RCGivec)

        # elastic
        RCGe = RCG @ jnp.linalg.inv(RCGi)

        return self.psi(RCGe, self.neq_a, self.neq_b, self.neq_c, self.neq_d)
    
    def omega(self,Sigmavec):

         # tensor notation
        Sigma = vec2ten(Sigmavec)

        # invariants
        I1, J2, _ = stress_invars(Sigma)

        return 1./18. * 1./self.neq_c * (I1 ** 2) + 2./(self.neq_a+self.neq_b) * J2
    
    def PK2vec(self, RCGvec, hist0, dt):
        
        RCG0    = vec2ten(hist0[0:6])
        RCG0    += jnp.eye(3)
        RCG0vec = ten2vec(RCG0)

        Ui0 = vec2ten(hist0[6:13])
        Ui0 += jnp.eye(3)

        RCGi0    = Ui0 @ Ui0
        RCGi0vec = ten2vec(RCGi0)

        Sigma    = - 2. * Ui0 @ vec2ten(jax.grad(self.neq_psi, argnums=1)(RCG0vec, RCGi0vec)) @ Ui0
        Sigmavec = ten2vec(Sigma)

        Di = 1./self.tau * vec2ten(jax.grad(self.omega, argnums=0)(Sigmavec))

        RCGi    = Ui0 @ jax.scipy.linalg.expm( 2. * dt * Di ) @ Ui0
        Ui      = matrix_sqrt_newton_schulz(RCGi)
        RCGivec = ten2vec(RCGi)

        PK2 = 2. * vec2ten(jax.grad(self.neq_psi, argnums=0)(RCGvec, RCGivec))
        PK2 += 2. * vec2ten(jax.grad(self.eq_psi, argnums=0)(RCGvec))

        RCG_hist    = vec2ten(RCGvec) - jnp.eye(3)
        RCGvec_hist = ten2vec(RCG_hist)
        Ui_hist     = Ui - jnp.eye(3)
        Uivec_hist  = ten2vec(Ui_hist)

        hist = jnp.concatenate([RCGvec_hist,Uivec_hist])

        return ten2vec(PK2), hist

    def dSdE(self,RCGvec, hist0, dt):
        dSdE, _ = jax.jacfwd(self.PK2vec, argnums=0, has_aux=True)(RCGvec, hist0, dt)
        return 2. * dSdE
    
    def PK2vec_and_dSdE(self,RCGnye, hist0, dt):
        # Indexbereich für symmetrische Schubanteile in Voigt-Notation
        shear_idx = slice(3, 6)
        scale = 1. / jnp.sqrt(2)

        # Transform Nye to sqrt(2) notation
        RCGvec = RCGnye.at[shear_idx].multiply(scale)

        PK2vec, hist = self.PK2vec(RCGvec, hist0, dt)

        # Rücktransformation von sqrt(2) zu Nye-Notation
        PK2nye = PK2vec.at[shear_idx].multiply(scale)

        dSdEvec = self.dSdE(RCGvec, hist0, dt)

        # Transformation für Tensor-Matrix: beide Achsen skalieren
        dSdEnye = dSdEvec.at[:, shear_idx].multiply(scale)
        dSdEnye = dSdEnye.at[shear_idx, :].multiply(scale)

        return PK2nye, dSdEnye, hist