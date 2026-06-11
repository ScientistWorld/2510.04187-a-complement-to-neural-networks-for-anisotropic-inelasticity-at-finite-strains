import jax.numpy as jnp
from jax import jit
from FEMscripts.helpers_materials import ten2nye

# === Quadrature Points / Gaussian Integration
@jit
def get_qp_points():
    # select quadrature points
    if True:
        sqrt3 = jnp.sqrt(3)
        gpcoor = (1 / sqrt3) * jnp.array(
            [
                [ 1,    1,   -1,     -1,     1,   1,     -1,     -1],
                [ 1,   -1,    1,     -1,     1,  -1,      1,     -1],
                [-1,   -1,   -1,     -1,     1,   1,      1,      1],
            ]
        )
        gpweights = jnp.ones((3, 8))
    else:
        raise ValueError("Number of Quadrature Points not known")
    
    return gpcoor, gpweights

@jit
def getN(coord):
    
    # Quadrature points
    xi, eta, zeta = coord

    # shape functions
    r       = jnp.ones(8)
    gxi     = jnp.array([-1, 1, 1, -1, -1, 1, 1, -1])
    geta    = jnp.array([-1, -1, 1, 1, -1, -1, 1, 1])
    gzeta   = jnp.array([-1, -1, -1, -1, 1, 1, 1, 1])
    gxe     = jnp.array([1, -1, 1, -1, 1, -1, 1, -1])
    gxz     = jnp.array([1, -1, -1, 1, -1, 1, 1, -1])
    gez     = jnp.array([1, 1, -1, -1, -1, -1, 1, 1])
    gxez    = jnp.array([-1, 1, -1, 1, 1, -1, 1, -1])

    # shape function matrix 
    N = 0.125 * (r + gxi * xi + geta * eta + gzeta * zeta + gxe * xi * eta + gxz * xi * zeta + gez * eta * zeta + gxez * xi * eta * zeta)
    
    # derivatives wrt to natural coordinates
    dNdxi = 0.125 * (gxi + gxe * eta + gxz * zeta + gxez * eta * zeta)
    dNdeta = 0.125 * (geta + gxe * xi + gez * zeta + gxez * xi * zeta)
    dNdzeta = 0.125 * (gzeta + gxz * xi + gez * eta + gxez * xi * eta)

    return N, dNdxi, dNdeta, dNdzeta


@jit
def getJ(dNdxi, dNdeta, dNdzeta, x_vec):

    B_xi = jnp.kron(dNdxi, jnp.eye(3))
    B_eta = jnp.kron(dNdeta, jnp.eye(3))
    B_zeta = jnp.kron(dNdzeta, jnp.eye(3))

    J = jnp.zeros((3, 3))
    J = J.at[:, 0].set(B_xi @ x_vec)
    J = J.at[:, 1].set(B_eta @ x_vec)
    J = J.at[:, 2].set(B_zeta @ x_vec)

    detJ = (
        J[0,0]*(J[1,1]*J[2,2] - J[1,2]*J[2,1]) -
        J[0,1]*(J[1,0]*J[2,2] - J[1,2]*J[2,0]) +
        J[0,2]*(J[1,0]*J[2,1] - J[1,1]*J[2,0])
    )
    Jinv = jnp.array([
        [J[1,1]*J[2,2] - J[1,2]*J[2,1], J[0,2]*J[2,1] - J[0,1]*J[2,2], J[0,1]*J[1,2] - J[0,2]*J[1,1]],
        [J[1,2]*J[2,0] - J[1,0]*J[2,2], J[0,0]*J[2,2] - J[0,2]*J[2,0], J[0,2]*J[1,0] - J[0,0]*J[1,2]],
        [J[1,0]*J[2,1] - J[1,1]*J[2,0], J[0,1]*J[2,0] - J[0,0]*J[2,1], J[0,0]*J[1,1] - J[0,1]*J[1,0]],
    ])

    return J, Jinv / detJ, detJ

@jit
def getdNdX(Jinv, dNdxi, dNdeta, dNdzeta):
    dNdX1 = Jinv.T[0,0]*dNdxi + Jinv.T[0,1]*dNdeta + Jinv.T[0,2]*dNdzeta
    dNdX2 = Jinv.T[1,0]*dNdxi + Jinv.T[1,1]*dNdeta + Jinv.T[1,2]*dNdzeta
    dNdX3 = Jinv.T[2,0]*dNdxi + Jinv.T[2,1]*dNdeta + Jinv.T[2,2]*dNdzeta
    return dNdX1, dNdX2, dNdX3

@jit
def getH(dNdX1, dNdX2, dNdX3, u_vec):
    B_H1 = jnp.kron(dNdX1, jnp.eye(3))
    B_H2 = jnp.kron(dNdX2, jnp.eye(3))
    B_H3 = jnp.kron(dNdX3, jnp.eye(3))

    H = jnp.zeros((3, 3))
    H = H.at[:, 0].set(B_H1 @ u_vec)
    H = H.at[:, 1].set(B_H2 @ u_vec)
    H = H.at[:, 2].set(B_H3 @ u_vec)

    return H, B_H1, B_H2, B_H3

@jit 
def getF_and_RCG(H):
    
    F = jnp.eye(3) + H
    RCG = F.T @ F 
    RCGvec = ten2nye( RCG, 2.0 )

    return F, RCGvec

@jit
def getB_E(F, B_H1, B_H2, B_H3):
    F1 = jnp.array([[F[0,0] , F[1,0] , F[2,0]],
                    [0.0    , 0.0    , 0.0],
                    [0.0    , 0.0    , 0.0],
                    [F[0,1] , F[1,1] , F[2,1]],
                    [F[0,2] , F[1,2] , F[2,2]],
                    [0.0    , 0.0    , 0.0]])

    F2 = jnp.array([[0.0    , 0.0    , 0.0],
                    [F[0,1] , F[1,1] , F[2,1]],
                    [0.0    , 0.0    , 0.0],
                    [F[0,0] , F[1,0] , F[2,0]],
                    [0.0    , 0.0    , 0.0],
                    [F[0,2] , F[1,2] , F[2,2]]])
    
    F3 = jnp.array([[0.0    , 0.0    , 0.0],    
                    [0.0    , 0.0    , 0.0],
                    [F[0,2] , F[1,2] , F[2,2]],
                    [0.0    , 0.0    , 0.0],
                    [F[0,0] , F[1,0] , F[2,0]],
                    [F[0,1] , F[1,1] , F[2,1]]])

    B_E = F1 @ B_H1 + F2 @ B_H2 + F3 @ B_H3
    return B_E 