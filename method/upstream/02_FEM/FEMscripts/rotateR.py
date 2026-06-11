import jax.numpy as jnp

def rotate_matrix(m: jnp.ndarray, e1: jnp.ndarray = None) -> jnp.ndarray:
    """
    Args:
        m: Zielrichtung für den Eigenvektor zu 'a' (beliebiger 3D-Vektor)
        e1: Ursprünglicher Eigenvektor zu 'a' (default: [1, 0, 0])
    
    Returns:
        R
    """
    # -------------------------
    # Eingabe vorbereiten
    # -------------------------
    v = m / jnp.linalg.norm(m)  # Zielrichtung normieren
    if e1 is None:
        e1 = jnp.array([1.0, 0.0, 0.0])  # Standard-Eigenvektor zu 'a'
    else:
        e1 = e1 / jnp.linalg.norm(e1)    # Sicherheitshalber normieren

    # -------------------------
    # Kreuzproduktachse & Winkel
    # -------------------------
    k = jnp.cross(e1, v)
    k_norm = jnp.linalg.norm(k)

    def rodrigues_rot_matrix(e1, v, k, k_norm):
        k = k / k_norm
        theta = jnp.arccos(jnp.clip(jnp.dot(e1, v), -1.0, 1.0))
        K = jnp.array([
            [0, -k[2], k[1]],
            [k[2], 0, -k[0]],
            [-k[1], k[0], 0]
        ])
        I = jnp.eye(3)
        R = I + jnp.sin(theta) * K + (1 - jnp.cos(theta)) * (K @ K)
        return R

    # -------------------------
    # Rotationsmatrix
    # -------------------------
    R = jnp.where(
        k_norm < 1e-8,
        jnp.eye(3),
        rodrigues_rot_matrix(e1, v, k, k_norm)
    )
    return R