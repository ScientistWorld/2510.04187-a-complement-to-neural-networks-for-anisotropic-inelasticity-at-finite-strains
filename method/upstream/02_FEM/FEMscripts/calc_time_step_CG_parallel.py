from functools import partial
import jax
import jax.numpy as jnp
from FEMscripts.Q1_shape import *

@partial(jax.jit, static_argnums=(0,1))
def calculate_time_step_CG_parallel(material, problem, diri, neum, diri_n, dt, history):

    # get quadrature points and weights
    coor, weights = get_qp_points()

    def get_stiffness_qp(iqp, coor_elem, u_elem, hist_elem):

        # current coordinates and wieghts of the quadrature point
        coor_gp = coor[:, iqp]
        weights_gp = jnp.prod(weights[:, iqp])

        # Compute shape functions and Jacobian
        _, dNdxi, dNdeta, dNdzeta = getN(coor_gp)
        _, Jinv, detJ = getJ(dNdxi, dNdeta, dNdzeta, coor_elem)
        dNdX1, dNdX2, dNdX3 = getdNdX(Jinv, dNdxi, dNdeta, dNdzeta)

        # displacement gradient
        H, B_H1, B_H2, B_H3 = getH(dNdX1, dNdX2, dNdX3, u_elem)

        # deformation gradient F and right Cauchy Green tensor RCG
        F, RCGvec = getF_and_RCG(H)

        # B-Operator
        B_E = getB_E(F, B_H1, B_H2, B_H3)

        # histpry
        hist0_qp = hist_elem[iqp,:]

        # get material response from the model
        PK2vec, dSdE, hist1_qp = material.PK2vec_and_dSdE(RCGvec,hist0_qp,dt)

        # SaS data
        SaS_data = jnp.concatenate([RCGvec,PK2vec])

        # volume weight
        detJ_weight = detJ * weights_gp

        # residual
        r_elem = B_E.T @ PK2vec * detJ_weight

        # material and geometrical stiffness
        k_elem = B_E.T @ dSdE @ B_E * detJ_weight              # material

        B_H1H1 = B_H1.T @ B_H1
        B_H2H2 = B_H2.T @ B_H2
        B_H3H3 = B_H3.T @ B_H3

        B_H1H2 = B_H1.T @ B_H2
        B_H2H1 = B_H1H2.T

        B_H1H3 = B_H1.T @ B_H3
        B_H3H1 = B_H1H3.T

        B_H2H3 = B_H2.T @ B_H3
        B_H3H2 = B_H2H3.T
        
        k_elem += (PK2vec[0] * B_H1H1 + PK2vec[1] * B_H2H2 + PK2vec[2] * B_H3H3 + 
                   PK2vec[3] * (B_H1H2 + B_H2H1)+
                   PK2vec[4] * (B_H1H3 + B_H3H1)+
                   PK2vec[5] * (B_H2H3 + B_H3H2)) * detJ_weight # geometrical

        return k_elem, r_elem, hist1_qp, SaS_data

    def get_stiffness_elem(elem_nr, u, hist):
        """
        hist_elem: shape (num_qp, something)
        """
        # get DoFs of current element
        elem_dof = problem.elements_dof[elem_nr, :]

        # get coordinates of current element
        coor_elem = problem.coordinates[problem.elements[elem_nr], :].flatten()

        # get local solution of element
        u_elem = u[elem_dof]

        # history of element
        hist_elem = hist[elem_nr,:,:]

        # call get_stiffness_qp over all quadrature points
        K_qp, r_qp, hist1_qp, SaS_data = jax.vmap(
            lambda iqp: get_stiffness_qp(iqp, coor_elem, u_elem, hist_elem)
        )(jnp.arange(problem.num_qp))

        # assembly
        K = K_qp.sum(axis=0)
        F_int = r_qp.sum(axis=0)

        # gib das neue history zurück
        return K, F_int, hist1_qp, SaS_data

    def get_global_stiffness(u, hist):
        """
        hist0: shape (num_elem, num_qp, ...)
        """
        # vmap über elem_nr und hist_elem
        k_cache, r_cache, hist1_qp_all, SaS_data = jax.vmap(
            lambda elem_nr: get_stiffness_elem(elem_nr, u, hist)
        )(jnp.arange(problem.num_elem))

        # Scatter-add the residuals once
        F_internal = jnp.zeros(problem.nst).at[
            problem.elements_dof.reshape(-1)
        ].add(r_cache.reshape(-1))

        # gib k_cache und neue history zurück
        return k_cache, F_internal, hist1_qp_all, SaS_data
    
    def K_dot(v_full, k_cache):
        # Gather element-local vectors (implicit broadcast)
        v_elem = v_full[problem.elements_dof]                 # (nelem, nst_loc)

        # Batched matrix–vector product: einsum/einsum or @ with vmap
        # Here einsum keeps everything in one big fused op:
        w_elem = jnp.einsum('eij,ej->ei', k_cache, v_elem)  # (nelem, nst_loc)

        # Scatter-add once into the global vector
        w = jnp.zeros(problem.nst).at[problem.elements_dof.reshape(-1)] \
                            .add(w_elem.reshape(-1))
        return w

    def newton_iteration(diri, hist0, tol=1e-12, max_iter=20):
        """
        Fixed iteration Newton loop using lax.while_loop.
        The loop is unrolled for a maximum number of iterations (max_iter).
        """
        # body to perform a single Newton Raphson step
        def body_fun(carry):

            # extract carry
            iter_count, u, _, converged, hist = carry

            # Compute stiffness and internal force
            k_cache, F_int, _, _ = get_global_stiffness(u, hist)
            
            # Global residual
            r       = neum - F_int
            r_red   = r[problem.active_indices]

            # ---------------- CG on active DOFs -----------------------
            def mv_act(v_act):
                v_full        = jnp.zeros(problem.nst).at[problem.active_dofs].set(v_act)
                w_full        = K_dot(v_full, k_cache)
                return w_full[problem.active_dofs]

            # Solve for Newton update on active DOFs
            delta_u ,_ =  jax.scipy.sparse.linalg.cg(mv_act, r_red)

            # place in at free DoFs
            u = u.at[problem.active_dofs].add(delta_u)

            # Compute a measure of the update norm (residual)
            #res = jnp.abs(jnp.dot(r[problem.active_indices], delta_u))
            res = jnp.sqrt(jnp.dot(r[problem.active_indices], r[problem.active_indices]))

            # Update convergence flag: once converged, remain converged.
            converged = converged | (res < tol)

            #jax.debug.print("\033[32m\t iter_count: {iter_count}, res: {res:.4e}, converged: {converged}\033[0m", iter_count=iter_count+1, res=res, converged=converged)

            return (iter_count + 1, u, res, converged, hist)
        
        # Check for convergence of the Newton Raphson method
        def cond_fun(carry):
            iter_count, _, _, converged, _ = carry
            return jnp.logical_and(jnp.logical_not(converged), iter_count < max_iter)

        # initialize carry for Newton Raphson iteration
        init_state = (0, diri, jnp.inf, False, hist0)
        
        # Perform the Newton iteration
        final_state = jax.lax.while_loop(cond_fun, body_fun, init_state)
        iter, u_final, res_final, converged, _ = final_state
        
        return iter, u_final, res_final, converged
    
    # Call the Newton method
    i, u_final, res, converged = newton_iteration(diri, history, tol=problem.solver_tol, max_iter=problem.solver_max_iter)

    # get boundary forces
    _, F_int, hist1, strain_stress = get_global_stiffness(u_final, history)

    return i, u_final, res, converged, F_int, hist1, strain_stress
   