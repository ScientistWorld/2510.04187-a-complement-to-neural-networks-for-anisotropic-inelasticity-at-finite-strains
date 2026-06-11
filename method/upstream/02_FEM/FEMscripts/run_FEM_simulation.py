import jax.numpy as jnp
import pickle
from FEMscripts.calc_time_step_CG_parallel import calculate_time_step_CG_parallel

def run_FEM_simulation(problem, material, num_steps, t, diri, neum):
    '''
        run a finite element simulation
    '''
    # store solution
    solution = []

    # initialize solution field
    u       = jnp.zeros(problem.nst)
    F_int   = jnp.zeros(problem.nst)

    # initialize last solution
    diri_n  = jnp.zeros(problem.nst)
    t_n     = 0.

    # message start
    print("\n==> FE problem started\n")

    # make initial vtu file
    problem.make_vtu_file(0, u, F_int, problem.hist)

    # run simulation across all time steps
    for i in range(num_steps):

        # time increment
        dt = t[i] - t_n

        # Set active DoFs to previous solution
        diri = diri.at[problem.active_dofs,i].set(u[problem.active_dofs])

        # Call the function to calculate the time step
        if problem.solver == 'CG_parallel':
            iter, u, res, converged, F_int, hist, strain_stress = calculate_time_step_CG_parallel(material, problem, diri[:,i], neum[:,i], 
                                                                                   diri_n, dt, problem.hist)
        else:
            raise ValueError("Solver not known")

        # check for convergence
        if converged:
            print(f"\033[92m Step: {i+1:.0f}, Time: {t[i]:.2f}, Iterations: {iter:.0f}, MaxVal: {jnp.max(u):.2f}, Residual: {res:.4e}\033[0m")
        else:
            print(f"\033[91m Step: {i+1:.0f}, Time: {t[i]:.2f}, Iterations: {iter:.0f}, MaxVal: {jnp.max(u):.2f}, Residual: {res:.4e}\033[0m")
            raise ValueError("Newton iteration not converged")

        # create vtu file
        problem.make_vtu_file(i+1, u, F_int, hist)

        # update diri_n
        diri_n  = diri[:,i]
        t_n     = t[i]

        # update history
        problem.hist = hist

        # store current solution
        solution.append({
            'time' : t[i],
            'u' : u,
            'F' : F_int,
            'hist' : problem.hist,
            'strain_stress' : strain_stress
        })   
        
    # message end    
    print("\n<== FE problem finished\n")

    # store locally
    with open(f'{problem.folder}/{problem.vtu_file_name}_solution.pkl', 'wb') as f:
        pickle.dump(solution, f)

    return