import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import os
from FEMscripts.BaseProblem import BaseProblem
from FEMscripts.materials import Schroeder2008ani
from FEMscripts.run_FEM_simulation import run_FEM_simulation
from FEMscripts.helpers import store_config_FEM
from FEMscripts.opti import optimize_and_reorder_mesh

# =================================================================================================
'''
    Define the Boundary Value Problem (BVP)
'''
class BVP(BaseProblem):
    def __init__(self, inp_path, folder, vtu, vtu_file):
        super().__init__(3, 8, 12, inp_path, folder=folder, make_vtu_flag=vtu, vtu_file_name=vtu_file)

        # set displacement boundary conditions
        self.Eboun(1, self.limit_y[0], 0)
        self.Eboun(1, self.limit_y[0], 1)
        self.Eboun(1, self.limit_y[0], 2)

        #self.Eboun(1, self.limit_y[1], 0)
        self.Eboun(1, self.limit_y[1], 1)
        #self.Eboun(1, self.limit_y[1], 2)

        self.Ediri(1, self.limit_y[1], 1, 30)

        self.Eboun(2, self.limit_z[0], 2)
        self.Eboun(2, self.limit_z[1], 2)
    
# =================================================================================================
'''
    Initialize BVP and material model
'''
# load mesh file
mesh_file = f'./00_meshes/PWTEH_3D.inp'

mesh_path, ext      = os.path.splitext(mesh_file)
new_mesh_file       = f"{mesh_path}_opti{ext}"
optimize_and_reorder_mesh(mesh_file, new_mesh_file)
mesh_file           = new_mesh_file

# name of file for vtu
vtu_file_name = 'PWTEH'

# set vtu flag
make_vtu_flag = True

# folder to store results
folder = f'01_results/PWTEH/ani/plane/'

# set material model
material = Schroeder2008ani(eq_a=80.,
                    eq_b=100.,
                    eq_c=100.,
                    eq_alpha=2.,
                    eq_beta=2.,
                    eq_eta=10.,
                    eq_m=jnp.array([1.,1.,0]),
                    neq_a=40.,
                    neq_b=50.,
                    neq_c=50.,
                    neq_alpha=2.,
                    neq_beta=2.,
                    neq_eta=10.,
                    neq_m=jnp.array([1.,1.,0]),
                    tau=12)

# define problem
problem = BVP(mesh_file, folder, make_vtu_flag, vtu_file_name)

# set max iter
problem.solver_max_iter = 30

# =================================================================================================
'''
    Define solution procedure
'''
# Define the number of time steps 
num_steps = 120

# Define the time step size in all time steps
delta_t_per_step    = 0.05
delta_t             = jnp.ones(num_steps) * delta_t_per_step
t                   = jnp.cumsum(delta_t)

# Zeitpunkte der Knicke (z.B. in Sekunden oder normiert 0-1)
t_ctrl = jnp.array([0., 1., 2., 4., 5., 6.])

# Werte an den Knicken (z.B. beliebig hoch/runter)
profile_ctrl = jnp.array([0.0, 1.0, 1.0, -0.5, -0.5, 0.0])

# Stückweise lineare Interpolation
profile = jnp.interp(t, t_ctrl, profile_ctrl)

# Dirichlet Randwerte für alle Knoten über die Zeit
diri = problem.disp0[:, None] * profile[None, :]

# Dirichlet Randwerte für alle Knoten über die Zeit
neum = problem.force0[:, None] * profile[None, :]

# =================================================================================================
''' 
    save the simulation configuration to a pickle file
'''
# call function for storing
store_config_FEM(folder,problem,num_steps,t,diri)

# =================================================================================================
'''
    Run the simulation
'''
# execute FEM iteration
run_FEM_simulation(problem, material, num_steps, t, diri, neum)