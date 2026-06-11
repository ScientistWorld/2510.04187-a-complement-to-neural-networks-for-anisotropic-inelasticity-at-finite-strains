import os
import pickle

# === store configuration
def store_config_FEM(folder,problem,num_steps,t,diri):
    # Create the folder if it doesn't exist
    if not os.path.exists(folder):
        os.makedirs(folder)

    # data to store
    config_problem = {  
                        'num_steps' : num_steps,
                        't' : t,
                        'diri' : diri,
                        'active_indices' : problem.active_indices,
                        'bc_indices' : problem.bc_indices,
                        'coordinates' : problem.coordinates,
                        'elements' : problem.elements,
                        'bc' : problem.bc
                        }

    with open(f'{folder}/config_problem.pkl', 'wb') as f:
        pickle.dump(config_problem, f)
    
    return