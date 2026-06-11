import numpy as np
import jax.numpy as jnp
import meshio

class BaseProblem:
    def __init__(self, num_dof, num_qp, num_hist, inp_path, solver='CG_parallel', folder ='', make_vtu_flag=True, vtu_file_name=''):

        # get elements and nodes
        self.mesh(inp_path)

        # Defining geometry
        self.dim: int = self.coordinates.shape[1]                # Dimensions of the problem
        self.num_dof: int = num_dof                              # DoFs per node
        self.num_nodes: int = self.coordinates.shape[0]          # Total number of nodes
        self.num_node_elem: int = self.elements.shape[1]         # number of nodes per element
        self.num_elem: int = self.elements.shape[0]              # Total number of elements
        self.nst: int = self.num_nodes * self.num_dof            # Total number degree of freedom
        self.nst_local: int = self.num_node_elem * self.num_dof  # Number DoF per element
        self.num_qp: int = num_qp                                # Number of quadrature points
        self.num_hist: int = num_hist                            # number of history variables

        # Initialize boundary condition array
        self.bc = jnp.zeros(self.nst, dtype=bool)

        # Initialize Dirichlet array
        self.disp0 = jnp.zeros(self.nst)

        # Initialize Neumann array
        self.force0 = jnp.zeros(self.nst)

        # Initialize history
        self.hist = jnp.zeros((self.num_elem,self.num_qp,self.num_hist))

        # set solver
        self.solver          = solver
        self.solver_tol      = 1e-9
        self.solver_max_iter = 20

        # create vtu file
        self.make_vtu = make_vtu_flag

        # geometry limits
        self.limit_x = [jnp.min(self.coordinates[:, 0]), jnp.max(self.coordinates[:, 0])]
        self.limit_y = [jnp.min(self.coordinates[:, 1]), jnp.max(self.coordinates[:, 1])]
        if self.dim == 3: self.limit_z = [jnp.min(self.coordinates[:, 2]), jnp.max(self.coordinates[:, 2])]

        # create the elements dof
        self.elements_dof = jnp.zeros((self.num_elem, self.nst_local), dtype=int)
        for elem in range(self.num_elem):
            for node in range(self.num_node_elem):
                self.elements_dof = self.elements_dof.at[elem, node * self.num_dof: (node + 1) * self.num_dof].set(
                    jnp.array([self.elements[elem, node] * self.num_dof + i for i in range(self.num_dof)]))
                
        # set vtu paths
        self.folder         = folder
        self.vtu_file_name  = vtu_file_name
                
    def __init_subclass__(cls, **kwargs):
        ''' sub __init()__ '''
        # store init method of the subclass
        original_init = cls.__init__

        # define a new __init__ method for the subclass
        def new_init(self, *args, **kwargs):

            # call the initial __init__ method of the sub class
            original_init(self, *args, **kwargs)

            # define what should be executed after the __init()__ method
            self.active_dofs    = jnp.logical_not(self.bc)          # True/False array of active DoFs
            self.active_indices = jnp.nonzero(self.active_dofs)[0]  # Indices of active DoFs
            self.bc_indices     = jnp.nonzero(self.bc)[0]           # Indices of Dirichlet DoFs 
        
        # override __init__ method of the sub class
        cls.__init__ = new_init
        super().__init_subclass__(**kwargs)

    # method to include mesh
    def mesh(self,inp_path):

        # read mesh
        mesh = meshio.read(inp_path)

        # coordinates and elements
        self.coordinates    = jnp.array(mesh.points)
        self.elements       = jnp.array(mesh.cells[0].data)

    def get_current_dirichlet(self):
            # extract actives and boundary condtion indices
            active_dofs    = jnp.logical_not(self.bc)     # True/False array of active DoFs
            active_indices = jnp.nonzero(active_dofs)[0]  # Indices of active DoFs
            bc_indices     = jnp.nonzero(self.bc)[0]      # Indices of Dirichlet DoFs  
            return active_indices, bc_indices      

    # method to apply surface boundary conditions
    def Eboun(self, position_direction=0, coord_pos=0., which_dof=0, tolerance=1e-3):
        ''' Apply surface boundary conditions to the mesh (Similar to feap Eboun)
        position_direction:         direction to find position (0: x, 1: y, 2: z)
        coord_pos:                  position of the surface
        which_dof:                  which dof should be fixed at the surface
        tolerance:                  tolerance to find the surface
        '''
        # check valid dof
        if which_dof + 1 > self.num_dof:
            raise ValueError(f"Invalid DoF in Eboun")

        # apply boundary condition
        for node, coordinates in enumerate(self.coordinates):
            if coordinates[position_direction] < coord_pos+tolerance and coordinates[position_direction] > coord_pos-tolerance:
                self.bc = self.bc.at[node * self.num_dof + which_dof].set(True)

    # method to apply surface Dirichlet value 
    def Ediri(self, position_direction=0, coord_pos=0., which_dof=0, val=0., tolerance=1e-3):
        ''' Apply surface displacement to the mesh (Similar to feap Edisp)
        position_direction:         direction to find position (0: x, 1: y, 2: z)
        coord_pos:                  position of the surface
        which_dof:                  which dof should be fixed at the surface
        tolerance:                  tolerance to find the surface
        '''
        # check valid dof
        if which_dof + 1 > self.num_dof:
            raise ValueError(f"Invalid DoF in Edisp")
        
        # apply Dirichlet value
        for node, coordinates in enumerate(self.coordinates):
            if coordinates[position_direction] < coord_pos+tolerance and coordinates[position_direction] > coord_pos-tolerance:
                if self.bc[node * self.num_dof + which_dof] : self.disp0 = self.disp0.at[node * self.num_dof + which_dof].set(val)

    # method to apply coordinate boundary conditions
    def Cboun(self, node=0, which_dof=0):
        ''' Apply boundary conditions to the mesh (Similar to feap Cboun)
        node:                       Node at which the boundary should be prescribed
        which_dof:                  which dof should be fixed
        '''
        # check valid dof
        if which_dof + 1 > self.num_dof:
            raise ValueError(f"Invalid DoF in Eboun")

        # apply boundary condition
        self.bc = self.bc.at[node * self.num_dof + which_dof].set(True)

    # method to apply node Dirichlet value 
    def Cdiri(self, node=0, which_dof=0, val=0.):
        ''' Apply surface displacement to the mesh (Similar to feap Edisp)
        coord_pos:                  position of the surface
        which_dof:                  which dof should be fixed at the surface
        '''
        # check valid dof
        if which_dof + 1 > self.num_dof:
            raise ValueError(f"Invalid DoF in Edisp")
        
        # apply Dirichlet value
        if self.bc[node * self.num_dof + which_dof] : self.disp0 = self.disp0.at[node * self.num_dof + which_dof].set(val)

    def LBoun(self, point_a, point_b, which_dof=0, tolerance=1e-3):
        '''
        Apply boundary conditions to nodes lying close to a line segment in space.

        point_a:     np.array or list of shape (3,) — start of the line segment
        point_b:     np.array or list of shape (3,) — end of the line segment
        which_dof:   int — which DoF should be fixed
        tolerance:   float — distance tolerance to consider a node "on the line"
        '''
        # Validate DoF
        if which_dof + 1 > self.num_dof:
            raise ValueError("Invalid DoF in LBoun")

        # Convert inputs to jnp arrays
        a = jnp.array(point_a)
        b = jnp.array(point_b)
        ab = b - a
        ab_norm_sq = jnp.dot(ab, ab)

        # Loop over all nodes
        for node, coord in enumerate(self.coordinates):
            p = jnp.array(coord)
            ap = p - a
            t = jnp.dot(ap, ab) / ab_norm_sq  # projection factor

            # Clamp t to the segment [0, 1]
            t = jnp.clip(t, 0.0, 1.0)

            # Closest point on the segment
            closest = a + t * ab

            # Distance to the line
            dist = jnp.linalg.norm(p - closest)

            if dist < tolerance:
                self.bc = self.bc.at[node * self.num_dof + which_dof].set(True)

    def Ldiri(self, point_a, point_b, which_dof=0, val=0., tolerance=1e-3):
        ''' Apply Dirichlet value along a line segment between two points in space '''
        if which_dof + 1 > self.num_dof:
            raise ValueError(f"Invalid DoF in Ediri_line")

        # Convert to jax arrays
        point_a = jnp.array(point_a)
        point_b = jnp.array(point_b)

        v = point_b - point_a
        v_norm_sq = jnp.dot(v, v)

        for node, p in enumerate(self.coordinates):
            ap = p - point_a
            t = jnp.dot(ap, v) / v_norm_sq
            t_clamped = jnp.clip(t, 0.0, 1.0)
            closest_point = point_a + t_clamped * v
            distance = jnp.linalg.norm(p - closest_point)

            if distance < tolerance:
                dof_index = node * self.num_dof + which_dof
                if self.bc[dof_index]:
                    self.disp0 = self.disp0.at[dof_index].set(val)

    # method to apply node Dirichlet value 
    def Cforce(self, node=0, which_dof=0, val=0.):
        ''' Apply force at node to the mesh (Similar to feap)
        coord_pos:                  position of the surface
        which_dof:                  which dof should be fixed at the surface
        '''
        # check valid dof
        if which_dof + 1 > self.num_dof:
            raise ValueError(f"Invalid DoF in Edisp")
        
        # apply Dirichlet value
        if not self.bc[node * self.num_dof + which_dof] : self.force0 = self.force0.at[node * self.num_dof + which_dof].set(val)

    # method to write vtu file for paraview
    def make_vtu_file(self, i, u, F_int, hist):
        ''' Create a vtu file with the mesh and the displacement
        u:          displacement vector
        folder:     folder to save the file
        filename:   name of the file
        '''
        if self.make_vtu:
            # create the mesh
            points = np.array(self.coordinates)
            cells = [("hexahedron", self.elements)]

            # reshape
            umat    = u.reshape(-1,self.num_dof)
            Fmat    = F_int.reshape(-1,self.num_dof)

            # history
            hist1_avg = np.array(hist).mean(axis=1)

            # wenn hist1_avg.ndim == 1 → nur ein Wert pro Element:
            cell_data = {}
            if hist1_avg.ndim == 1:
                # nur ein Feld
                cell_data["hist1_avg"] = [hist1_avg]
            else:
                # mehrere Felder, pro Spalte ein eigenes Feld
                for j in range(hist1_avg.shape[1]):
                    fieldname = f"hist1_avg_{j}"
                    cell_data[fieldname] = [hist1_avg[:,j]]
        
            # create the meshio object
            mesh = meshio.Mesh(points, cells, point_data={"u": umat, "F": Fmat}, cell_data=cell_data)
        
            # write the mesh to a vtu file
            filename = f'{self.folder}/{self.vtu_file_name}_{i}.vtu'
            mesh.write(filename)