import meshio
import gmsh
import numpy as np
import os
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

def optimize_and_reorder_mesh(
    input_file: str,
    output_file: str,
    smoothing_steps: int = 5,
    optimize_method: str = "Netgen"
):
    """
    Optimiert ein gegebenes Mesh mit Gmsh und sortiert die Knotennummerierung per Reverse Cuthill-McKee um.

    Parameters:
        input_file (str): Pfad zur Eingabedatei (z. B. .vtk, .msh, .xml, ...)
        output_file (str): Pfad zur Ausgabedatei (z. B. .vtk)
        smoothing_steps (int): Anzahl der Gmsh-Smoothing-Schritte
        optimize_method (str): Methode für Gmsh-Optimierung (z. B. 'Netgen', 'Laplace', 'Gmsh')
    """
    tmp_mesh_file = "tmp_input.msh"
    tmp_optimized_file = "tmp_optimized.msh"

    # Schritt 1: Mesh laden und nach Gmsh-Format schreiben
    mesh = meshio.read(input_file)
    meshio.write(tmp_mesh_file, mesh, file_format="gmsh22")

    # Schritt 2: Mit Gmsh glätten
    gmsh.initialize()
    gmsh.open(tmp_mesh_file)
    gmsh.option.setNumber("Mesh.Smoothing", smoothing_steps)
    gmsh.model.mesh.optimize(optimize_method)
    gmsh.write(tmp_optimized_file)
    gmsh.finalize()

    # Schritt 3: Optimiertes Mesh einlesen
    mesh_opt = meshio.read(tmp_optimized_file)
    points = mesh_opt.points
    cells = mesh_opt.cells_dict

    if not cells:
        raise ValueError("Kein unterstützter Zelltyp im Mesh gefunden.")
    
    cell_type = next(iter(cells))
    cell_data = cells[cell_type]
    n_nodes = points.shape[0]

    # Schritt 4: Adjazenzmatrix aufbauen
    def build_adjacency(n_nodes, cells):
        rows, cols = [], []
        for cell in cells:
            for i in range(len(cell)):
                for j in range(i + 1, len(cell)):
                    rows.append(cell[i])
                    cols.append(cell[j])
                    rows.append(cell[j])
                    cols.append(cell[i])
        data = np.ones(len(rows), dtype=int)
        return coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))

    adj = build_adjacency(n_nodes, cell_data).tocsr()

    # Schritt 5: Reverse Cuthill-McKee
    rcm_order = reverse_cuthill_mckee(adj)
    new_points = points[rcm_order]

    inverse_map = np.zeros_like(rcm_order)
    inverse_map[rcm_order] = np.arange(len(rcm_order))
    new_cells = np.array([[inverse_map[node] for node in cell] for cell in cell_data])

    # Schritt 6: Neues Mesh schreiben
    mesh_new = meshio.Mesh(
        points=new_points,
        cells=[(cell_type, new_cells)],
        point_data=mesh_opt.point_data,
        cell_data=mesh_opt.cell_data
    )
    meshio.write(output_file, mesh_new)

    # Temporäre Dateien löschen (optional)
    os.remove(tmp_mesh_file)
    os.remove(tmp_optimized_file)

    print(f"[✓] Optimized and reordered Mesh stored: {output_file}")
