---
title: "Matrix operators"
---

## Connectivity operators

:::mouette.operators.adjacency
    options:
        heading_level: 3
        filters:
            - "!Mesh"
            - "!PointCloud"
            - "!PolyLine"
            - "!SurfaceMesh"
            - "!VolumeMesh"
            - "!check_argument"

## Gradient operator

```python
    G = M.operators.gradient(mesh)
    my_fun = mesh.vertices.get_attribute("f").as_array()
    grad = G @ my_fun
```

:::mouette.operators.gradient_op
    options:
        heading_level: 3
        members:
            - gradient


## Laplacian operators
[https://en.wikipedia.org/wiki/Discrete_Laplace_operator#Mesh_Laplacians](https://en.wikipedia.org/wiki/Discrete_Laplace_operator#Mesh_Laplacians)

We refer to [this course](https://www.cs.cmu.edu/~kmcrane/Projects/Other/SwissArmyLaplacian.pdf) for a great overview of the Laplacian operator and its use in geometry processing.

For the generalization to volumes, see [this pdf](https://www.cs.cmu.edu/~kmcrane/Projects/Other/nDCotanFormula.pdf)

#### Example

```python
import mouette as M
import numpy as np

mesh = M.mesh.load("path/to/my/mesh/mesh.obj")
W = M.operators.laplacian(mesh,cotan=True)
A = M.operators.area_weight_matrix(mesh, inverse=True)
L = A @ W # discretization of the laplace-beltrami operator is inverted mass matrix times the cotan weight matrix
X = np.random.random(len(mesh.vertices)) # a value in (0,1) per vertex
for _ in range(10):
    X = W.dot(X) # perform 10 steps of diffusion
```

:::mouette.operators.laplacian_op
    options:
        heading_level: 3
        members:
            - graph_laplacian
            - laplacian
            - laplacian_triangles
            - volume_laplacian
            - laplacian_tetrahedra
            - area_weight_matrix
            - cotan_edge_diagonal
            - area_weight_matrix_faces
            - volume_weight_matrix