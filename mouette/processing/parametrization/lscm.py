from ...mesh.datatypes import *
from .base import BaseParametrization
from ...geometry import Vec
from ... import geometry as geom
from ...attributes.glob import euler_characteristic

import numpy as np
from numba import njit, prange

from osqp import OSQP
import scipy.sparse as sp
from scipy.sparse import linalg

@njit(cache=True, parallel=True)
def _build_lscm_system_numba_kernel(V, F):
    m = F.shape[0]
    cols, rows, vals = np.empty(12*m, dtype=np.int64), np.empty(12*m, dtype=np.int64), np.empty(12*m, dtype=np.float64)
    for t in prange(m):
        i,j,k = F[t,0], F[t,1], F[t,2]
        Pi, Pj, Pk = V[i,:], V[j,:], V[k,:]
        X,Y,_ = geom.face_basis(Pi,Pj,Pk)
        Qi = np.array([X.dot(Pi), Y.dot(Pi)])
        Qj = np.array([X.dot(Pj), Y.dot(Pj)])
        Qk = np.array([X.dot(Pk), Y.dot(Pk)])

        rows[12*t   ], cols[12*t   ], vals[12*t   ] = 2*t, 2*i, Qk[0] - Qj[0]
        rows[12*t+1 ], cols[12*t+1 ], vals[12*t+1 ] = 2*t, 2*j, Qi[0] - Qk[0]
        rows[12*t+2 ], cols[12*t+2 ], vals[12*t+2 ] = 2*t, 2*k, Qj[0] - Qi[0]
        rows[12*t+3 ], cols[12*t+3 ], vals[12*t+3 ] = 2*t, 2*i+1, Qk[1] - Qj[1]
        rows[12*t+4 ], cols[12*t+4 ], vals[12*t+4 ] = 2*t, 2*j+1, Qi[1] - Qk[1]
        rows[12*t+5 ], cols[12*t+5 ], vals[12*t+5 ] = 2*t, 2*k+1, Qj[1] - Qi[1]
        rows[12*t+6 ], cols[12*t+6 ], vals[12*t+6 ] = 2*t+1, 2*i, Qk[1] - Qj[1]
        rows[12*t+7 ], cols[12*t+7 ], vals[12*t+7 ] = 2*t+1, 2*j, Qi[1] - Qk[1]
        rows[12*t+8 ], cols[12*t+8 ], vals[12*t+8 ] = 2*t+1, 2*k, Qj[1] - Qi[1]
        rows[12*t+9 ], cols[12*t+9 ], vals[12*t+9 ] = 2*t+1, 2*i+1, Qj[0] - Qk[0]
        rows[12*t+10], cols[12*t+10], vals[12*t+10] = 2*t+1, 2*j+1, Qk[0] - Qi[0]
        rows[12*t+11], cols[12*t+11], vals[12*t+11] = 2*t+1, 2*k+1, Qi[0] - Qj[0]
    return rows, cols, vals

class LSCM(BaseParametrization):
    """
    Least-Square Conformal Map algorithm for computing a parametrization of a mesh.
    /!\\ The mesh should have the topology of a disk.
    Computed UVs are stored in the self.uvs container

    References:
        - [1] _Least Squares Conformal Maps for Automatic Texture Atlas Generation_, Levy et al. (2002)
        - [2] _Spectral Conformal Parameterization_, Mullen et al. (2008)
        - [3] _Intrinsic Parameterizations of Surface Meshes_, Desbrun et al. (2002)

    Example:
        [https://github.com/GCoiffier/mouette/blob/main/examples/parametrization/lscm.py](https://github.com/GCoiffier/mouette/blob/main/examples/parametrization/lscm.py)
    """

    @allowed_mesh_types(SurfaceMesh)
    def __init__(self, mesh : SurfaceMesh, verbose : bool=False, **kwargs):
        """
        Args:
            mesh (SurfaceMesh): the supporting mesh. Should be a surface with disk topology.
            verbose (bool, optional): verbose mode. Defaults to False.
            
        Keyword Args:
            eigen (bool, optional): whether to solve a linear system with two fixed points or use an eigen solver. Defaults to True
            save_on_corners (bool, optional): whether to store the results on face corners or vertices. Defaults to True
            solver_verbose (bool, optional): verbose level. Defaults to False.

        Attributes:
            uvs (Attribute): an attribute containing the uv-coordinates of the parametrization
            save_on_corners (bool): whether the coordinates are saved as a vertex attribute or a face_corner attribute
            residual (float): the least-square residual
        """
        super().__init__("LSCM", mesh, verbose=verbose, **kwargs)
        self.residual : float = None # Final value of LSCM energy (residual of least square)
        self._eigen = kwargs.get("eigen", True)
        self._solver_verbose = kwargs.get("solver_verbose", False)

    def run(self):
        """
        Calls the solver on the LSCM system.

        Raises:
            Exception: fails if the mesh is not a topological disk
        """
        if euler_characteristic(self.mesh)!=1:
            raise Exception("Mesh is not a topological disk. Cannot run LSCM.")
        if self._eigen:
            # U = self._solve_eigen()
            U = self._solve_scp()
        else:
            U = self._solve_lsqr(verbose=self._solver_verbose)
            # U = self._solve_AtA(verbose=self._solver_verbose)
        U = U.reshape((U.size//2, 2))
        U = self._scale(U)        
        # Retrieve uvs and write them in attribute
        if self.save_on_corners:
            self.uvs = self.mesh.face_corners.create_attribute("uv_coords", float, 2)
            for c,v in enumerate(self.mesh.face_corners):
                self.uvs[c] = U[v]
        else:
            self.uvs = self.mesh.vertices.create_attribute("uv_coords", float, 2)
            for v in self.mesh.id_vertices:
                self.uvs[v] = U[v]

    def _build_system(self):
        n = len(self.mesh.vertices)
        m = len(self.mesh.faces)
        rows, cols, vals = _build_lscm_system_numba_kernel(self.mesh.vertices._data, self.mesh.faces._data)
        A = sp.csc_matrix((vals, (rows, cols)),  shape=(2*m,2*n))
        self.log("Size of system :", A.shape)
        self.log(f"({A.nnz} non zero values)")
        return A

    def _solve_AtA(self, verbose:bool):
        self.log("Building system...")
        n = len(self.mesh.vertices)
        A = self._build_system()

        # index locked 1 has value (0,0) and index locked2 has value (1,1)
        e = self.mesh.boundary_edges[0]
        locked1, locked2 = self.mesh.edges[e]
        locked1, locked2 = min(locked1, locked2), max(locked1, locked2)

        instance = OSQP()
        Q = A.transpose() @ A
        Cst = sp.lil_matrix((4,2*n))
        Cst[0, 2*locked1] = 1
        Cst[1, 2*locked1+1] = 1
        Cst[2, 2*locked2] = 1
        Cst[3, 2*locked2+1] = 1
        Cst = Cst.tocsc()
        Cst_rhs = np.array([0.,0.,1.,0.])
        
        self.log("Solving system...")
        instance.setup(Q, q=None, A=Cst, l=Cst_rhs, u=Cst_rhs, eps_abs=0., verbose=verbose)
        res = instance.solve(raise_error=False)
        self.log(f"System solved in {res.info.run_time} s")
        self.residual = res.info.obj_val
        self.log(f"Residual: {self.residual}")
        return res.x


    def _solve_lsqr(self, verbose:bool):
        # add new variables y and solve:
        # min y^Ty s.t. y = Ax-b and Cx = d
        # https://osqp.org/docs/examples/least-squares.html
        self.log("Building system...")
        A = self._build_system()
        n_rows, n_cols = A.shape # (2F, 2V)

        # pin one boundary edge: locked1 = (0,0) and locked2 = (1,0)
        e = self.mesh.boundary_edges[0]
        locked1, locked2 = sorted(int(v) for v in self.mesh.edges[e])
        rows, cols, vals = np.arange(4), [2*locked1, 2*locked1+1, 2*locked2, 2*locked2+1], np.ones(4)
        Pin = sp.csc_matrix((vals, (rows, cols)), shape=(4, n_cols))
        pin_rhs = np.array([0., 0., 1., 0.])

        P = sp.block_diag([sp.csc_matrix((n_cols, n_cols)), sp.eye(n_rows)], format="csc")
        Cst = sp.bmat([[A, -sp.eye(n_rows)], [Pin, None]], format="csc")
        Cst_rhs = np.concatenate((np.zeros(n_rows), pin_rhs)) # equality constraints: l = u

        self.log("Solving system...")

        instance = OSQP()
        instance.setup(P, q=None, A=Cst, l=Cst_rhs, u=Cst_rhs, eps_abs=0., verbose=verbose)
        res = instance.solve(raise_error=False)
        self.log(f"System solved in {res.info.run_time} s")
        self.residual = res.info.obj_val
        self.log(f"Residual: {self.residual}")
        return res.x[:n_cols]


    def _solve_eigen(self):
        """Solves for a conformal map using the spectral conformal parametrization method: minimizes the conformal energy x^T L x (where L = A^T A)
          subject to x^T B x = 1, where B is the mass of the boundary vertices
        """
        self.log("Building system...")
        A = self._build_system()
        L = (A.T @ A).tocsc()
        n = L.shape[0]
        bnd = np.asarray(self.mesh.boundary_vertices, dtype=np.int64)
        bu, bv = 2*bnd, 2*bnd+1
        def apply_B(x):
            y = np.zeros(n)
            y[bu] = x[bu] - x[bu].mean()
            y[bv] = x[bv] - x[bv].mean()
            return y
        B = linalg.LinearOperator(L.shape, matvec=apply_B, dtype=np.float64)

        self.log("Solving for eigenvector...")
        # The smallest eigenvalue of L x = lambda B x is then the largest eigenvalue mu=1/lambda of B x = mu L x.
        eigs, U = linalg.eigsh(B, k=2, M=L, which="LA")
        self.log("Residual energy:", 1./eigs[1])
        U = U[:,1]
        return U

    def _solve_scp(self):
        """
        Spectral Conformal Parameterization [2]: minimizes the conformal energy x^T L x (L = A^T A)
        subject to x^T B x = 1, where B is the mass of the boundary vertices with the boundary centroid removed
        (separately for u and v). Constraining the boundary spread prevents the collapsed maps that minimize
        the energy under the identity normalization.

        Translations lie in the kernel of both L and B. Fixing one vertex at the origin removes them,
        which makes the reduced L positive definite. Since both L and B are translation invariant, this does not change the solution.
        The smallest eigenvalue of L x = lambda B x is then the largest eigenvalue mu=1/lambda of B x = mu L x.
        """
        self.log("Building system...")
        A = self._build_system()
        L = (A.T @ A).tocsc()
        n = L.shape[0] # 2 * #vertices
        bnd = np.asarray(self.mesh.boundary_vertices, dtype=np.int64)
        bu, bv = 2*bnd, 2*bnd+1

        # remove translations: fix the first boundary vertex at (0,0)
        keep = np.ones(n, dtype=bool)
        keep[[bu[0], bv[0]]] = False
        L_red = L[keep][:, keep].tocsc()

        def apply_B(x_red):
            x = np.zeros(n)
            x[keep] = x_red.ravel()
            y = np.zeros(n)
            y[bu] = x[bu] - x[bu].mean()
            y[bv] = x[bv] - x[bv].mean()
            return y[keep]
        B_red = linalg.LinearOperator(L_red.shape, matvec=apply_B, dtype=np.float64)

        self.log("Solving for generalized eigenvector...")
        # the smallest eigenvalue is doubled (rotation by 90 deg in the uv plane), so ask for the pair
        mu, X = linalg.eigsh(B_red, k=2, M=L_red, which="LA")
        i = int(np.argmax(mu))
        self.residual = 1. / mu[i] # conformal energy of the B-normalized solution
        self.log("Conformal energy:", self.residual)
        U = np.zeros(n)
        U[keep] = X[:, i]
        return U

    def _scale(self, U):
        # scale UVs in bounding box [0;1]^2
        xmin,xmax,ymin,ymax = float("inf"), -float("inf"), float("inf"), -float("inf")
        for i in range(U.shape[0]):
            u,v = U[i][0], U[i][1]
            xmin = min(xmin, u)
            xmax = max(xmax, u)
            ymin = min(ymin, v)
            ymax = max(ymax, v)
        scale_x = xmax-xmin
        scale_y = ymax-ymin
        scale = min(scale_x, scale_y)
        # apply scale
        return U/scale