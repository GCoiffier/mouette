import numpy as np
from numba import njit, prange

from .worker import Worker
from ..mesh.datatypes import *
from ..mesh.mesh_attributes import Attribute
from ..operators import adjacency_matrix
from .. import attributes
from .. import config

@njit(cache=True, parallel=True)
def _shape_operator_kernel(V, Normals, ptr, idx):
    """Fits a second order jet on the patch of each vertex and returns the Vx2x2 array of shape operators.
    The patch of vertex v is given in CSR format by idx[ptr[v]:ptr[v+1]]"""
    nV = V.shape[0]
    out = np.zeros((nV, 2, 2))
    for v in prange(nV):
        patch = idx[ptr[v]:ptr[v+1]]
        k = patch.size
        if k < 3: continue # isolated vertex: no tangent plane can be estimated
        pts = np.empty((k, 3))
        for i in range(k):
            pts[i] = V[patch[i]]
        P = V[v]

        ### Find local best tangent plane: eigenvectors of the covariance matrix (ascending eigenvalues)
        c = np.zeros(3)
        for i in range(k):
            c += pts[i]
        c /= k
        D = pts - c
        _, vecs = np.linalg.eigh(D.T @ D)
        N = np.ascontiguousarray(vecs[:, 0])
        if np.dot(N, Normals[v]) < 0: N = -N
        X = np.ascontiguousarray(vecs[:, 2]) # first principal direction: unit and tangent
        Y = np.array((
            X[1]*N[2] - X[2]*N[1],
            X[2]*N[0] - X[0]*N[2],
            X[0]*N[1] - X[1]*N[0]))

        ### Coordinates of all points in the local frame
        d = pts - P
        U = d @ X
        Vc = d @ Y
        W = d @ N

        ### Fit best second order approximation: min sum (a1 u + a2 v + a3 u² + a4 uv + a5 v² - w)²
        A = np.empty((k, 5))
        A[:, 0] = U
        A[:, 1] = Vc
        A[:, 2] = U*U
        A[:, 3] = U*Vc
        A[:, 4] = Vc*Vc
        a = np.linalg.lstsq(A, W)[0]
        a1, a2, a3, a4, a5 = a[0], a[1], a[2], a[3], a[4]

        ### Shape operator from the fitted jet: -II @ I^-1
        E = 1 + a1*a1
        F = a1*a2
        G = 1 + a2*a2
        sqr = np.sqrt(a1*a1 + a2*a2 + 1)
        e = 2*a3/sqr
        f = a4/sqr
        g = 2*a5/sqr
        det_I = E*G - F*F
        # I^-1 = [[G, -F], [-F, E]] / det_I
        out[v, 0, 0] = -(e*G - f*F) / det_I
        out[v, 0, 1] = -(-e*F + f*E) / det_I
        out[v, 1, 0] = -(f*G - g*F) / det_I
        out[v, 1, 1] = -(-f*F + g*E) / det_I
    return out


class ShapeOperator(Worker):

    @allowed_mesh_types(SurfaceMesh)
    def __init__(self, mesh : SurfaceMesh, verbose: bool = True):
        """Computes the shape operator at each vertex of a triangle mesh. The method is based on least-square fitting of a second order polynomial to a neighborhood of points near each vertex. The size of this neighborhood can be specified in the `.run()` method to vary the amount of smoothing.

        The shape operator can only be computer for triangular meshes. If the mesh is not triangular, an error will be raised.

        Args:
            mesh (SurfaceMesh): The input surface mesh. Should be triangulated.
            verbose (bool, optional): Verbose mode. Defaults to True.

        Attributes:
            shape_op (np.ndarray): a Vx2x2 array containing the 2x2 shape operator matrix for each vertex
            vertex_normals (Attribute): an attribute storing the vertex normals (or a numpy array if attributes are not stored by default)
        
        References:
            [1] Estimating Differential Quantities Using Polynomial Fitting of Osculating Jets, F.Cazals & M.Pouget (2003)
            [2] https://github.com/alecjacobson/geometry-processing-curvature
        """
        super().__init__("ShapeOperator", verbose)

        self.mesh : SurfaceMesh = mesh
        if not self.mesh.is_triangular(): raise Exception("The input mesh is not triangular.")
        self.shape_op : np.ndarray = None
        self._gaussian_curv : Attribute = None
        self._mean_curv : Attribute = None
        self._patch_ptr : np.ndarray = None # patches of vertices in CSR format: patch of v is _patch_idx[_patch_ptr[v]:_patch_ptr[v+1]]
        self._patch_idx : np.ndarray = None
        self._varea : Attribute = None
        self.vertex_normals : Attribute  = attributes.vertex_normals(self.mesh, persistent=config.persistent_intermediate_attributes)

    def run(self, patch_size : int = 3):
        """Runs the computation of the shape operator for each vertex.

        Args:
            patch_size (int, optional): max number of edges that separate the central vertex to a considered neighbor. Higher values mean that the polynomial approximation is fitted onto a larger neighborhood of the point, providing more stability but smoothing out the result. Defaults to 3.
        """
                
        # build adjacency matrix to recover patches
        adj = adjacency_matrix(self.mesh)
        adj.setdiag(1) # adjacency + Id
        if patch_size>1:
            adj = pow(adj, patch_size-1)
        adj = adj.tocsr()
        self._patch_ptr = adj.indptr.astype(np.int64)
        self._patch_idx = adj.indices.astype(np.int64)

        # invalidate curvatures computed from a previous run
        self._gaussian_curv = None
        self._mean_curv = None

        self.log("Fit second order surfaces on vertex patches")
        normals = np.ascontiguousarray(self.vertex_normals, dtype=np.float64)
        self.shape_op = _shape_operator_kernel(self.mesh.vertices._data, normals, self._patch_ptr, self._patch_idx)

    def __getitem__(self, key):
        if self.shape_op is None: return None
        return self.shape_op[key, :, :]

    @property
    def vertex_area(self) -> Attribute:
        """Local area of each vertex neighborhood. Useful for computing the integrated GC or MC (area*det or area*trace).
        """
        if self._varea is None:
            f_area = attributes.face_area(self.mesh, persistent=config.persistent_intermediate_attributes)
            self._varea = attributes.interpolate_faces_to_vertices(self.mesh, f_area, persistent=config.persistent_intermediate_attributes, weight="sum", name="area")
        return self._varea
    
    @property
    def gaussian_curvature(self) -> Attribute:
        """Gaussian curvature estimator at each vertex. Defined as the determinant of the shape operator. For the integrated curvature, multiply by `vertex_area`/3.

        Returns:
            ArrayAttribute: Gaussian curvature as one float per vertex
        """
        if self.shape_op is None: return None
        if self._gaussian_curv is None:
            self._gaussian_curv = self.mesh.vertices.register_array_as_attribute("gaussian_curvature", np.linalg.det(self.shape_op))
        return self._gaussian_curv

    @property
    def mean_curvature(self) -> Attribute:
        """Mean curvature estimator. Defined as half the trace of the shape operator.

        Returns:
            ArrayAttribute: Mean curvature as one float per vertex.
        """
        if self.shape_op is None: return None
        if self._mean_curv is None:
            self._mean_curv = self.mesh.vertices.register_array_as_attribute("mean_curvature", np.trace(self.shape_op, axis1=1, axis2=2)/2)
        return self._mean_curv