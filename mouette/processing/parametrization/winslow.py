from numba import njit, prange
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from time import time

from .base import BaseParametrization
from ...mesh.datatypes import *
from ...mesh.mesh import from_arrays
from ...mesh.mesh_attributes import Attribute
from ... import geometry as geom
from ...attributes import euler_characteristic

@njit(cache=True, fastmath=True)
def chi(D, eps):
    # regularization function
    return (D + np.sqrt(eps*eps + D*D))/2

@njit(cache=True, fastmath=True)
def chi_deriv(D,eps):
    # Derivative of the regularization
    return 0.5 + D/(2 * np.sqrt(eps*eps + D*D))

@njit(cache=True, fastmath=True, parallel=True)
def jacobians(pts, tri, ref_jacs):
    n = tri.shape[0]
    J = np.empty((n, 2, 2))
    for t in prange(n):
        A, B, C = tri[t,0], tri[t,1], tri[t,2]
        u0 = pts[2*B]   - pts[2*A];   v0 = pts[2*C]   - pts[2*A]
        u1 = pts[2*B+1] - pts[2*A+1]; v1 = pts[2*C+1] - pts[2*A+1]
        R = ref_jacs[t]
        J[t,0,0] = u0*R[0,0] + v0*R[1,0]
        J[t,0,1] = u0*R[0,1] + v0*R[1,1]
        J[t,1,0] = u1*R[0,0] + v1*R[1,0]
        J[t,1,1] = u1*R[0,1] + v1*R[1,1]
    return J

@njit(cache=True, fastmath=True)
def min_det(pts, tris, ref_jacs):
    J = jacobians(pts, tris, ref_jacs)
    return np.min(J[:,0,0]*J[:,1,1] - J[:,0,1]*J[:,1,0])

@njit(cache=True, fastmath=True)
def winslow_energy_and_gradient(X, locked, tri, ref_jacs, areas, wf, wg, eps):
    """
    Regularized Winslow energy and its gradient, computed in a single serial pass over triangles.
    Each triangle scatters its gradient contributions directly onto its three vertices.
    Gradients of locked vertices are zeroed at the end.
    """
    n_tri = tri.shape[0]
    grad = np.zeros_like(X)
    E = 0.
    for t in range(n_tri):
        iA, iB, iC = tri[t,0], tri[t,1], tri[t,2]
        xA, yA = X[2*iA], X[2*iA+1]
        u0 = X[2*iB] - xA; u1 = X[2*iB+1] - yA # B-A
        v0 = X[2*iC] - xA; v1 = X[2*iC+1] - yA # C-A
        R00, R01, R10, R11 = ref_jacs[t,0,0], ref_jacs[t,0,1], ref_jacs[t,1,0], ref_jacs[t,1,1]

        # J = [B-A, C-A] @ R
        J00 = u0*R00 + v0*R10
        J01 = u0*R01 + v0*R11
        J10 = u1*R00 + v1*R10
        J11 = u1*R01 + v1*R11

        detJ = J00*J11 - J01*J10
        sq = np.sqrt(eps*eps + detJ*detJ)
        chiJ = 0.5*(detJ + sq)
        inv_chi = 1./chiJ
        inv_sq = 1./sq # = chi'(detJ) / chi(detJ)
        fJ = (J00*J00 + J01*J01 + J10*J10 + J11*J11) * inv_chi
        gJ = (detJ*detJ + 1.) * inv_chi
        w = areas[t]
        E += w * (wf*fJ + wg*gJ)

        # dphi/dJ = cJ * J + cK * K   where K = cofactor matrix of J = d(det)/dJ
        cJ = 2. * w * wf * inv_chi
        cK = w * (2.*wg*detJ*inv_chi - (wf*fJ + wg*gJ)*inv_sq)
        D00 = cJ*J00 + cK*J11
        D01 = cJ*J01 - cK*J10
        D10 = cJ*J10 - cK*J01
        D11 = cJ*J11 + cK*J00

        # chain rule: dphi/d[B-A, C-A] = D @ R^T
        gBx = D00*R00 + D01*R01
        gCx = D00*R10 + D01*R11
        gBy = D10*R00 + D11*R01
        gCy = D10*R10 + D11*R11
        grad[2*iA] -= gBx + gCx; grad[2*iA+1] -= gBy + gCy
        grad[2*iB] += gBx;       grad[2*iB+1] += gBy
        grad[2*iC] += gCx;       grad[2*iC+1] += gCy

    for v in range(locked.shape[0]):
        if locked[v]:
            grad[2*v] = 0.
            grad[2*v+1] = 0.
    return E, grad

def untangle(
    points: np.ndarray,
    locked: np.ndarray,
    triangles: np.ndarray,
    ref_jacs: np.ndarray,
    verbose: bool = False,
    **kwargs
) -> np.ndarray :
    """
    Minimizes the regularized Winslow functional to untangle a 2D triangulation.

    Args:
        points (np.ndarray[float]): Initial position of points in 2D. Should be of shape (V,2) or (2V,)
        locked (np.ndarray[bool]): Which points have a fixed position. Should be of shape (V,)
        triangles (np.ndarray[int]): Indices of triangles. Should be of shape (T,3)
        ref_jacs (np.ndarray[float]): Perfect element to consider for Jacobian computation for each triangle. Should be of shape (T,2,2).
        verbose (bool,optional): Verbose mode. Defaults to False.
    
    Keyword Args:
        areas (np.ndarray[float]): Areas of triangles in original mesh. Used as a weighting term in the energy's summation. Should be of shape (T,). Defaults to np.ones(T).
        weight_angles (float, optional): weight coefficient for the angle conservation term (f). Defaults to 1.
        weight_areas (float, optional): weight coefficient for the area conservation term (g). Defaults to 1.
        iter_max (int, optional): Maximum number of iterations in the L-BFGS solver. Defaults to 2000.
        n_eps_update (int, optional): number of updates of the regularization's epsilon. Defaults to 10.
        stop_if_positive (bool, optional): enable early stopping as soon as all dets are positive. Defaults to False.

    Returns:
        np.ndarray[float]: final positions of points in 2D, in shape (2V,)

    Raises:
        Exception: fails if the provided points are not of shape (V,2) or (2V,) 

    References:
        [1] _Foldover-free maps in 50 lines of code_, Garanzha et al., ACM ToG 2021
    """
    n_eps_update = kwargs.get("n_eps_update", 10)
    wf = kwargs.get("weight_angles", 1.)
    wg = kwargs.get("weight_areas", 1.)
    bfgs_iter_max = kwargs.get("iter_max", 2_000)
    stop_if_pos = kwargs.get("stop_if_positive",False)
    areas = kwargs.get("areas", None)
    
    if len(points.shape)>1:
        if points.shape[1]!=2:
            raise Exception("Points should be 2-dimensionnal. Please provide a numpy array of shape (N,2).")
        points = points.reshape(-1)
    
    if areas is None:
        areas = np.ones(triangles.shape[0])

    if verbose:
        print("WEIGHT ANGLES:", wf)
        print("WEIGHT AREAS:", wg)

    previous_eps = None
    for _ in range(n_eps_update):
        mindet = min_det(points, triangles, ref_jacs)
        if mindet>0 and stop_if_pos: break
        eps = np.sqrt(1e-12 + 0.04*min(mindet, 0)**2) # the regularization parameter e
        if eps==previous_eps: 
            # epsilon has not changed since previous iteration: we have converged.
            break
        previous_eps=eps
        if verbose:
            print("min det=", mindet)
            print("epsilon=", eps)
        it = 0
        t0 = time()
        def callback(intermediate_result):
            nonlocal it, t0
            it += 1
            if it%100==0:
                dt = 1000.*(time()-t0)/100
                print(f"iter {it:4d} | E = {intermediate_result.fun:.6e} | time/it = {dt:.3}ms")
                t0 = time()

        points = fmin_l_bfgs_b(
            winslow_energy_and_gradient, points,
            args=(locked, triangles, ref_jacs, areas, wf, wg, eps),
            callback=callback if verbose else None,
            maxiter=bfgs_iter_max
        )[0]
    if verbose: print("min det=", min_det(points, triangles, ref_jacs))
    return points


class WinslowInjectiveEmbedding(BaseParametrization):
    """
    Foldover-free map to the plane: computes an injective embedding in the plane starting from the provided $uv$-coordinates by minimizing the regularized Winslow functionnal
    of Garanzha et al. [1]. This class is essentially a wrapper around the `untangle` function.
    
    Warning: 
        The input mesh should have the topology of a disk.

        UV coordinates are computed per vertex and not per corner. See `mouette.attributes.scatter_vertices_to_corners` for conversion.

    References:
        [1] _Foldover-free maps in 50 lines of code_, Garanzha et al., ACM ToG 2021

    Example:
        See [https://github.com/GCoiffier/mouette/blob/main/examples/winslow_untangle.py](https://github.com/GCoiffier/mouette/blob/main/examples/winslow_untangle.py)
    """
            
    @allowed_mesh_types(SurfaceMesh)
    def __init__(self, 
        mesh : SurfaceMesh, 
        uv_init : np.ndarray|Attribute, 
        lmbd : float = 1., 
        n_iter_max : int = 2_000, 
        stop_if_positive : bool = False, 
        verbose : bool = True, 
        **kwargs
    ):
        """
        Args:
            mesh (SurfaceMesh): the supporting mesh. Should be a surface with disk topology.
            
            uv_init (np.ndarray|Attribute): array of initial uv-coordinates per vertices. np.array of shape (V,2) or an Attribute object.
            
            lmbd (float, optional): weighting term between the two energies. Higher lambda means more focus on area preservation instead of angle preservation. Defaults to 1.
            
            n_iter_max (int, optional): maximal number of BFGS iterations. Defaults to 10_000.

            stop_if_positive (bool, optional): whether to stop the optimization as soon as all determinants are positive. Defaults to False.
            verbose (bool, optional): verbose mode. Defaults to True.
        
        Keyword Args:
            ref_jacs (np.ndarray, optional): array of shape (F,2,2) that contains, for each face, the 2x2 reference Jacobian of the face. If not provided, reference Jacobians are taken as the identity matrix. Defaults to None.

            areas (Attribute, optional): face areas, or weight per face in winslow energy. If not provided, weights are taken as 1 for each face. Defaults to None.

            solver_verbose (bool, optional): Verbose tag for the L-BFGS solver. Defaults to False.

        Attributes:
            uvs (Attribute): an attribute containing the uv-coordinates of the parametrization
        """
        super().__init__("Winslow", mesh, verbose=verbose, uv_attr=uv_init, **kwargs)
        self._save_on_corners = False
        self.lmbd = lmbd
        self.iter_max = n_iter_max
        self.stop_if_pos = stop_if_positive
        self.ref_jacs = kwargs.get("ref_jacs", None)
        self._solver_verbose = kwargs.get("solver_verbose", False)
        self._areas = kwargs.get("areas", None)
        self.n_eps_update = kwargs.get("n_eps_update", 10)
        
    def run(self):
        """
        Calls the solver.

        Raises:
            Exception: fails if the mesh is not a triangulation of a topological disk
        """
        if euler_characteristic(self.mesh)!=1:
            raise Exception("Mesh is not a topological disk")
        if not self.mesh.is_triangular():
            raise Exception("Mesh is not triangular.")

        if self.ref_jacs is not None:
            ref_jacs = np.asarray(self.ref_jacs)
        else:
            ref_jacs = np.tile(np.eye(2), (len(self.mesh.faces),1,1)) # reference element is identity by defaults
        source_area = sum([geom.triangle_area_2D(self.uvs[A], self.uvs[B], self.uvs[C]) for (A,B,C) in self.mesh.faces])        
        scale = np.sqrt(len(self.mesh.faces)/source_area)

        points = np.asarray(self.uvs).reshape(-1) # flattened uv array 
        points *= scale
        final_points = untangle(
            points,  
            self.mesh._vertex_on_border, 
            self.mesh.faces._data, 
            ref_jacs,
            areas=self._areas, 
            weight_angles=1., 
            weight_areas=self.lmbd, 
            verbose=self.verbose, 
            stop_if_positive = self.stop_if_pos, 
            iter_max=self.iter_max, 
            n_eps_update=self.n_eps_update
        )
        final_points /= scale

        # Retrieve uvs and write them in attribute
        self.uvs = self.mesh.vertices.register_array_as_attribute("uv_coords", final_points.reshape((-1,2)))

    @property
    def flat_mesh(self) -> SurfaceMesh:
        """
        A flat representation of the mesh where uv-coordinates are copied to xy.

        Returns:
            SurfaceMesh: the flat mesh
        """
        if self.uvs is None: return None
        return from_arrays(self.uvs, F=self.mesh.faces._data)