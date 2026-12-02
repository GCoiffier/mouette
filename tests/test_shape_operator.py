import mouette as M
from utils import *
from data import *

import numpy as np

### Helpers ###

def _grid_height_field(fun, n=7, h=0.05):
    """Triangulated (2n+1)x(2n+1) grid of the height field z = fun(x,y), centered at origin.
    Faces are oriented so that normals point towards +z. Returns the mesh and the id of the center vertex."""
    xs = h * np.arange(-n, n+1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    V = np.stack((X.ravel(), Y.ravel(), fun(X, Y).ravel()), axis=1)
    k = 2*n+1
    idx = lambda i,j : i*k + j
    F = []
    for i in range(k-1):
        for j in range(k-1):
            F.append((idx(i,j), idx(i+1,j), idx(i+1,j+1)))
            F.append((idx(i,j), idx(i+1,j+1), idx(i,j+1)))
    return M.mesh.from_arrays(V, F=np.array(F)), idx(n,n)

def _as_array(attr, n):
    return np.asarray([attr[i] for i in range(n)], dtype=float).ravel()

def _orientation_sign(mesh, outward):
    """+1 where the mesh vertex normals agree with the provided analytic outward normal, -1 otherwise"""
    N = np.asarray(M.attributes.vertex_normals(mesh, persistent=False))
    return np.sign(np.sum(N*outward, axis=1))

def _torus_reference(mesh, R, r):
    """Analytic Gaussian/mean curvature (w.r.t outward normal) at each vertex of a torus centered at origin with axis z."""
    P = mesh.vertices[:]
    rho = np.hypot(P[:,0], P[:,1])
    cos_v = (rho - R)/r
    K = cos_v / (r*(R + r*cos_v))
    H = (R + 2*r*cos_v) / (2*r*(R + r*cos_v))
    core = np.stack((R*P[:,0]/rho, R*P[:,1]/rho, np.zeros_like(rho)), axis=1)
    return K, H, P - core

### Generic behavior ###

@pytest.mark.parametrize("m", TRI_SURFACES.items())
def test_shape_operator_runs(m):
    name, m = m
    SO = M.processing.ShapeOperator(m, verbose=False)()
    assert SO.shape_op.shape == (len(m.vertices), 2, 2)

@pytest.mark.parametrize("m", CLOSED_TRI_SURFACES.items())
def test_shape_operator_runs_closed(m):
    name, m = m
    SO = M.processing.ShapeOperator(m, verbose=False)()
    assert SO.shape_op.shape == (len(m.vertices), 2, 2)
    assert np.all(np.isfinite(SO.shape_op))

def test_non_triangular_raises():
    with pytest.raises(Exception):
        M.processing.ShapeOperator(M.procedural.torus(triangulate=False), verbose=False)

def test_accessors_before_run():
    SO = M.processing.ShapeOperator(M.procedural.icosphere(1), verbose=False)
    assert SO[0] is None
    assert SO.gaussian_curvature is None
    assert SO.mean_curvature is None

def test_getitem():
    m = M.procedural.torus(triangulate=True)
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    assert np.allclose(SO[3], SO.shape_op[3])

@pytest.mark.parametrize("m", TRI_SURFACES.items())
def test_curvature_attributes_are_accessible(m):
    name, m = m
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    K = SO.gaussian_curvature
    H = SO.mean_curvature
    for v in m.id_vertices:
        assert np.isscalar(K[v])
        assert np.isscalar(H[v])

@pytest.mark.parametrize("persistent", [True, False])
def test_curvature_with_and_without_persistent_attributes(persistent, monkeypatch):
    monkeypatch.setattr(M.config, "persistent_intermediate_attributes", persistent)
    m = M.procedural.torus(triangulate=True)
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    K = _as_array(SO.gaussian_curvature, len(m.vertices))
    assert np.allclose(K, np.linalg.det(SO.shape_op))

### Exact quadratic surfaces: the jet fit is exact, results should match analytically ###

def test_plane():
    m, c = _grid_height_field(lambda x,y : 0.*x)
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    assert np.allclose(SO.shape_op, 0., atol=1e-8)

@pytest.mark.parametrize("a,b", [(1.,1.), (2.,0.5), (1.,-1.), (3., 0.)])
def test_paraboloid(a,b):
    m, c = _grid_height_field(lambda x,y : a*x*x + b*y*y)
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    S = SO[c]
    # curvatures at the apex of z = ax²+by²
    assert np.isclose(np.linalg.det(S), 4*a*b, atol=1e-6)
    # normal points toward +z, i.e. towards the concave side: H is negative with mouette's sign convention
    assert np.isclose(np.trace(S)/2, -(a+b), atol=1e-6)
    assert np.allclose(np.sort(np.linalg.eigvals(S).real), np.sort([-2*a, -2*b]), atol=1e-6)
    assert np.isclose(SO.gaussian_curvature[c], 4*a*b, atol=1e-6)
    assert np.isclose(SO.mean_curvature[c], -(a+b), atol=1e-6)

def test_rotation_invariance():
    m, c = _grid_height_field(lambda x,y : 2*x*x + 0.5*y*y + x*y)
    S0 = M.processing.ShapeOperator(m, verbose=False)(2)[c]
    R = M.geometry.rotate_around_axis
    ax = M.Vec.normalized(M.Vec(1., 2., 3.))
    m.vertices._data = np.array([R(M.Vec(*p), ax, 0.7) for p in m.vertices[:]])
    S1 = M.processing.ShapeOperator(m, verbose=False)(2)[c]
    assert np.isclose(np.linalg.det(S0), np.linalg.det(S1), atol=1e-6)
    assert np.isclose(np.trace(S0), np.trace(S1), atol=1e-6)

### Discretized smooth surfaces ###

@pytest.mark.parametrize("R", [1., 2., 0.5])
def test_sphere(R):
    m = M.procedural.icosphere(3, radius=R)
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    nv = len(m.vertices)
    sign = _orientation_sign(m, m.vertices[:])
    K = _as_array(SO.gaussian_curvature, nv)
    H = _as_array(SO.mean_curvature, nv)
    assert np.allclose(K, 1/R**2, rtol=0.03)
    assert np.allclose(sign*H, 1/R, rtol=0.03)

def test_scaling():
    m = M.procedural.torus(triangulate=True)
    K1 = _as_array(M.processing.ShapeOperator(m, verbose=False)(2).gaussian_curvature, len(m.vertices))
    m.vertices._data = 3. * m.vertices[:]
    K3 = _as_array(M.processing.ShapeOperator(m, verbose=False)(2).gaussian_curvature, len(m.vertices))
    assert np.allclose(K3, K1/9, atol=1e-8)

def test_torus():
    R, r = 1., 0.3
    m = M.procedural.torus(60, 40, R, r, triangulate=True)
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    nv = len(m.vertices)
    K_ref, H_ref, outward = _torus_reference(m, R, r)
    sign = _orientation_sign(m, outward)
    K = _as_array(SO.gaussian_curvature, nv)
    H = _as_array(SO.mean_curvature, nv)
    assert np.max(np.abs(K - K_ref)) < 0.1 # K ranges in [-2.6, 1.6]
    assert np.max(np.abs(sign*H - H_ref)) < 0.1 # H ranges in [0.5, 2.6]

@pytest.mark.parametrize("m,chi", [
    (M.procedural.icosphere(3), 2),
    (M.procedural.torus(60, 40, triangulate=True), 0),
])
def test_gauss_bonnet(m, chi):
    """Integrating K with barycentric vertex areas should yield 2*pi*chi"""
    SO = M.processing.ShapeOperator(m, verbose=False)(2)
    K = _as_array(SO.gaussian_curvature, len(m.vertices))
    A = np.asarray(M.attributes.face_area(m, persistent=False))
    vertex_area = np.zeros(len(m.vertices))
    for i in range(3):
        np.add.at(vertex_area, m.faces._data[:,i], A/3)
    assert abs(np.sum(K*vertex_area) - 2*np.pi*chi) < 0.1
