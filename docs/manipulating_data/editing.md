---
title: "Edition and Manual Creation"
---

Alongside loading and saving various file formats, `mouette` allows to create datastructures from scratch. This can be done using the `RawMeshData` class. Unlike other classes that inherit from the `Mesh` class and are not mutable, a `RawMeshData` stores mesh elements as lists, which enables iterative construction:

```python
data = M.mesh.RawMeshData()
# use += instead of append to add several elements
data.vertices += [[0,0,0],[1,2,3],[1,-1,0],[0,1,-2]] 
data.edges.append((0,2))
data.faces.append((0,1,2))
data.faces.append((0,1,3))
```

When all operations are done, the `instantiate` method of the `RawMeshData` class can be called. This will sanitize the data under the hood, generate eventual corner data, convert everything into numpy arrays and return a derived `Mesh` class depending on the dimensionality of the received data ([`PointCloud`][mouette.mesh.datatypes.pointcloud.PointCloud], [`Polyline`](../../01 - Datastructures/02_PolyLines/#polyline), [`SurfaceMesh`](../../01 - Datastructures/03_SurfaceMeshes/#surfacemesh) or [`VolumeMesh`](../../01 - Datastructures/04_VolumeMeshes/#volumemesh) object)


```python
raw_surface = M.mesh.RawMeshData()
raw_surface.vertices += [[0,0,0],[1,2,3],[1,-1,0],[0,1,-2]]
raw_surface.faces.append((0,1,2))
raw_surface.faces.append((0,1,3)) 
surface = raw_surface.instantiate() # This will create everything
```

Alternatively, a dimension number can be specified to _force_ the constructed mesh to have a given type. In that case, data containers that have a too large dimensionality will be discarded:

```python
raw = M.mesh.RawMeshData()
raw.vertices += [[0,0,0],[1,2,3],[1,-1,0],[0,1,-2]]
raw.faces.append((0,1,2))
raw.faces.append((0,1,3)) 
raw.cells.append((0,1,2,3))

volume = raw.instantiate() # will be a volume mesh
surface = raw.instantiate(2) # will be a surface mesh and raw.cells is discarded
```

```python
raw = M.mesh.RawMeshData()
raw.vertices += [[0,0,0],[1,2,3],[1,-1,0],[0,1,-2]]
point = raw.instantiate(0) # will be a point cloud
surface = raw.instantiate(2) # will be a surface mesh with empty face and edge containers
```


## RawMeshData

::: mouette.mesh.datatypes.raw.RawMeshData
    options:
      heading_level: 3