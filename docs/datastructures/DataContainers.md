---
title: "Data Management"
---

`mouette` is architectured around the concept of **data containers**, which are containers dedicated to the storage of one type of elements in a mesh and all of its attributes. Data structures in mouette are then defined as collections of specific data containers:

- A [`PointCloud`](./PointClouds.md) object only has one container named `vertices` such that `object.vertices[i]` is a 3D vector containing the position of vertex `i` in space.

- In addition to the `vertices` container, a [`Polyline`](./PolyLines.md) object also defines an `edges` container, which stores pairs of vertex indices.

- A [`SurfaceMesh`](./SurfaceMeshes.md) object adds the `faces` and `face_corners` containers.

- Finally, a [`VolumeMesh`](./VolumeMeshes.md) objects adds a `cells` container and two corner containers: `cell_corners` and `cell_faces`.

Since mouette version `2.0`, data containers are wrappers around numpy arrays. This allows for efficient vectorization of computations (for instance, for computing attributes).

Data containers allow to manage attributes, which are additional data associated to each element in the container. Methods are provided for creating, registering, accessing or deleting attributes. For instance, a `"normals"` attribute can be defined for each face of a surface mesh, or a `"uv_coords"` attribute can be defined at each face corners. Attributes are exported with the mesh when the output format supports them. See [the specific documentation on attributes](../attributes/attributes.md)

## The `DataContainer` class

::: mouette.mesh.data_container.DataContainer
    options:
      heading_level: 3

::: mouette.mesh.data_container._BaseDataContainer
    options:
      heading_level: 3
      
## The `CornerDataContainer` class

::: mouette.mesh.data_container.CornerDataContainer
    options:
      heading_level: 3
