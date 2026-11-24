---
title: "Per element attributes"
---

Mouette allows for common quantities to be computed over mesh elements. Functions from the `mouette.attributes` module include:

- a `persistent` boolean parameter: whether to store the data as an `Attribute` (or a `SparseAttribute` for sparse quantities) on the mesh, or to simply return a numpy array (or a dictionary).  
- a `name` parameter, which specifies the name of the attribute when it is stored on the mesh.

Most attributes are dense by default (since a value would exist for every element). For non-dense attributes, an argument `sparse` is added for the user to choose the type of container.

## Vertices

:::mouette.attributes.attr_vertices
    options:
        heading_level: 3
        filters:
            - "!Mesh"
            - "!PointCloud"
            - "!PolyLine"
            - "!SurfaceMesh"
            - "!VolumeMesh"

## Edges

:::mouette.attributes.attr_edges
    options:
        heading_level: 3
        filters:
            - "!Mesh"
            - "!PointCloud"
            - "!PolyLine"
            - "!SurfaceMesh"
            - "!VolumeMesh"

## Faces

:::mouette.attributes.attr_faces
    options:
        heading_level: 3
        filters:
            - "!Mesh"
            - "!PointCloud"
            - "!PolyLine"
            - "!SurfaceMesh"
            - "!VolumeMesh"

## Face Corners

:::mouette.attributes.attr_corners
    options:
        heading_level: 3
        filters:
            - "!Mesh"
            - "!PointCloud"
            - "!PolyLine"
            - "!SurfaceMesh"
            - "!VolumeMesh"

## Cells

:::mouette.attributes.attr_cells
    options:
        heading_level: 3
        filters:
            - "!Mesh"
            - "!PointCloud"
            - "!PolyLine"
            - "!SurfaceMesh"
            - "!VolumeMesh"
