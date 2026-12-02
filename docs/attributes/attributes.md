---
Title: Defining attributes on a mesh
---

`mouette` allows the definition of arbitrary numerical quantities as the form of attributes over mesh elements. This is done via the [corresponding methods of the DataContainer class](../datastructures/DataContainers.md):

```python
# an attribute storing one floating-point number per vertex
my_v_attribute = mesh.vertices.create_attribute("my_attribute", float)
my_v_attribute[3] = 4.

# an attribute storing two integers per face
my_f_attribute = mesh.faces.create_attribute("my_attribute", 2, int)
m_f_attribute[2] = [1,3]
```

Attributes can store booleans, integers, floating-point numbers and complex numbers using the provided python types `bool`, `int`, `float` and `complex`. By default, attributes are stored as dense numpy array with matching size with their data container. It is also possible to define sparse attributes that are stored as python dictionaries. This allows for attributes to only be defined for a subset of elements with a default value for every other elements, and also iterate over only the elements for which the attribute is defined.

In the [`M.attributes` submodule](per_elements.md), `mouette` implements classical quantities to be computed on a mesh as attributes.


## The `Attribute` class

::: mouette.mesh.mesh_attributes.Attribute
    options:
      heading_level: 3

## The `SparseAttribute` class

::: mouette.mesh.mesh_attributes.SparseAttribute
    options:
      heading_level: 3

### Iterating over a sparse attribute

Iteration over a sparse attributes corresponds to iterations **over the non-default elements** only.


```python
m = M.mesh.from_arrays([[0,0,0], [0,1,0], [0,0,1], [1,0,0]], E=[[0,1],[0,2], [0,3], [1,2]])

a = m.edges.create_attribute("dense", int, sparse=False)
b = m.edges.create_attribute("sparse", int, sparse=True)
a[1] = 42
a[2] = 110
b[1] = 42
b[2] = 110

for x in a:
    print(x)
# will print 0, 42, 110, 0

for x in b:
    print(x)
# will print 42, 110
```