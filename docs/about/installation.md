---
title: "Installation"
---

`mouette` can be installed using pip:

```bash
pip install mouette
```

or from sources:

```bash
git clone https://github.com/GCoiffier/mouette.git
cd mouette
pip3 install .
```

## Dependencies 
- [numpy](https://numpy.org/) (data storage as arrays)
- [scipy](https://scipy.org/) (sparse arrays and matrices)
- [numba](https://numba.pydata.org/) (jit compiler for speeding up computations)
- [OSQP](https://osqp.org/) (quadratic programming algorithm with linear equalities and inequalities as constraints)
- [meshio](https://pypi.org/project/meshio/) (file input/output)
- [aenum](https://pypi.org/project/aenum/) (better enumerations)
- [tqdm](https://tqdm.github.io/) (cool progress bars)