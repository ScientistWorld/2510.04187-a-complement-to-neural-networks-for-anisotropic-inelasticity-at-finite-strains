# A Complement to Neural Networks for Anisotropic Inelasticity at Finite Strains

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.04187"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.04187-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.04187](https://arxiv.org/abs/2510.04187) |
|:---|:---|
| **Domain** | Computational mechanics / learned constitutive modeling |
| **TL;DR** | The paper learns thermodynamically structured finite-strain inelastic material laws and uses a liquid neural network to stabilize hidden-state training. |

## Summary

The paper targets neural constitutive laws for finite-strain inelasticity,
including anisotropic materials. It uses invariant-based energy and dissipation
networks with a liquid auxiliary dynamics model for the internal variables. The
released code includes PWTEH material-point data, trained checkpoints, and
finite-element scripts. This reproduction first packages the released
constitutive inference path as a reusable benchmark with method-independent
evaluation.

## Problem

Learn a finite-strain inelastic constitutive law from stress-strain histories so
that it can predict stresses along unseen loading paths and remain usable inside
finite-element simulations. The benchmark focuses on plane-strain perforated
plate-with-two-elliptic-holes material-point histories generated from a
classical reference model.

## The paper's method

The paper combines thermodynamically structured neural constitutive modeling
with a liquid-neural-network auxiliary evolution model for anisotropic
finite-strain inelasticity. The auxiliary model is used to stabilize training of
the hidden inelastic state, while the evaluated constitutive model can use the
learned free energy and dissipation potential in an explicit exponential-map
integrator.

## Key results of the paper

- The paper reports isotropic stress-prediction losses on the order of `1e-6`.
- The released isotropic normalization stress is `1406.429 MPa`.
- Structural Cook's membrane displacement errors are reported below `0.012 mm`

## Run it

```bash
pip install sciworld
sw research 2510.04187 --mode innovate --agent claude-code
sw evaluate 2510.04187
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

