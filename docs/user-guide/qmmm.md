# QM/MM usage

xTBloom supports two external electrostatic inputs that can be used together:

1. explicit screened point charges, and
2. a caller-supplied atom-level periodic response operator $b + Aq$.

Both enter the SCC problem. They are not post-processing corrections.

## Real-world application

[LAMMPS-DPRc](https://github.com/jinzhezenggroup/lammps-dprc) is a
real-world application of this interface. It uses xTBloom as the batched
GFN2-xTB QM engine for QM/MM umbrella-sampling workloads and can optionally
apply a DPA4c
[DPRc](https://docs.deepmodeling.com/projects/deepmd/en/stable/model/dprc.html)
correction. LAMMPS-DPRc owns the LAMMPS-specific plugins, multi-window
batching, periodic electrostatics, and end-to-end workflow; xTBloom remains
the scientific engine behind its stable public C ABI.

## Explicit point charges

For each point charge provide a position, charge value, and positive screening
parameter `gamma`. Both models include the potential in every SCC iteration and
return analytic forces on QM atoms and point charges. The screening is
model-specific: GFN2 combines each shell hardness with the point-site gamma,
while GFN1 combines the GFN1 shell harmonic hardness with the point-site
hardness. Do not reuse one model's hardness table for the other.

The caller remains responsible for:

- point-charge/point-charge energy and forces;
- topology, exclusions, and classical force-field terms; and
- redistribution of virtual-site forces.

Coincident QM and point-charge positions are valid because the screened
interaction remains finite; their pair force is zero at exact coincidence.

## Periodic response

The optional fields define

```math
\begin{aligned}
\phi &= b + Aq, \\
E &= q^{\mathsf T}b + \frac{1}{2}q^{\mathsf T}Aq.
\end{aligned}
```

where $q$ is the vector of xTBloom atomic charges. $b$ has one value per atom,
and $A$ is a symmetric per-system matrix. A calling electrostatics program can
use these fields to couple xTBloom to a periodic environment without requiring
xTBloom itself to own lattice sums.

xTBloom holds $b$ and $A$ fixed while differentiating. It therefore excludes
$db/dR$ and $dA/dR$ from returned forces and sets
`XTBLOOM_RESULT_FORCES_EXCLUDE_EXTERNAL_OPERATOR_DERIVATIVES`. The caller must
add those operator derivatives to obtain the force for a coordinate-dependent
periodic model.

## What this does not mean

The response interface is not a lattice/PBC descriptor. For this interface,
the external program owns the Ewald sums, periodic neighbor lists, and periodic
multipole interactions used to construct the `b` and $A$ fields. Native
three-dimensional GFN2 periodic execution uses separate
[native cell descriptors](c-api.md#native-cell-descriptors-abi-v4).

See [theory and equations](../theory/qmmm.md) for the screened interaction,
energy, gradients, pinned xTB reference, and validation case.
