# The base person

`person.npz` is the modelled human every character is morphed from (`body.base` in
`../humanoid.yaml`, `src/geogen/generators/basebody.py`): a mesh, 223 morph targets (body types,
ancestry, features, expressions) and its skin weights.

It is packed by `tools/make_base_body.py` from the MakeHuman base mesh, targets and default rig
weights (https://github.com/makehumancommunity/makehuman, commit a8bc2d54), which the MakeHuman
team released under **CC0 1.0** (that repository's LICENSE.md, section C). No MakeHuman code
(AGPL) is used or included.
