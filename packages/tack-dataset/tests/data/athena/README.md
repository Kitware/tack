# Athena++ output

`blast_2d.athdf` is the second output of [Athena++](https://github.com/PrincetonUniversity/athena)
(master `5756e637`, 2026) for its MHD blast-wave problem in 2D, refined adaptively. It was run
here, for `test_athena_io.py`: configured with `python configure.py --prob blast -b -hdf5` and
run with this input.

```
<job>
problem_id = blast_2d

<output1>
file_type  = hdf5
variable   = prim
dt = 0.05

<time>
cfl_number = 0.3
nlim       = -1
tlim = 0.05
integrator = vl2
xorder     = 2
ncycle_out = 0

<mesh>
nx1 = 16
x1min = -1.0
x1max = 1.0

ix1_bc = periodic
ox1_bc = periodic
nx2 = 16
x2min = -1.0
x2max = 1.0
ix2_bc = periodic
ox2_bc = periodic
nx3 = 1
x3min = -1.0
x3max = 1.0
ix3_bc = periodic
ox3_bc = periodic
refinement = adaptive
numlevel = 3
derefine_count = 5

<meshblock>
nx1 = 8
nx2 = 8
nx3 = 1

<hydro>
gamma = 1.666666666667

<problem>
compute_error = false
pamb = 0.1
prat = 100.
radius = 0.2
damb = 1.0
drat = 1.0
ramp = 0.05
b0 = 1.0
angle = 45
thr = 0.3
```
