# 1D Heat Equation FEM Simulator

#### Video Demo: https://www.youtube.com/watch?v=JHvokTmKt2k

## What this project does

This is a command-line program that solves the one-dimensional heat equation on an interval you choose. You enter the equation data, and it gives you the temperature at every mesh node over time. I built it to see how the finite element method turns a differential equation into a linear system a computer can solve.

The problem is

$$
u_t(x,t) - \kappa\, u_{xx}(x,t) = f(x,t), \qquad x_a < x < x_b,
$$

with Dirichlet conditions $u(x_a,t)=g_L(t)$, $u(x_b,t)=g_R(t)$, and initial temperature $u(x,0)=u_0(x)$.

The source, boundary values, initial condition and exact solution are typed as math expressions, such as `sin(pi*x)`, `t` or `1 + x + x**2`. The program checks that each expression only uses the variables allowed for that input.

## How the solver works

The interval is split into equal pieces with linear finite elements. The program builds the mass and stiffness matrices for each element, assembles them into global matrices, and applies the boundary values so only the interior nodes remain. Time stepping uses backward Euler. You choose the number of elements, the final time and the time step, and the step must divide the final time into a whole number of steps.

The output is the temperature at every node, boundaries included, for every time level. Boundary values may change with time, and the source can be zero or depend on `x` and `t`.

## Checking the results

If you give an exact solution, the program reports the maximum nodal error, the relative maximum error, and an approximate $L^2$ error computed with two-point Gaussian quadrature. It can also run spatial and temporal convergence studies and print the observed rates.

Optional plots show the initial temperature, snapshots at chosen times, exact versus numerical solutions, the nodal error, the convergence results, and a discrete energy of the interior solution.

## How to run it

```bash
python -m pip install numpy sympy matplotlib pytest
python project.py
```

Enter expressions in Python style, like `exp(-k*pi**2*t)*sin(pi*x)`. When asked about error checks or plots, answer `y` or `n`.

## Files

- `project.py`: inputs, assembly, time stepping, errors, convergence studies and plots.
- `test_project.py`: tests for at least five custom functions. Run them with `pytest`.
- `requirements.txt`: the third-party packages used.

## Future work

Next, I could add a convection term to extend the model to a convection-diffusion equation.

Other ideas include non-uniform meshes, Neumann and Robin boundary conditions, higher-order elements and two dimensions.

## Limits

The mesh is uniform, the elements are linear, and the problem is one-dimensional. The program is for studying this model, not for general multidimensional heat transfer.
