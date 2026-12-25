import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

def main():
    #Program will ask input values first and will solve PDE by FEM and Backward method.
    print("This is 1D Heat Equation form:\nuₜ(x,t) - κuₓₓ(x,t) = f(x,t), x_a < x < x_b, k>0\nu(x_a,t)=g_L and u(x_b, t)=g_R\nu(x,0) = u_0")
    source_function, x_start, x_end, k, g_l, g_r, u_0, source_expression, source_function_input, left_boundary, right_boundary, initial_function = user_inputs()

    #source_function or source_function_input is actually f(x,t)
    #Spatial Domain is x_start < x < x_end
    #g_l or left_boundary and g_r or right_boundary is dirchlet condition
    #initial_function is actually u_0
    #k is thermal diffusivity value
    N, T, dt, num_steps = required_data_for_simulation()
    #print(f"\nAccording to your data, the number of steps are {num_steps}")

    #N is number of elements
    #T is simulation time
    #dt is time step
    #num_steps is actually total number of steps
    h , nodes = create_mesh_1d(x_start, x_end, N)
    #h mesh spacing
    #nodes is spatial points
    #print(f"\nMesh Creation:\nMesh spacing is {h}\nspatial points = {nodes}")

    #Generating local_mass and local_stiffness matrices
    local_mass , local_stiffness = element_matrices_1d(h, k)
    #print(f"\nLocal Mass Matrics:\n{local_mass}\n\nLocal Stiffness Matrics:\n{local_stiffness}")
    #Generating global mass and stiffness matrices

    global_mass_matrics, global_stiffness_matrics = assemble_matrices_1d(N, local_mass, local_stiffness)
    #print(f"\nGlobal Mass Matrics:\n{global_mass_matrics}\n\nGlobal Stiffness Matrics:\n{global_stiffness_matrics}")

    #Generating mass and stiffness interior matrices that means removing U_0 and U_N
    mass_interior , stiffness_interior = interior_matrices_1d(global_mass_matrics, global_stiffness_matrics)
    #print(f"\nInterior Mass Matrics:\n{mass_interior}\n\nInterior Stiffness matrics:\n{stiffness_interior}")

    #Generating initial condition on interior nodes
    u_initial = initial_conditions(nodes, u_0)
    #print(f"Initial Condition on interior Points:\n {u_initial}")

    #solve_heat_1d(m_i, k_i, u_initial, d_t, no_steps, n_elements):
    U = solve_heat_1d(mass_interior, stiffness_interior, u_initial, dt, num_steps, N, g_l, g_r, source_expression,nodes,h, k)
    print(f"Solution at T={T}:\n{U[-1]}")


    #Convergence Test
    while True:
        check_error = input("\nDo you want to check Error? (y/n): ").strip().lower()
        if check_error in ("y", "n"):
            break
        print("Please enter Y for Yes or N for No")
    if check_error == "y":
        u_exact_solution_function = exact_solution_input()
        u_exact_solution = u_exact_solution_function(nodes[1:-1], T, k)
        abs_max_per_error(u_exact_solution, U)
        L2_error = L_2_Error(U, T, nodes, h, u_exact_solution_function, k)
        print(f"L2 Error: {L2_error}")
        N_values, h_values, spatial_dt_values, spatial_errors, spatial_rates = spatial_convergence(x_start, x_end, k, g_l, g_r, u_0, source_expression, T, u_exact_solution_function)
        temporal_dt_values, temporal_errors, temporal_rates = temporal_convergence(x_start, x_end, k, g_l, g_r, u_0, source_expression, T, u_exact_solution_function)


    #Plotting
    while True:
        check_visualization = input("\nDo you want to check Visualization? (y/n): ").strip().lower()
        if check_visualization in ("y", "n"):
            break
        print("Please enter Y for Yes or N for No")
    if check_visualization == "y":
        initial_condition_plot(nodes, u_0)
        intermediate_plot(nodes, U, dt)
        energy_plot(U, mass_interior, dt)
        if check_error == "y":
            exact_vs_fem_graph(k, T, nodes, U, u_exact_solution_function)
            absolute_error_plot(k, T, nodes, U, u_exact_solution_function)
            spatial_convergence_plot(h_values, spatial_errors)
            temporal_convergence_plot(temporal_dt_values, temporal_errors)
        else:
            print("Exact-solution and convergence plots need error analysis.")

#User Input Model
def user_inputs():

    #Making x and t as Variable
    x , t = sp.symbols("x t")
    #Asking Source function
    while True:
        source_function_input = input("Enter f(x,t) = ")
        try:
            source_expression = sp.sympify(source_function_input)
            if source_expression.free_symbols <= {x,t}:
                source_function = sp.lambdify((x,t), source_expression, "numpy")
                break
            else:
                print("Only constant or x and t variable expression allowed")
        except (sp.SympifyError, SyntaxError, ValueError, TypeError):
            print("\nPlease enter valid Mathematical expression\n")
    #Asking Spatial Domain
    while True:
        try:
            x_start = float(input("Enter x_a = "))
            x_end = float(input("Enter x_b = "))
            if x_start < x_end:
                break
            print("x_a must be less than x_b")
        except ValueError:
            print("Please enter real numbers")
    #Asking kappa as k
    while True:
        try:
            k = float(input("Enter Kappa, κ = "))
            if k>0:
                break
            print("Kappa (k) must be greater than 0")
        except ValueError:
            print("Enter Valid Kappa (k)")
    #Asking Boundary Conditions
    ##Left Boundary
    while True:
        left_boundary = input(f"u({x_start},t) = ")
        try:
            left_boundary_expression = sp.sympify(left_boundary)
            if left_boundary_expression.free_symbols <= {t}:
                g_l = sp.lambdify(t , left_boundary_expression, "numpy")
                break
            print("Only constant or t variable expression allowed")
        except (sp.SympifyError, SyntaxError, ValueError, TypeError):
            print("Please enter valid Mathematical expression")
    ##Right Boundary
    while True:
        right_boundary = input(f"u({x_end},t) = ")
        try:
            right_boundary_expression = sp.sympify(right_boundary)
            if right_boundary_expression.free_symbols <= {t}:
                g_r = sp.lambdify(t , right_boundary_expression, "numpy")
                break
            print("Only constant or t variable expression allowed")
        except (sp.SympifyError, SyntaxError, ValueError, TypeError):
            print("Please enter valid Mathematical expression")

    #Asking Initial Condition
    while True:
        initial_function = input("Initial function u_0 = ")
        try:
            initial_function_expression = sp.sympify(initial_function)
            if initial_function_expression.free_symbols <= {x}:
                u_0 = sp.lambdify( x, initial_function_expression, "numpy")
                break
            print("Only constant or x variable expression allowed")
        except (sp.SympifyError, SyntaxError, ValueError, TypeError):
            print("Please enter valid u_0")

    #Check compatibility at t = 0
    initial_left = u_0(x_start)
    initial_right = u_0(x_end)
    boundary_left_at_zero = g_l(0)
    boundary_right_at_zero = g_r(0)

    if not np.isclose(initial_left, boundary_left_at_zero, rtol=1e-8, atol=1e-10):
        print("Warning: u_0(x_a) does not match the left boundary condition at t = 0.")

    if not np.isclose(initial_right, boundary_right_at_zero, rtol=1e-8, atol=1e-10):
        print("Warning: u_0(x_b) does not match the right boundary condition at t = 0.")


    print(f"\nLet's Solve this Model:\nuₜ(x,t) - κuₓₓ(x,t) = {source_function_input}\n{x_start} < x < {x_end}, κ = {k}\nu({x_start},t) = {left_boundary} and u({x_end},t) = {right_boundary}\nu(x,0) = {initial_function}")
    return source_function, x_start, x_end, k, g_l, g_r, u_0, source_expression, source_function_input, left_boundary, right_boundary, initial_function
#Date needed for simulation
def required_data_for_simulation():
    #This is the number of elements that user want.
    print("\nLet's solve the PDE, We want to collect following --> number of elements, simulation time, and time steps")
    while True:
        try:
            N = int(input("Enter the number of elements, N = "))
            if N >= 2:
                break
            print("Number of elements must be greater than or equal to 2")
        except ValueError:
            print("Please enter Integers")
    while True:
        try:
            T = float(input("Enter the simulation time: "))
            if T > 0:
                break
            print("Simulation time must be greater than 0")
        except ValueError:
            print("Please enter valid time")

    while True:
        try:
            dt = float(input("Enter the time step, dt = "))
            ratio = T / dt if dt > 0 else 0
            if not np.isfinite(ratio):
                print("Please enter a larger time step.")
                continue
            steps = round(ratio)
            if (0 < dt <= T and steps >= 1 and np.isclose(ratio, steps, rtol=1e-9, atol=1e-9)):
                num_steps = int(steps)
                dt = T / num_steps
                break
            print("Choose a positive dt such that T/dt is a whole number.")
        except ValueError:
            print("Please enter a valid time step.")
    return N, T, dt, num_steps
#Creating mesh for 1D
def create_mesh_1d(x_a, x_b, n):
    h = (x_b - x_a)/n
    nodes = np.linspace(x_a , x_b , n+1)
    return h , nodes
#Local Mass and Stiffness
def element_matrices_1d(h,k):
    m_1 = np.array([[2 , 1],
                    [1, 2]])
    m_2 = np.array([[1, -1],
                    [-1, 1]])
    local_mass = (h/6) * m_1
    local_stiffness = (k/h) * m_2
    return local_mass , local_stiffness
#Global Matrics Assembling
def assemble_matrices_1d(n, mass_matrics, stiffness_matrics):
    global_mass_matrics = np.zeros((n+1,n+1))
    global_stiffness_matrics = np.zeros((n+1,n+1))
    for i in range(n):
        #Global Mass Matrics
        global_mass_matrics[i,i] += mass_matrics[0,0]
        global_mass_matrics[i,i+1] += mass_matrics[0,1]
        global_mass_matrics[i+1,i] += mass_matrics[1,0]
        global_mass_matrics[i+1,i+1] += mass_matrics[1,1]
        #Global Stiffness Matrics
        global_stiffness_matrics[i,i] += stiffness_matrics[0,0]
        global_stiffness_matrics[i,i+1] += stiffness_matrics[0,1]
        global_stiffness_matrics[i+1,i] += stiffness_matrics[1,0]
        global_stiffness_matrics[i+1,i+1] += stiffness_matrics[1,1]
    return global_mass_matrics , global_stiffness_matrics
#Excluding Dirchlet Boundary entries
def interior_matrices_1d(m_1, m_2):
    mass_interior = m_1[1:-1, 1:-1]
    stiffness_interior = m_2[1:-1, 1:-1]
    return mass_interior , stiffness_interior
#initial condition put here
def initial_conditions(node, initial_function):
    interior_nodes = node[1:-1]
    #Initial Conditions
    u_initial = initial_function(interior_nodes)
    if np.isscalar(u_initial):
        u_initial = np.full(len(interior_nodes), u_initial)
    return u_initial
#m_i mass interior matrics, k_i stiffness interior matrics, and u_initial is initial value matrics, d_t change in time, no_steps number of steps, n_elements is number of elements
def solve_heat_1d(m_i, k_i, u_initial, d_t, no_steps, n_elements, left_bc, right_bc, source_expr, node, h, kappa):
    # Store all nodes, including boundary nodes
    all_u = np.zeros((no_steps + 1, n_elements + 1))
    all_u[0, 1:-1] = u_initial
    all_u[0, 0] = left_bc(0)
    all_u[0, -1] = right_bc(0)
    global_load = np.zeros(n_elements + 1, dtype=object)
    x, t = sp.symbols("x t")
    for i in range(n_elements):
        x_i = node[i]
        x_i_1 = node[i + 1]
        N_i = (x_i_1 - x) / h
        N_i_1 = (x - x_i) / h
        f_i = sp.integrate(source_expr * N_i, (x, x_i, x_i_1))
        f_i_1 = sp.integrate(source_expr * N_i_1, (x, x_i, x_i_1))
        global_load[i] += f_i
        global_load[i + 1] += f_i_1
    interior_load = global_load[1:-1]
    for n in range(1, no_steps + 1):
        time_next = n * d_t
        time_current = (n - 1) * d_t
        boundary_stiffness = np.zeros(n_elements - 1)
        boundary_mass = np.zeros(n_elements - 1)
        load_numeric = np.array([float(expr.subs(t, time_next)) for expr in interior_load])
        left_bc_value = left_bc(time_next)
        right_bc_value = right_bc(time_next)
        boundary_stiffness[0] += (kappa / h) * left_bc_value
        boundary_stiffness[-1] += (kappa / h) * right_bc_value
        left_current = left_bc(time_current)
        right_current = right_bc(time_current)
        boundary_mass[0] += (h / 6) * (left_current - left_bc_value)
        boundary_mass[-1] += (h / 6) * (right_current - right_bc_value)
        tem_A = m_i + d_t * k_i
        if not np.all(np.isfinite(m_i)) or not np.all(np.isfinite(u_initial)):
            raise FloatingPointError("Mass matrix or initial values contain NaN/inf.")
        mass_term = np.sum(m_i * u_initial[np.newaxis, :], axis=1)
        tem_b = (mass_term + d_t * load_numeric + d_t * boundary_stiffness + boundary_mass)
        u_s = np.linalg.solve(tem_A, tem_b)
        all_u[n, 1:-1] = u_s
        all_u[n, 0] = left_bc_value
        all_u[n, -1] = right_bc_value
        u_initial = u_s
    return all_u
#Exact Solution input for checking error
def exact_solution_input():
    while True:
        u_exact_input = input("Enter the Exact Solution u(x,t) = ").strip()
        x , t, k_sym = sp.symbols("x t k")
        try:
            u_exact_expression = sp.sympify(u_exact_input)
            if u_exact_expression.free_symbols <= {x,t,k_sym}:
                u_exact = sp.lambdify((x,t, k_sym), u_exact_expression, "numpy")
                break
            print("Only x, t variable and k (kappa) expression allowed")
        except (sp.SympifyError, SyntaxError, ValueError, TypeError):
            print("Please enter valid Mathematical expression")
    return u_exact
#Convergence Checking
def abs_max_per_error(u_exact, U):
    u_numerical = U[-1, 1:-1]
    print("Numerical max:", np.max(np.abs(u_numerical)))
    print("Exact max:", np.max(np.abs(u_exact)))
    error_vector = np.abs(u_exact - u_numerical)
    max_error = np.max(error_vector)
    print(f"Absolute Error: {error_vector}")
    print(f"Maximum Error: {max_error}")
    max_exact = np.max(np.abs(u_exact))
    if max_exact > 0:
        relative_error = max_error / max_exact * 100
        print(f"Relative maximum error: {relative_error:.2f}%")

    return max_error
#L_2 Error Analysis
def L_2_Error(U, T, nodes, h, u_exact, kappa):
    gauss_points = [-1 / np.sqrt(3), 1 / np.sqrt(3)]
    gauss_weights = [1, 1]
    total_error = 0.0
    for i in range(len(nodes) - 1):
        x_i = nodes[i]
        x_i_1 = nodes[i + 1]
        h_element = x_i_1 - x_i
        U_i = U[-1, i]
        U_i_1 = U[-1, i + 1]
        element_error = 0.0
        for xi, weight in zip(gauss_points, gauss_weights):
            x_q = (x_i + x_i_1) / 2 + (h_element / 2) * xi
            N_i = (x_i_1 - x_q) / h_element
            N_i_1 = (x_q - x_i) / h_element
            u_h_q = U_i * N_i + U_i_1 * N_i_1
            u_exact_q = float(u_exact(x_q, T, kappa))
            element_error += weight * (u_exact_q - u_h_q) ** 2
        total_error += element_error * h_element / 2
    return np.sqrt(total_error)
#Checking Spatial Convergences
def spatial_convergence(x_start, x_end, k, g_l, g_r, u_0, source_expression, T, u_exact):
    N_values = [10, 20, 40, 80]
    h_values = []
    dt_values = []
    errors = []
    for N in N_values:
        h, nodes = create_mesh_1d(x_start, x_end, N)
        num_steps = max(1, int(np.ceil(T / h**2)))
        dt = T / num_steps
        local_mass, local_stiffness = element_matrices_1d(h, k)
        global_mass, global_stiffness = assemble_matrices_1d(N, local_mass, local_stiffness)
        mass_interior, stiffness_interior = interior_matrices_1d(global_mass, global_stiffness)
        u_initial = initial_conditions(nodes, u_0)
        U = solve_heat_1d(mass_interior, stiffness_interior, u_initial, dt, num_steps, N, g_l, g_r, source_expression, nodes, h, k)
        errors.append(L_2_Error(U, T, nodes, h, u_exact, k))
        h_values.append(h)
        dt_values.append(dt)
    rates = [None]
    for i in range(1, len(errors)):
        rate = np.log(errors[i - 1] / errors[i]) / np.log(h_values[i - 1] / h_values[i])
        rates.append(rate)
    print("\nSpatial Convergence Results")
    print(f"{'N':<8}{'h':<15}{'dt':<15}{'L2 Error':<20}{'Rate':<12}")
    print("-" * 70)
    for i, N in enumerate(N_values):
        rate_text = "-" if rates[i] is None else f"{rates[i]:.5f}"
        print(
            f"{N:<8}{h_values[i]:<15.8f}{dt_values[i]:<15.8f}"
            f"{errors[i]:<20.10e}{rate_text:<12}"
        )
    return N_values, h_values, dt_values, errors, rates
#Checking Temporal Convergence
def temporal_convergence(x_start, x_end, k, g_l, g_r, u_0, source_expression, T, u_exact):
    N = 80
    step_counts = [5, 10, 20, 40]
    h, nodes = create_mesh_1d(x_start, x_end, N)
    local_mass, local_stiffness = element_matrices_1d(h, k)
    global_mass, global_stiffness = assemble_matrices_1d(N, local_mass, local_stiffness)
    mass_interior, stiffness_interior = interior_matrices_1d(global_mass, global_stiffness)
    dt_values = []
    errors = []
    for num_steps in step_counts:
        dt = T / num_steps
        u_initial = initial_conditions(nodes, u_0)
        U = solve_heat_1d(mass_interior, stiffness_interior, u_initial, dt, num_steps, N, g_l, g_r, source_expression, nodes, h, k)
        dt_values.append(dt)
        errors.append(L_2_Error(U, T, nodes, h, u_exact, k))
    rates = [None]
    for i in range(1, len(errors)):
        rate = np.log(errors[i - 1] / errors[i]) / np.log(dt_values[i - 1] / dt_values[i])
        rates.append(rate)
    print("\nTemporal Convergence Results")
    print(f"{'dt':<15}{'L2 Error':<20}{'Rate':<12}")
    print("-" * 47)
    for i, dt in enumerate(dt_values):
        rate_text = "-" if rates[i] is None else f"{rates[i]:.5f}"
        print(f"{dt:<15.8f}{errors[i]:<20.10e}{rate_text:<12}")
    return dt_values, errors, rates
#Plotting...
def initial_condition_plot(nodes, initial_function):
    values = np.asarray(initial_function(nodes), dtype=float)
    if values.ndim == 0:
        values = np.full(nodes.shape, float(values))
    plt.plot(nodes, values)
    plt.xlabel("Position x")
    plt.ylabel("Temperature u(x,0)")
    plt.title("Initial Temperature Distribution")
    plt.grid()
    plt.show()
def intermediate_plot(nodes, U, dt):
    no_steps = len(U) - 1
    selected_steps = np.unique(np.linspace(0, no_steps, 5, dtype=int))
    for n in selected_steps:
        plt.plot(nodes, U[n], label=f"t = {n * dt:.4f}")
    plt.xlabel("Position x")
    plt.ylabel("Temperature u(x,t)")
    plt.title("Temperature Over Time")
    plt.grid()
    plt.legend()
    plt.show()
def exact_vs_fem_graph(kappa, T, nodes, U, u_exact):
    exact_values = np.asarray(u_exact(nodes, T, kappa), dtype=float)
    if exact_values.ndim == 0:
        exact_values = np.full(nodes.shape, float(exact_values))
    plt.plot(nodes, exact_values, label=f"Exact Solution at T={T}")
    plt.plot(nodes, U[-1], label=f"FEM Solution at T={T}")
    plt.xlabel("Position x")
    plt.ylabel("Temperature u(x,t)")
    plt.title(f"Exact vs FEM Solution at T={T}")
    plt.grid()
    plt.legend()
    plt.show()
def absolute_error_plot(kappa, T, nodes, U, u_exact):
    exact_values = np.asarray(u_exact(nodes, T, kappa), dtype=float)
    if exact_values.ndim == 0:
        exact_values = np.full(nodes.shape, float(exact_values))
    error = np.abs(exact_values - U[-1])
    plt.plot(nodes, error)
    plt.xlabel("Position x")
    plt.ylabel("Absolute Error")
    plt.title(f"Absolute Error at T={T}")
    plt.grid()
    plt.show()
def spatial_convergence_plot(h_values, errors):
    plt.loglog(h_values, errors, marker="o")
    plt.xlabel("Mesh Size h")
    plt.ylabel("L2 Error")
    plt.title("Spatial Convergence")
    plt.grid()
    plt.show()
def temporal_convergence_plot(dt_values, errors):
    plt.loglog(dt_values, errors, marker="o")
    plt.xlabel("Time Step dt")
    plt.ylabel("L2 Error")
    plt.title("Temporal Convergence")
    plt.grid()
    plt.show()
def energy_plot(U, mass_interior, dt):
    interior_values = U[:, 1:-1]
    energies = [0.5 * (u @ mass_interior @ u) for u in interior_values]
    times = np.arange(len(U)) * dt
    plt.plot(times, energies)
    plt.xlabel("Time t")
    plt.ylabel("Discrete Thermal Energy")
    plt.title("Interior Discrete Thermal Energy")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()
