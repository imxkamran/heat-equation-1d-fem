import numpy as np
import project

def test_create_mesh_1d_returns_uniform_mesh():
    h, nodes = project.create_mesh_1d(-1, 1, 4)
    assert h == 0.5
    np.testing.assert_allclose(nodes, [-1, -0.5, 0, 0.5, 1])

def test_element_matrices_1d():
    mass, stiffness = project.element_matrices_1d(0.5, 2)
    expected_mass = np.array([
        [1 / 6, 1 / 12],
        [1 / 12, 1 / 6],])
    expected_stiffness = np.array([
        [4, -4],
        [-4, 4],])
    np.testing.assert_allclose(mass, expected_mass)
    np.testing.assert_allclose(stiffness, expected_stiffness)

def test_assemble_matrices_1d():
    mass, stiffness = project.element_matrices_1d(0.5, 2)
    global_mass, global_stiffness = project.assemble_matrices_1d(2, mass, stiffness)
    expected_mass = np.array([
        [1 / 6, 1 / 12, 0],
        [1 / 12, 1 / 3, 1 / 12],
        [0, 1 / 12, 1 / 6],])
    expected_stiffness = np.array([
        [4, -4, 0],
        [-4, 8, -4],
        [0, -4, 4],])
    np.testing.assert_allclose(global_mass, expected_mass)
    np.testing.assert_allclose(global_stiffness, expected_stiffness)

def test_interior_matrices_1d_removes_boundary_rows_and_columns():
    mass = np.arange(16).reshape(4, 4)
    stiffness = mass + 10
    mass_interior, stiffness_interior = project.interior_matrices_1d(mass, stiffness)
    np.testing.assert_array_equal(mass_interior, mass[1:-1, 1:-1])
    np.testing.assert_array_equal(stiffness_interior, stiffness[1:-1, 1:-1])

def test_initial_conditions_evaluates_interior_nodes():
    nodes = np.linspace(0, 1, 5)
    initial_function = lambda x: np.sin(np.pi * x)
    values = project.initial_conditions(nodes, initial_function)
    np.testing.assert_allclose(values, [np.sqrt(0.5), 1, np.sqrt(0.5)])
