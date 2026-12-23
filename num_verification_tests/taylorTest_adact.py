import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import factorized

# =============================================================================
# 1. GRID OPERATOR SETUP
# =============================================================================
def build_spatial_operators(Lx, Ly, Nx, Ny):
    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)
    Nx_in, Ny_in = Nx - 2, Ny - 2
    
    diags_x = [np.ones(Nx_in-1), -2*np.ones(Nx_in), np.ones(Nx_in-1)]
    Lx_1d = diags(diags_x, [-1, 0, 1]) / (dx**2)
    
    diags_y = [np.ones(Ny_in-1), -2*np.ones(Ny_in), np.ones(Ny_in-1)]
    Ly_1d = diags(diags_y, [-1, 0, 1]) / (dy**2)
    
    Ix, Iy = eye(Nx_in), eye(Ny_in)
    L = kron(Iy, Lx_1d) + kron(Ly_1d, Ix)
    
    return L.tocsc(), dx, dy, Nx_in, Ny_in

# =============================================================================
# 2. DISCRETE COST FUNCTIONAL EVALUATION
# =============================================================================
def compute_J(u, Nt=20, Lx=1.0, Ly=1.0, Nx=16, Ny=16, tf=1.0,
              alpha=1.0, beta=0.5, T_amb=20.0, T0=20.0,
              w1=1e-3, w2=1e-3, w3=1.0, P_target=50.0):
    dt = tf / Nt
    L, dx, dy, Nx_in, Ny_in = build_spatial_operators(Lx, Ly, Nx, Ny)
    M = Nx_in * Ny_in
    
    x = np.linspace(dx, Lx - dx, Nx_in)
    y = np.linspace(dy, Ly - dy, Ny_in)
    X, Y = np.meshgrid(x, y)
    
    core_mask = (X >= 0.25) & (X <= 0.75) & (Y >= 0.25) & (Y <= 0.75)
    chi_c = core_mask.flatten().astype(float)
    
    Pc = u[:Nt]
    gamma = u[Nt:]
    
    u_state = np.zeros(M)
    J = 0.0
    I = eye(M)
    
    for n in range(Nt):
        A = (1.0 + 0.5 * dt * beta * gamma[n]) * I - 0.5 * alpha * dt * L
        B = (1.0 - 0.5 * dt * beta * gamma[n]) * I + 0.5 * alpha * dt * L
        
        solve_A = factorized(A.tocsc())
        rhs = B.dot(u_state) + dt * Pc[n] * chi_c
        u_next = solve_A(rhs)
        
        u_mid = 0.5 * (u_state + u_next)
        
        J += dt * w1 * (Pc[n] - P_target)**2
        J += dt * w2 * (gamma[n])**2
        J += dt * w3 * dx * dy * np.sum(u_mid**2)
        
        u_state = u_next
        
    return J

# =============================================================================
# 3. EXACT DISCRETE ADJOINT GRADIENT SOLVER
# =============================================================================
def compute_exact_adjoint_gradient(u, Nt=20, Lx=1.0, Ly=1.0, Nx=16, Ny=16, tf=1.0,
                                   alpha=1.0, beta=0.5, T_amb=20.0, T0=20.0,
                                   w1=1e-3, w2=1e-3, w3=1.0, P_target=50.0):
    dt = tf / Nt
    L, dx, dy, Nx_in, Ny_in = build_spatial_operators(Lx, Ly, Nx, Ny)
    M = Nx_in * Ny_in
    
    x = np.linspace(dx, Lx - dx, Nx_in)
    y = np.linspace(dy, Ly - dy, Ny_in)
    X, Y = np.meshgrid(x, y)
    
    core_mask = (X >= 0.25) & (X <= 0.75) & (Y >= 0.25) & (Y <= 0.75)
    chi_c = core_mask.flatten().astype(float)
    
    Pc = u[:Nt]
    gamma = u[Nt:]
    
    # Forward Pass
    u_traj = np.zeros((Nt + 1, M))
    I = eye(M)
    
    for n in range(Nt):
        A = (1.0 + 0.5 * dt * beta * gamma[n]) * I - 0.5 * alpha * dt * L
        B = (1.0 - 0.5 * dt * beta * gamma[n]) * I + 0.5 * alpha * dt * L
        
        solve_A = factorized(A.tocsc())
        rhs = B.dot(u_traj[n]) + dt * Pc[n] * chi_c
        u_traj[n+1] = solve_A(rhs)
        
    # Backward Adjoint Pass
    adj_lambda = np.zeros((Nt + 1, M))
    
    for k in range(Nt, 0, -1):
        n = k - 1
        A = (1.0 + 0.5 * dt * beta * gamma[n]) * I - 0.5 * alpha * dt * L
        
        if k == Nt:
            rhs_adj = dt * w3 * dx * dy * 0.5 * (u_traj[Nt-1] + u_traj[Nt])
        else:
            B_k = (1.0 - 0.5 * dt * beta * gamma[k]) * I + 0.5 * alpha * dt * L
            dJ_duk = dt * w3 * dx * dy * 0.5 * (u_traj[k-1] + 2.0 * u_traj[k] + u_traj[k+1])
            rhs_adj = B_k.T.dot(adj_lambda[k+1]) + dJ_duk
            
        solve_A_T = factorized(A.T.tocsc())
        adj_lambda[k] = solve_A_T(rhs_adj)
        
    # Discrete Gradient Assembly
    grad_Pc = np.zeros(Nt)
    grad_gamma = np.zeros(Nt)
    
    for n in range(Nt):
        # 1. Power control gradient: + dt * (lambda_{n+1} . chi_c)
        grad_Pc[n] = 2.0 * dt * w1 * (Pc[n] - P_target) + dt * np.dot(adj_lambda[n+1], chi_c)
        
        # 2. Cooling control gradient: - 0.5 * dt * beta * lambda_{n+1}^T (u_n + u_{n+1})
        u_sum = u_traj[n] + u_traj[n+1]
        grad_gamma[n] = 2.0 * dt * w2 * gamma[n] - (0.5 * dt * beta) * np.dot(adj_lambda[n+1], u_sum)
        
    return np.concatenate([grad_Pc, grad_gamma])

# =============================================================================
# 4. TAYLOR TEST EXECUTION
# =============================================================================
if __name__ == "__main__":
    Nt = 20
    Pc_init = 40.0 * np.ones(Nt)
    gamma_init = 1.0 * np.ones(Nt)
    u0 = np.concatenate([Pc_init, gamma_init])
    
    J0 = compute_J(u0, Nt=Nt)
    gradJ0 = compute_exact_adjoint_gradient(u0, Nt=Nt)
    
    np.random.seed(42)
    d = np.random.randn(len(u0))
    d /= np.linalg.norm(d)
    
    directional_derivative = np.dot(gradJ0, d)
    
    print("=== Directional Derivative Taylor Test ===")
    print(f"{'eps':>10} | {'Finite Diff':>15} | {'Taylor Ratio Phi':>18} | {'|Phi - 1.0|':>15}")
    print("-" * 65)
    
    perturbations = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    
    for eps in perturbations:
        u_pert = u0 + eps * d
        J_pert = compute_J(u_pert, Nt=Nt)
        
        finite_diff = (J_pert - J0) / eps
        phi = finite_diff / directional_derivative
        error = np.abs(phi - 1.0)
        
        print(f"{eps:10.1e} | {finite_diff:15.6f} | {phi:18.8f} | {error:15.4e}")
