import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import factorized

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

def run_mms_forward_test(Nx, Ny, Nt, alpha=1.0, beta=0.5, T_amb=20.0, T0=20.0, tf=1.0):
    Lx, Ly = 1.0, 1.0
    dt = tf / Nt
    L, dx, dy, Nx_in, Ny_in = build_spatial_operators(Lx, Ly, Nx, Ny)
    M = Nx_in * Ny_in
    
    x = np.linspace(dx, Lx - dx, Nx_in)
    y = np.linspace(dy, Ly - dy, Ny_in)
    X, Y = np.meshgrid(x, y)
    
    omega = 2.0 * np.pi
    spatial_shape = np.sin(np.pi * X / Lx) * np.sin(np.pi * Y / Ly)
    
    # Excess temperature u(x,y,t) = T(x,y,t) - T0 satisfies u = 0 on boundary
    def u_exact(t):
        return spatial_shape * np.cos(omega * t)
    
    def T_exact(t):
        return T0 + u_exact(t)
    
    lap_factor = -((np.pi / Lx)**2 + (np.pi / Ly)**2)
    def laplacian_u_exact(t):
        return lap_factor * spatial_shape * np.cos(omega * t)
    
    def du_dt_exact(t):
        return -omega * spatial_shape * np.sin(omega * t)
    
    gamma_const = 1.0
    
    # Source term for excess state u
    def S_mms(t):
        return du_dt_exact(t) - alpha * laplacian_u_exact(t) + beta * gamma_const * (u_exact(t) + T0 - T_amb)

    # Initialize numerical state with exact initial excess temperature
    u_num = u_exact(0.0).flatten()
    
    I = eye(M)
    A = (1.0 + 0.5 * dt * beta * gamma_const) * I - 0.5 * alpha * dt * L
    B = (1.0 - 0.5 * dt * beta * gamma_const) * I + 0.5 * alpha * dt * L
    
    solve_A = factorized(A)
    
    for n in range(Nt):
        t_n = n * dt
        t_np1 = (n + 1) * dt
        
        # Crank-Nicolson trapezoidal source averaging
        S_mid = 0.5 * (S_mms(t_n) + S_mms(t_np1))
        f_mms = dt * S_mid.flatten()
        
        rhs = B.dot(u_num) + f_mms
        u_num = solve_A(rhs)
    
    # Recover total state T = T0 + u
    T_num = T0 + u_num
    T_exact_tf = T_exact(tf).flatten()
    l2_error = np.sqrt(dx * dy * np.sum((T_num - T_exact_tf)**2))
    
    return l2_error

if __name__ == "__main__":
    grids = [(16, 16, 20), (32, 32, 40), (64, 64, 80), (128, 128, 160)]
    errors = []
    
    for Nx, Ny, Nt in grids:
        err = run_mms_forward_test(Nx, Ny, Nt)
        errors.append(err)
        print(f"Grid: {Nx:3d}x{Ny:3d}, Nt: {Nt:3d} | L2-Error: {err:.6e}")
        
    print("\nEmpirical Orders of Convergence (EOC):")
    for i in range(1, len(errors)):
        eoc = np.log(errors[i-1] / errors[i]) / np.log(2.0)
        print(f"Refinement {i}: EOC = {eoc:.2f}")
