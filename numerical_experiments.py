import os
import time
import concurrent.futures
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13
})

# =============================================================================
# 1. SPATIAL OPERATORS & MESH BUILDER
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
# 2. PHYSICAL ADACT SIMULATION & GRADIENT SOLVER
# =============================================================================
def run_simulation(u, w1, w2, w3, P_target_array,
                   Lx=0.01, Ly=0.01, Nx=16, Ny=16, Nt=50, tf=1.0,
                   alpha=1e-4, beta=0.1, T0=20.0,
                   return_components=False):
    
    dt = tf / Nt
    L, dx, dy, Nx_in, Ny_in = build_spatial_operators(Lx, Ly, Nx, Ny)
    M = Nx_in * Ny_in
    
    x = np.linspace(dx, Lx - dx, Nx_in)
    y = np.linspace(dy, Ly - dy, Ny_in)
    X, Y = np.meshgrid(x, y)
    
    N_cores = 4
    chi_cores = []
    dx_dy = dx * dy
    
    bounds = [
        (0.001, 0.0045, 0.001, 0.0045),
        (0.0055, 0.009, 0.001, 0.0045),
        (0.001, 0.0045, 0.0055, 0.009),
        (0.0055, 0.009, 0.0055, 0.009)
    ]
    
    for x1, x2, y1, y2 in bounds:
        mask = (X >= x1) & (X <= x2) & (Y >= y1) & (Y <= y2)
        chi_cores.append(mask.flatten().astype(float))
        
    Pc_traj = u[:N_cores * Nt].reshape((N_cores, Nt))
    gamma_traj = u[N_cores * Nt:]
    
    K_heat = 25.0 
    
    # --- Forward State Solve ---
    u_traj = np.zeros((Nt + 1, M))
    I = eye(M)
    
    J_perf, J_cool, J_therm = 0.0, 0.0, 0.0
    
    for n in range(Nt):
        A = (1.0 + 0.5 * dt * beta * gamma_traj[n]) * I - 0.5 * alpha * dt * L
        B = (1.0 - 0.5 * dt * beta * gamma_traj[n]) * I + 0.5 * alpha * dt * L
        
        f_n = np.zeros(M)
        for c in range(N_cores):
            f_n += (dt * K_heat) * Pc_traj[c, n] * chi_cores[c]
            
        solve_A = factorized(A.tocsc())
        u_traj[n+1] = solve_A(B.dot(u_traj[n]) + f_n)
        
        u_mid = 0.5 * (u_traj[n] + u_traj[n+1])
        
        J_perf += dt * w1 * np.sum((Pc_traj[:, n] - P_target_array[:, n])**2)
        J_cool += dt * w2 * (gamma_traj[n])**2
        J_therm += dt * w3 * dx_dy * np.sum(u_mid**2)

    J_total = J_perf + J_cool + J_therm
    
    if return_components:
        return J_total, J_perf, J_cool, J_therm, u_traj, Pc_traj, gamma_traj
        
    # --- Backward Adjoint Solve ---
    adj_lambda = np.zeros((Nt + 1, M))
    
    for k in range(Nt, 0, -1):
        n = k - 1
        A = (1.0 + 0.5 * dt * beta * gamma_traj[n]) * I - 0.5 * alpha * dt * L
        
        if k == Nt:
            rhs_adj = dt * w3 * dx_dy * 0.5 * (u_traj[Nt-1] + u_traj[Nt])
        else:
            B_k = (1.0 - 0.5 * dt * beta * gamma_traj[k]) * I + 0.5 * alpha * dt * L
            dJ_duk = dt * w3 * dx_dy * 0.5 * (u_traj[k-1] + 2.0 * u_traj[k] + u_traj[k+1])
            rhs_adj = B_k.T.dot(adj_lambda[k+1]) + dJ_duk
            
        solve_A_T = factorized(A.T.tocsc())
        adj_lambda[k] = solve_A_T(rhs_adj)
        
    # --- Discrete Gradient Assembly ---
    grad_Pc = np.zeros((N_cores, Nt))
    grad_gamma = np.zeros(Nt)
    
    for n in range(Nt):
        for c in range(N_cores):
            grad_Pc[c, n] = 2.0 * dt * w1 * (Pc_traj[c, n] - P_target_array[c, n]) + (dt * K_heat) * np.dot(adj_lambda[n+1], chi_cores[c])
            
        u_sum = u_traj[n] + u_traj[n+1]
        grad_gamma[n] = 2.0 * dt * w2 * gamma_traj[n] - (0.5 * dt * beta) * np.dot(adj_lambda[n+1], u_sum)
        
    grad_J = np.concatenate([grad_Pc.flatten(), grad_gamma])
    return J_total, grad_J

# =============================================================================
# 3. BENCHMARK A: OPTIMIZATION SOLVER
# =============================================================================
def run_benchmark_a(w1=1.0, w2=0.01, w3=0.005, Nt=50):
    print("Running Benchmark A: Asymmetric Thermal Workload...")
    N_cores = 4
    tf = 1.0
    time_grid = np.linspace(0, tf, Nt)
    
    P_target = np.zeros((N_cores, Nt))
    P_target[0, :] = 90.0
    P_target[3, :] = 90.0
    P_target[1, :] = 15.0
    P_target[2, :] = 15.0
    
    Pc_init = 40.0 * np.ones((N_cores, Nt))
    gamma_init = 1.0 * np.ones(Nt)
    u0 = np.concatenate([Pc_init.flatten(), gamma_init])
    
    bounds = [(10.0, 100.0)] * (N_cores * Nt) + [(0.1, 5.0)] * Nt
        
    def obj_func(u):
        return run_simulation(u, w1, w2, w3, P_target, Nt=Nt)
        
    start_time = time.time()
    res = minimize(obj_func, u0, method='L-BFGS-B', jac=True, bounds=bounds,
                   options={'maxiter': 50, 'disp': True})
    elapsed = time.time() - start_time
    
    print(f"L-BFGS Optimization Completed in {elapsed:.2f} seconds ({res.nit} iterations).")
    
    J_tot, J_p, J_c, J_t, u_traj, Pc_opt, gamma_opt = run_simulation(
        res.x, w1, w2, w3, P_target, Nt=Nt, return_components=True
    )
    
    peak_temps = 20.0 + np.max(u_traj, axis=1)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))  # Removed sharex=True
    
    ax1.plot(time_grid, Pc_opt[0, :], 'r-', linewidth=2.0, label='Core 1 Power $P_1(t)$')
    ax1.plot(time_grid, Pc_opt[1, :], 'b--', linewidth=1.8, label='Core 2 Power $P_2(t)$ (Idle)')
    ax1.plot(time_grid, Pc_opt[3, :], 'm-.', linewidth=1.8, label='Core 4 Power $P_4(t)$')
    ax1.set_xlabel('Time $t$ (seconds)')  # Added x-label since x-axes are no longer shared
    ax1.set_ylabel('Power $P_c(t)$ (W)')
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(time_grid, gamma_opt, 'k:', linewidth=2.2, label='Cooling Rate $\gamma(t)$')
    ax1_twin.set_ylabel('Cooling Rate $\gamma(t)$')
    ax1_twin.set_ylim(0, 6.0)
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', frameon=True)
    ax1.set_title('ADACT Optimal Control Allocations (Benchmark A)')
    
    ax2.plot(np.linspace(0, tf, Nt+1), peak_temps, 'g-', linewidth=2.0, label='Peak Die Temperature $T_{\max}(t)$')
    ax2.axhline(y=85.0, color='r', linestyle='--', linewidth=1.5, label='Throttling Threshold ($85^\circ\mathrm{C}$)')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Time $t$ (seconds)')
    ax2.set_ylabel('Temperature ($^\circ\mathrm{C}$)')
    ax2.set_ylim(15, 95)
    ax2.grid(True, which='both', linestyle=':', alpha=0.6)
    ax2.legend(loc='lower right', frameon=True)
    
    plt.tight_layout()
    plt.savefig('figures/benchmark_a_trajectories.pdf', dpi=300)
    plt.savefig('figures/benchmark_a_trajectories.png', dpi=300)
    print("Saved figure: figures/benchmark_a_trajectories.pdf")
    plt.close()

# =============================================================================
# 4. PARETO FRONT SWEEP & 3D MATPLOTLIB VISUALIZATION
# =============================================================================
def evaluate_single_weight(weight_tuple):
    w1_hat, w2_hat, w3_hat = weight_tuple
    Nt = 30
    N_cores = 4
    
    P_target = np.zeros((N_cores, Nt))
    P_target[0, :] = 80.0
    P_target[3, :] = 80.0
    P_target[1, :] = 20.0
    P_target[2, :] = 20.0
    
    u0 = np.concatenate([40.0 * np.ones(N_cores * Nt), 1.0 * np.ones(Nt)])
    bounds = [(10.0, 100.0)] * (N_cores * Nt) + [(0.1, 5.0)] * Nt
    
    w1 = w1_hat * 1.0
    w2 = w2_hat * 0.01
    w3 = w3_hat * 0.01
    
    def obj_func(u):
        return run_simulation(u, w1, w2, w3, P_target, Nt=Nt)
        
    res = minimize(obj_func, u0, method='L-BFGS-B', jac=True, bounds=bounds,
                   options={'maxiter': 30})
                   
    J_tot, J_p, J_c, J_t, u_traj, _, _ = run_simulation(
        res.x, w1, w2, w3, P_target, Nt=Nt, return_components=True
    )
    max_T = 20.0 + np.max(u_traj)
    return (w1_hat, w2_hat, w3_hat, J_p, J_c, J_t, max_T)

def run_pareto_analysis():
    print("Executing Parallel Pareto Frontier Sweep across Laptop CPU Cores...")
    
    weight_samples = []
    steps = 8
    for i in range(steps + 1):
        w1_h = i / steps
        for j in range(steps - i + 1):
            w2_h = j / steps
            w3_h = 1.0 - w1_h - w2_h
            if w3_h >= -1e-9:
                weight_samples.append((w1_h, w2_h, max(0.0, w3_h)))
                
    start_time = time.time()
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = list(executor.map(evaluate_single_weight, weight_samples))
        
    elapsed = time.time() - start_time
    print(f"Pareto Grid Sweep Completed in {elapsed:.2f} seconds!")
    
    data = np.array(results)  # Columns: [w1, w2, w3, J_p, J_c, J_t, max_T]
    objectives_3d = data[:, 3:6]  # [J_perf, J_cool, J_therm]
    
    # Extract 3D Non-Dominated Pareto Set
    is_pareto = np.ones(len(data), dtype=bool)
    for i in range(len(data)):
        for j in range(len(data)):
            if i != j:
                if np.all(objectives_3d[j] <= objectives_3d[i]) and np.any(objectives_3d[j] < objectives_3d[i]):
                    is_pareto[i] = False
                    break
                    
    pareto_points = data[is_pareto]
    dominated_points = data[~is_pareto]
    
    # -------------------------------------------------------------------------
    # GENERATE 3D PARETO SURFACE PLOT
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot dominated points as transparent grey squares
    ax.scatter(dominated_points[:, 3], dominated_points[:, 4], dominated_points[:, 5],
               c='grey', alpha=0.3, marker='s', s=30, label='Dominated Suboptimal Policies')
    
    # Plot 3D Pareto Frontier colored by peak die temperature (Max T)
    sc = ax.scatter(pareto_points[:, 3], pareto_points[:, 4], pareto_points[:, 5],
                    c=pareto_points[:, 6], cmap='plasma', s=70, edgecolors='k',
                    linewidths=0.8, alpha=0.9, depthshade=True, label='3D Pareto Optimal Frontier')
    
    ax.set_xlabel('Performance Penalty $J_{\mathrm{perf}}$ ($\mathrm{W}^2 \cdot \mathrm{s}$)', labelpad=10)
    ax.set_ylabel('Cooling Energy $J_{\mathrm{cool}}$ ($\gamma^2 \cdot \mathrm{s}$)', labelpad=10)
    ax.set_zlabel('Thermal Stress $J_{\mathrm{therm}}$ ($\mathrm{K}^2 \cdot \mathrm{m}^2 \cdot \mathrm{s}$)', labelpad=10)
    ax.set_title('3D Multi-Objective Pareto Optimal Surface', pad=15)
    
    # Colorbar mapping peak temperature across the 3D surface
    cbar = fig.colorbar(sc, ax=ax, shrink=0.55, aspect=12, pad=0.08)
    cbar.set_label('Peak Die Temperature $T_{\max}$ ($^\circ\mathrm{C}$)')
    
    ax.legend(loc='upper right', frameon=True)
    ax.view_init(elev=22, azim=135)
    
    plt.tight_layout()
    plt.savefig('figures/pareto_frontier_3d.pdf', dpi=300)
    plt.savefig('figures/pareto_frontier_3d.png', dpi=300)
    print("Saved 3D figure: figures/pareto_frontier_3d.pdf")
    plt.close()

if __name__ == "__main__":
    run_benchmark_a()
    run_pareto_analysis()