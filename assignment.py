import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

def main():
    # 1. Load data
    try:
        df = pd.read_csv('xy_data.csv')
        x_target = df['x'].values
        y_target = df['y'].values
    except FileNotFoundError:
        print("Error: 'xy_data.csv' not found.")
        return

    # 2. Geometry-driven robust L1 loss function
    def robust_l1_loss(params):
        theta_deg, M, X = params
        theta_rad = np.deg2rad(theta_deg)
        
        cos_t, sin_t = np.cos(theta_rad), np.sin(theta_rad)
        
        t_derived = (x_target - X) * cos_t + (y_target - 42) * sin_t
        t_derived = np.clip(t_derived, 6, 60)
        exp_term = np.exp(M * np.abs(t_derived)) * np.sin(0.3 * t_derived)
        x_pred = t_derived * cos_t - exp_term * sin_t + X
        y_pred = 42 + t_derived * sin_t + exp_term * cos_t
        
        return np.mean(np.abs(x_target - x_pred) + np.abs(y_target - y_pred))

    # 3. Define constraints and initial guess
    bounds = [(0.0, 50.0), (-0.05, 0.05), (0.0, 100.0)]
    initial_guess = [25.0, 0.0, 50.0]

    print("Executing rotation-invariant projection optimization...")
    
    # 4. Run quasi-Newton solver
    res = minimize(
        robust_l1_loss, 
        initial_guess, 
        bounds=bounds, 
        method='L-BFGS-B',
        options={'ftol': 1e-9, 'gtol': 1e-9}
    )

    if not res.success:
        print(f"Optimization failed: {res.message}")
        return

    optimal_theta, optimal_M, optimal_X = res.x
    minimized_loss = res.fun

    print("\n=== Optimization Successful ===")
    print(f"Estimated Theta (θ) : {optimal_theta:.4f}°")
    print(f"Estimated M         : {optimal_M:.6f}")
    print(f"Estimated X         : {optimal_X:.4f}")
    print(f"Minimum L1 Loss     : {minimized_loss:.6f}")
    print("================================")

    # 5. Generate smooth curve for clear final visualization
    theta_rad_opt = np.deg2rad(optimal_theta)
    t_plot = np.linspace(6, 60, 1000)
    exp_plot = np.exp(optimal_M * np.abs(t_plot)) * np.sin(0.3 * t_plot)
    
    x_plot = t_plot * np.cos(theta_rad_opt) - exp_plot * np.sin(theta_rad_opt) + optimal_X
    y_plot = 42 + t_plot * np.sin(theta_rad_opt) + exp_plot * np.cos(theta_rad_opt)

    # 6. Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(x_target, y_target, 'b.', label='Actual Data (xy_data.csv)', alpha=0.5)
    plt.plot(x_plot, y_plot, 'r-', label=f'Robust Analytical Match (Loss: {minimized_loss:.4f})', linewidth=2)
    plt.title('Parametric Optimization via Inverse Rotation Projection')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()