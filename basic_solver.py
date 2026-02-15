import numpy as np
from simulation import TrilaterationSim

class BasicSolver:
    def __init__(self, anchors):
        self.anchors = anchors

    def solve(self, distances):
        A = []
        b = []
        
        x1, y1, z1 = self.anchors[0]
        r1 = distances[0]
        
        for i in range(1, len(self.anchors)):
            xi, yi, zi = self.anchors[i]
            ri = distances[i]
            
            A.append([
                2 * (xi - x1),
                2 * (yi - y1),
                2 * (zi - z1)
            ])
            
            b.append(
                r1**2 - ri**2 + 
                xi**2 + yi**2 + zi**2 - 
                x1**2 - y1**2 - z1**2
            )
            
        A = np.array(A)
        b = np.array(b)
        
        try:
            position, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            return position
        except np.linalg.LinAlgError:
            return np.array([0.0, 0.0, 0.0])

if __name__ == "__main__":
    sim = TrilaterationSim(noise_std=0.5) 
    
    data = sim.get_simulation_data(steps=1)
    
    anchors = data['anchors']
    target = data['true_path'][0]
    noisy_dists = data['measurements'][0]
    
    solver = BasicSolver(anchors)
    result = solver.solve(noisy_dists)
    
    print("-" * 48)
    print("Basic Solver Test (With Simulation Noise):")
    
    print(f"True Target: [{target[0]:.4f}, {target[1]:.4f}, {target[2]:.4f}]")
    print(f"Calculated:  [{result[0]:.4f}, {result[1]:.4f}, {result[2]:.4f}]")
    
    error = np.linalg.norm(target - result)
    print(f"Error:       {error:.6f} meters")
    
    if error > 0.1:
        print("❌ Solver struggled with noise (As Expected).")
        print("   This proves Linear Algebra fails in real conditions.")
    else:
        print("✅ Solver worked (Likely a lucky random sample).")
    print("-" * 48)