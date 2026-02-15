import numpy as np

class TrilaterationSim:
    def __init__(self, room_dim=(10, 10, 10), noise_std=0.1):
        self.room_dim = room_dim
        self.noise_std = noise_std
        
        self.anchors = np.array([
            [0, 0, 0],
            [10, 0, 0],
            [0, 10, 0],
            [8, 8, 3.5]
        ])

    def _generate_true_path(self, steps=100):
        t = np.linspace(0, 2 * np.pi, steps)
        
        cx, cy = self.room_dim[0] / 2, self.room_dim[1] / 2
        radius = 3.5
        
        x = cx + radius * np.cos(t)
        y = cy + radius * np.sin(t)
        
        z = 3 + 2 * np.sin(3 * t) 
        
        return np.column_stack((x, y, z))

    def calculate_distances(self, true_path):
        n_steps = true_path.shape[0]
        n_anchors = self.anchors.shape[0]
        
        clean_distances = np.zeros((n_steps, n_anchors))
        
        for i, anchor in enumerate(self.anchors):
            clean_distances[:, i] = np.linalg.norm(true_path - anchor, axis=1)
            
        return clean_distances

    def inject_noise(self, distances):
        noise = np.random.normal(loc=0.0, scale=self.noise_std, size=distances.shape)
        noisy_distances = distances + noise
        
        noisy_distances = np.maximum(noisy_distances, 0.0)
        
        return noisy_distances

    def get_simulation_data(self, steps=100):
        true_path = self._generate_true_path(steps)
        clean_dists = self.calculate_distances(true_path)
        noisy_dists = self.inject_noise(clean_dists)
        
        return {
            "anchors": self.anchors,
            "true_path": true_path,
            "measurements": noisy_dists,
            "clean_distances": clean_dists
        }

if __name__ == "__main__":
    sim = TrilaterationSim(noise_std=0.1)
    data = sim.get_simulation_data(steps=5)
    
    print("-" * 50)
    print(f"Simulation Test (4 Asymmetric Anchors):")
    print("-" * 50)
    
    print("Anchor Locations:")
    for i, anchor in enumerate(data['anchors']):
        print(f"  Anchor {i+1}: [{anchor[0]:.1f}, {anchor[1]:.1f}, {anchor[2]:.1f}]")
        
    sample_target = data['true_path'][0]
    print(f"\nSample Target Position:")
    print(f"  True Pos: [{sample_target[0]:.2f}, {sample_target[1]:.2f}, {sample_target[2]:.2f}]")
    print("-" * 50)