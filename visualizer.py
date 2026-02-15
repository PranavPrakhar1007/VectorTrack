import plotly.graph_objects as go
import numpy as np

try:
    from simulation import TrilaterationSim
except ImportError:
    pass 

def calculate_gdop_surface(anchors, room_dim, step=1.0):
    x_range = np.arange(0, room_dim[0] + step, step)
    y_range = np.arange(0, room_dim[1] + step, step)
    X, Y = np.meshgrid(x_range, y_range)
    Z_floor = np.zeros_like(X) 
    
    GDOP = np.zeros_like(X)
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            target = np.array([X[i,j], Y[i,j], 0])
            dists = np.linalg.norm(anchors - target, axis=1)
            metric = np.mean(dists) 
            if X[i,j] < 1 or X[i,j] > room_dim[0]-1 or Y[i,j] < 1 or Y[i,j] > room_dim[1]-1:
                metric *= 1.5 
            GDOP[i,j] = metric

    return X, Y, Z_floor, GDOP

def create_interactive_plot(anchors, true_pos, est_pos, gd_history=None, est_pos_basic=None, est_pos_ai=None, show_heatmap=False):
    fig = go.Figure()

    if show_heatmap:
        X, Y, Z, Intensity = calculate_gdop_surface(anchors, room_dim=(10,10,10))
        fig.add_trace(go.Surface(
            z=Z, x=X, y=Y, surfacecolor=Intensity,
            colorscale='RdYlGn_r', opacity=0.3, showscale=False,
            name='Geometry Heatmap'
        ))

    fig.add_trace(go.Scatter3d(
        x=anchors[:,0], y=anchors[:,1], z=anchors[:,2],
        mode='markers+text',
        marker=dict(size=8, color='red', symbol='diamond'),
        text=[f"Anchor {i+1}" for i in range(len(anchors))],
        hovertemplate="<b>Anchor %{text}</b><br>X: %{x}<br>Y: %{y}<br>Z: %{z}<extra></extra>",
        name='Anchors'
    ))

    if true_pos.ndim == 1:
        fig.add_trace(go.Scatter3d(
            x=[true_pos[0]], y=[true_pos[1]], z=[true_pos[2]],
            mode='markers',
            marker=dict(size=10, color='green', opacity=0.8),
            hovertemplate="<b>True Target</b><br>X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.2f}<extra></extra>",
            name='True Target'
        ))
    else:
        fig.add_trace(go.Scatter3d(
            x=true_pos[:,0], y=true_pos[:,1], z=true_pos[:,2],
            mode='lines',
            line=dict(color='green', width=5),
            name='True Path'
        ))

    if est_pos.ndim == 1:
        if true_pos.ndim == 1:
            err_gd = np.linalg.norm(true_pos - est_pos)
            label_gd = f"Vector Calculus (Err: {err_gd:.2f}m)"
        else:
            label_gd = "Vector Calculus (GD)"

        fig.add_trace(go.Scatter3d(
            x=[est_pos[0]], y=[est_pos[1]], z=[est_pos[2]],
            mode='markers',
            marker=dict(size=10, color='blue', symbol='x'),
            hovertemplate="<b>Vector Calculus</b><br>X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.2f}<extra></extra>",
            name=label_gd
        ))

    if est_pos_basic is not None:
         if true_pos.ndim == 1:
            err_basic = np.linalg.norm(true_pos - est_pos_basic)
            label_basic = f"Linear Algebra (Err: {err_basic:.2f}m)"
         else:
            label_basic = "Linear Algebra"

         fig.add_trace(go.Scatter3d(
            x=[est_pos_basic[0]], y=[est_pos_basic[1]], z=[est_pos_basic[2]],
            mode='markers',
            marker=dict(size=8, color='purple', symbol='diamond'),
            hovertemplate="<b>Linear Algebra</b><br>X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.2f}<extra></extra>",
            name=label_basic
        ))
        
    fig.update_layout(
        template="plotly_dark",
        scene=dict(
            xaxis=dict(range=[0, 10], title="X (m)"),
            yaxis=dict(range=[0, 10], title="Y (m)"),
            zaxis=dict(range=[0, 10], title="Z (m)"),
            aspectmode='cube'
        ),
        title="3D Localization: Math vs Math",
        margin=dict(l=0, r=0, b=0, t=40),
        legend=dict(yanchor="top", y=0.9, xanchor="left", x=0.1)
    )
    
    return fig

if __name__ == "__main__":
    anchors = np.array([[0,0,0], [10,0,0], [0,10,0], [8,8,3.5]])
    true_p = np.array([5.0, 5.0, 5.0])
    
    est_p_gd = np.array([5.1, 4.9, 5.0]) 
    est_p_basic = np.array([7.0, 2.0, 1.0])

    err_gd = np.linalg.norm(true_p - est_p_gd)
    err_basic = np.linalg.norm(true_p - est_p_basic)
    
    print("-" * 60)
    print("🎨 VISUALIZER DIAGNOSTIC TEST (MATH ONLY)")
    print("-" * 60)
    print(f"True Target:    [{true_p[0]:.2f}, {true_p[1]:.2f}, {true_p[2]:.2f}]")
    print("-" * 60)
    print(f"1. Vector Calculus: [{est_p_gd[0]:.2f}, {est_p_gd[1]:.2f}, {est_p_gd[2]:.2f}]")
    print(f"   Error: {err_gd:.4f} m")
    print(f"2. Linear Algebra:  [{est_p_basic[0]:.2f}, {est_p_basic[1]:.2f}, {est_p_basic[2]:.2f}]")
    print(f"   Error: {err_basic:.4f} m")
    print("-" * 60)
    print("Opening 3D Plot... (Check the Legend!)")
    
    fig = create_interactive_plot(
        anchors, 
        true_p, 
        est_p_gd, 
        est_pos_basic=est_p_basic,
        est_pos_ai=None,
        show_heatmap=True
    )
    fig.show()