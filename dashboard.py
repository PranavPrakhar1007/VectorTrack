import streamlit as st
import numpy as np
import time
import plotly.graph_objects as go

try:
    from simulation import TrilaterationSim
    from optimization import GradientDescentSolver
    from basic_solver import BasicSolver
    from visualizer import create_interactive_plot
except ImportError as e:
    st.error(f"Missing modules! Error: {e}")
    st.stop()

st.set_page_config(layout="wide", page_title="Vector Calculus vs Linear Algebra")
st.title("📡 Vector Calculus vs Linear Algebra: The Navigation Showdown")

if 'sim' not in st.session_state:
    st.session_state.sim = TrilaterationSim(noise_std=0.5)

if 'running' not in st.session_state:
    st.session_state.running = False
if 'target_pos' not in st.session_state:
    st.session_state.target_pos = np.array([5.0, 5.0, 5.0])
if 'last_est' not in st.session_state:
    st.session_state.last_est = [5.0, 5.0, 5.0]
if 'error_history' not in st.session_state:
    st.session_state.error_history = {
        'gd': [],
        'linear': []
    }
if 'step_count' not in st.session_state:
    st.session_state.step_count = 0
if 'last_noise_level' not in st.session_state:
    st.session_state.last_noise_level = 0.60

st.sidebar.header("⚙️ System Config")
noise_level = st.sidebar.slider("Sensor Noise (m)", 0.0, 2.0, 0.60, step=0.05)

st.session_state.sim.noise_std = noise_level

if noise_level == 0.0:
    st.sidebar.success("🎯 Perfect Measurements (No Noise)")
elif noise_level < 0.3:
    st.sidebar.info(f"📊 Low Noise: {noise_level:.2f}m")
elif noise_level < 0.7:
    st.sidebar.warning(f"⚠️ Medium Noise: {noise_level:.2f}m")
else:
    st.sidebar.error(f"🔴 High Noise: {noise_level:.2f}m")

st.sidebar.write("---")
st.sidebar.subheader("🕹️ Control Mode")
mode = st.sidebar.radio("Select Mode:", ["Auto-Pilot (Random)", "Manual Pilot (Keys)"])

st.sidebar.write("---")
show_heatmap = st.sidebar.checkbox("Show Geometry Heatmap", value=False)

if mode == "Manual Pilot (Keys)":
    st.sidebar.info("Use buttons to move the Target")
    
    step = 0.5
    
    c1, c2, c3 = st.sidebar.columns(3)
    with c2:
        if st.button("⬆️ Fwd"):
            st.session_state.target_pos[1] += step
    
    c4, c5, c6 = st.sidebar.columns(3)
    with c4:
        if st.button("⬅️ Left"):
            st.session_state.target_pos[0] -= step
    with c6:
        if st.button("➡️ Right"):
            st.session_state.target_pos[0] += step
            
    c7, c8, c9 = st.sidebar.columns(3)
    with c8:
        if st.button("⬇️ Back"):
            st.session_state.target_pos[1] -= step
            
    st.sidebar.write("---")
    b1, b2 = st.sidebar.columns(2)
    with b1:
        if st.button("🚀 Up"):
            st.session_state.target_pos[2] += step
    with b2:
        if st.button("🔻 Down"):
            st.session_state.target_pos[2] -= step
            
    st.session_state.target_pos = np.clip(st.session_state.target_pos, 0, 10)

col1, col2 = st.columns([1, 3])

with col1:
    st.markdown("### 📊 Metrics")
    m_gd = st.empty()
    m_lin = st.empty()
    
    st.write("---")
    st.markdown("### 📍 Coordinates")
    coords_display = st.empty()
    
    st.write("---")
    step_counter = st.empty()
    
    st.write("---")
    st.markdown("### 📈 Summary Statistics")
    summary_placeholder = st.empty()
    
    if mode == "Auto-Pilot (Random)":
        st.write("---")
        if st.session_state.running:
            if st.button("⏹️ Stop System", type="primary"):
                st.session_state.running = False
                st.rerun()
        else:
            col_start, col_reset = st.columns(2)
            with col_start:
                if st.button("▶️ Start Simulation"):
                    st.session_state.running = True
                    st.session_state.error_history = {'gd': [], 'linear': []}
                    st.session_state.step_count = 0
                    st.rerun()
            with col_reset:
                if st.button("🔄 Reset Stats"):
                    st.session_state.error_history = {'gd': [], 'linear': []}
                    st.session_state.step_count = 0
                    st.rerun()

with col2:
    plot_placeholder = st.empty()
    
    if mode == "Auto-Pilot (Random)" and not st.session_state.running and st.session_state.step_count > 0:
        st.markdown("---")
        st.markdown("## 🎯 Final Results")
        
        avg_gd = np.mean(st.session_state.error_history['gd'])
        avg_lin = np.mean(st.session_state.error_history['linear'])
        
        total_gd = np.sum(st.session_state.error_history['gd'])
        total_lin = np.sum(st.session_state.error_history['linear'])
        
        max_gd = np.max(st.session_state.error_history['gd'])
        max_lin = np.max(st.session_state.error_history['linear'])
        
        min_gd = np.min(st.session_state.error_history['gd'])
        min_lin = np.min(st.session_state.error_history['linear'])
        
        col_b, col_c = st.columns(2)
        
        with col_b:
            st.markdown("### 🔵 Vector Calculus")
            st.metric("Average Error", f"{avg_gd:.3f} m")
            st.metric("Total Error", f"{total_gd:.2f} m")
            st.metric("Best", f"{min_gd:.3f} m")
            st.metric("Worst", f"{max_gd:.3f} m")
        
        with col_c:
            st.markdown("### 🟣 Linear Algebra")
            st.metric("Average Error", f"{avg_lin:.3f} m")
            st.metric("Total Error", f"{total_lin:.2f} m")
            st.metric("Best", f"{min_lin:.3f} m")
            st.metric("Worst", f"{max_lin:.3f} m")
        
        st.markdown("---")
        if avg_gd < avg_lin:
            st.success(f"🏆 **WINNER: Vector Calculus** with average error of {avg_gd:.3f}m over {st.session_state.step_count} steps!")
            improvement = ((avg_lin - avg_gd) / avg_lin * 100)
            st.info(f"Vector Calculus performed {improvement:.1f}% better than Linear Algebra")
        else:
            st.success(f"🏆 **WINNER: Linear Algebra** with average error of {avg_lin:.3f}m over {st.session_state.step_count} steps!")
            improvement = ((avg_gd - avg_lin) / avg_gd * 100)
            st.info(f"Linear Algebra performed {improvement:.1f}% better than Vector Calculus")

def run_simulation_step():
    if mode == "Auto-Pilot (Random)":
        random_step = np.random.uniform(-0.6, 0.6, 3)
        center_vector = np.array([5.0, 5.0, 5.0]) - st.session_state.target_pos
        gravity_step = center_vector * 0.05 
        new_pos = st.session_state.target_pos + random_step + gravity_step
        new_pos = np.clip(new_pos, 0.5, 9.5) 
        st.session_state.target_pos = new_pos
    
    curr_pos = st.session_state.target_pos

    true_path_input = curr_pos.reshape(1, 3)
    clean_dist = st.session_state.sim.calculate_distances(true_path_input)
    noisy_dist = st.session_state.sim.inject_noise(clean_dist).flatten()

    gd = GradientDescentSolver(st.session_state.sim.anchors, learning_rate=0.06, iterations=500)
    _, est_gd = gd.solve(noisy_dist, initial_guess=st.session_state.last_est)
    st.session_state.last_est = est_gd.tolist()
    
    basic = BasicSolver(st.session_state.sim.anchors)
    est_basic = basic.solve(noisy_dist)
    
    err_gd = np.linalg.norm(curr_pos - est_gd)
    err_basic = np.linalg.norm(curr_pos - est_basic)
    
    st.session_state.error_history['gd'].append(err_gd)
    st.session_state.error_history['linear'].append(err_basic)
    st.session_state.step_count += 1
    
    m_gd.metric("🔵 Vector Calculus", f"{err_gd:.3f} m")
    m_lin.metric("🟣 Linear Algebra", f"{err_basic:.3f} m")
    
    coords_display.markdown(f"""
    **True Position:** `X: {curr_pos[0]:.2f}, Y: {curr_pos[1]:.2f}, Z: {curr_pos[2]:.2f}`
    
    **🔵 Vector Calculus:** `X: {est_gd[0]:.2f}, Y: {est_gd[1]:.2f}, Z: {est_gd[2]:.2f}`
    
    **🟣 Linear Algebra:** `X: {est_basic[0]:.2f}, Y: {est_basic[1]:.2f}, Z: {est_basic[2]:.2f}`
    """)
    
    step_counter.info(f"📍 Steps: {st.session_state.step_count}")
    
    if st.session_state.step_count > 0:
        avg_gd = np.mean(st.session_state.error_history['gd'])
        avg_lin = np.mean(st.session_state.error_history['linear'])
        
        total_gd = np.sum(st.session_state.error_history['gd'])
        total_lin = np.sum(st.session_state.error_history['linear'])
        
        if avg_gd < avg_lin:
            winner_text = "🏆 Vector Calculus"
        else:
            winner_text = "🏆 Linear Algebra"
        
        summary_placeholder.markdown(f"""
        **Average Error:**
        - 🔵 GD: `{avg_gd:.3f} m`
        - 🟣 Lin: `{avg_lin:.3f} m`
        
        **Total Error:**
        - 🔵 GD: `{total_gd:.2f} m`
        - 🟣 Lin: `{total_lin:.2f} m`
        
        **{winner_text} is winning!**
        """)

    fig = create_interactive_plot(
        st.session_state.sim.anchors, 
        curr_pos, 
        est_gd, 
        est_pos_basic=est_basic,
        est_pos_ai=None,
        show_heatmap=show_heatmap
    )
    
    plot_placeholder.plotly_chart(fig, use_container_width=True)

if mode == "Manual Pilot (Keys)":
    run_simulation_step()
elif mode == "Auto-Pilot (Random)":
    if st.session_state.running:
        while st.session_state.running:
            run_simulation_step()
            time.sleep(0.5)
    else:
        run_simulation_step()