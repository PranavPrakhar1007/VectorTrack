from ursina import *
import numpy as np
from collections import deque
import sys

from simulation import TrilaterationSim
from optimization import GradientDescentSolver
from basic_solver import BasicSolver

app = Ursina()
window.title = "Math vs Math: Tracking Simulation"
window.borderless = False
window.fullscreen = False
window.color = color.rgb(10, 10, 20)

GAME_NOISE = 0.5

camera.fov = 100
camera.orthographic = False

sim = TrilaterationSim(noise_std=GAME_NOISE)

print(f"System Ready: Comparison of Linear Algebra vs Vector Calculus.")

scene.fog_color = color.rgb(10, 10, 20)
scene.fog_density = 0.02

Entity(model='plane', scale=100, color=color.black, texture='white_cube', texture_scale=(100,100), rotation_x=0)
grid = Entity(model=Grid(20, 20), scale=20, rotation_x=90, position=(5, 0.01, 5), color=color.cyan.tint(-0.5))

for x in [0, 10]:
    for z in [0, 10]:
        Entity(model='cube', scale=(0.5, 10, 0.5), position=(x, 5, z), color=color.dark_gray)
        Entity(model='cube', scale=(0.6, 0.6, 0.6), position=(x, 10, z), color=color.cyan, unlit=True)

import random
for i in range(15):
    rx = random.uniform(1, 9)
    ry = random.uniform(1, 9)
    rz = random.uniform(1, 9)
    Entity(model='cube', position=(rx, ry, rz), scale=0.3, color=color.cyan, alpha=0.3, rotation=(45,45,45))

anchor_entities = []
for anchor in sim.anchors:
    Entity(model='sphere', position=tuple(anchor), color=color.gray, scale=0.3)
    Entity(model='sphere', position=tuple(anchor), color=color.red, scale=0.15, unlit=True)
    anchor_entities.append(tuple(anchor))

drone = Entity(position=(5, 5, 5))
Entity(parent=drone, model='cube', scale=(0.6, 0.1, 0.6), color=color.dark_gray)
Entity(parent=drone, model='cube', scale=(1.2, 0.05, 0.1), color=color.gray)
Entity(parent=drone, model='cube', scale=(0.1, 0.05, 1.2), color=color.gray)

for x in [-0.6, 0.6]:
    Entity(parent=drone, model='cube', scale=(0.3, 0.01, 0.3), position=(x, 0.05, 0), color=color.cyan, alpha=0.5)
for z in [-0.6, 0.6]:
    Entity(parent=drone, model='cube', scale=(0.3, 0.01, 0.3), position=(0, 0.05, z), color=color.cyan, alpha=0.5)

PointLight(parent=drone, color=color.cyan, position=(0,0.5,0), range=5)

lasers = []
for anchor_pos in anchor_entities:
    laser = Entity(model='cube', origin_z=-0.5, scale=(0.02, 0.02, 1), color=color.red, alpha=0.2)
    laser.position = anchor_pos
    lasers.append(laser)

gd_dot = Entity(model='sphere', color=color.cyan, scale=0.4, position=(5, 5, 5))
lin_dot = Entity(model='diamond', color=color.magenta, scale=0.4, position=(5, 5, 5))

trail_length = 20
history_gd = deque(maxlen=trail_length)
history_lin = deque(maxlen=trail_length)

trail_gd_ent = Entity(model=Mesh(vertices=[], mode='line', thickness=3), color=color.cyan)
trail_lin_ent = Entity(model=Mesh(vertices=[], mode='line', thickness=3), color=color.magenta)

graph_bg = Entity(parent=camera.ui, model='quad', scale=(0.8, 0.25), position=(0, -0.35), color=color.black66)
Text(text="LIVE ERROR MONITOR (Lower is Better)", parent=camera.ui, position=(-0.35, -0.21), scale=0.8)

max_graph_points = 50
points_gd = [0] * max_graph_points
points_lin = [0] * max_graph_points

line_graph_gd = Entity(parent=graph_bg, model=Mesh(vertices=[], mode='line', thickness=2), color=color.cyan)
line_graph_lin = Entity(parent=graph_bg, model=Mesh(vertices=[], mode='line', thickness=2), color=color.magenta)

def update_graph_data(err_g, err_l):
    global points_gd, points_lin
    points_gd.append(min(err_g / 3.0, 1.0))
    points_lin.append(min(err_l / 3.0, 1.0))
    
    if len(points_gd) > max_graph_points: points_gd.pop(0)
    if len(points_lin) > max_graph_points: points_lin.pop(0)
    
    verts_g, verts_l = [], []
    for i in range(len(points_gd)):
        x = (i / max_graph_points) - 0.5
        verts_g.append(Vec3(x, points_gd[i] - 0.5, -0.01))
        verts_l.append(Vec3(x, points_lin[i] - 0.5, -0.02))

    line_graph_gd.model.vertices = verts_g
    line_graph_gd.model.generate()
    line_graph_lin.model.vertices = verts_l
    line_graph_lin.model.generate()

info_text = Text(text="CONTROLS: WASD (Move) | QE (Up/Down) | Shift (Boost) | [1/2] Toggle", position=(-0.85, 0.45), scale=1)
stats_bg = Entity(parent=camera.ui, model='quad', scale=(0.5, 0.25), position=(-0.6, -0.4), color=color.black66)
stats_text = Text(parent=camera.ui, position=(-0.82, -0.32), scale=1)

def input(key):
    if key == '1':
        gd_dot.enabled = not gd_dot.enabled
        line_graph_gd.enabled = not line_graph_gd.enabled
        trail_gd_ent.enabled = not trail_gd_ent.enabled
    if key == '2':
        lin_dot.enabled = not lin_dot.enabled
        line_graph_lin.enabled = not line_graph_lin.enabled
        trail_lin_ent.enabled = not trail_lin_ent.enabled

update_timer = 0
target_gd = Vec3(5,5,5)
target_lin = Vec3(5,5,5)
last_gd_pos = [5.0, 5.0, 5.0]

def update():
    global update_timer, target_gd, target_lin, last_gd_pos
    
    speed = 6 * time.dt
    if held_keys['shift']: speed *= 2
    
    move = Vec3(
        held_keys['d'] - held_keys['a'],
        held_keys['q'] - held_keys['e'],
        held_keys['w'] - held_keys['s']
    )
    drone.position += move * speed
    
    drone.rotation_z = lerp(drone.rotation_z, -move.x * 40, time.dt * 5)
    drone.rotation_x = lerp(drone.rotation_x, move.z * 40, time.dt * 5)
    
    drone.x = clamp(drone.x, 0.5, 9.5)
    drone.y = clamp(drone.y, 0.5, 9.5)
    drone.z = clamp(drone.z, 0.5, 9.5)

    for i, laser in enumerate(lasers):
        laser.look_at(drone)
        dist = distance(laser.position, drone.position)
        laser.scale_z = dist

    target_cam_pos = drone.position + Vec3(0, 7, -12)
    camera.position = lerp(camera.position, target_cam_pos, time.dt * 3)
    camera.look_at(drone)

    update_timer += time.dt
    if update_timer > 0.1:
        update_timer = 0
        
        true_pos = np.array([drone.x, drone.y, drone.z])
        clean_dist = sim.calculate_distances(true_pos.reshape(1, 3))
        noisy_dist = sim.inject_noise(clean_dist).flatten()

        gd = GradientDescentSolver(sim.anchors, learning_rate=0.06, iterations=500)
        _, res_gd = gd.solve(noisy_dist, initial_guess=last_gd_pos)
        target_gd = Vec3(*res_gd)
        last_gd_pos = res_gd.tolist()
        err_gd = np.linalg.norm(true_pos - res_gd)

        basic = BasicSolver(sim.anchors)
        res_lin = basic.solve(noisy_dist)
        target_lin = Vec3(*res_lin)
        err_lin = np.linalg.norm(true_pos - res_lin)
        
        stats_text.text = f"""
        LIVE ACCURACY MONITOR
        ---------------------
        VECTOR CALCULUS: {err_gd:.2f} m
        LINEAR ALGEBRA : {err_lin:.2f} m
        """
        update_graph_data(err_gd, err_lin)

    gd_dot.position = lerp(gd_dot.position, target_gd, time.dt * 10)
    lin_dot.position = lerp(lin_dot.position, target_lin, time.dt * 10)
    
    history_gd.append(gd_dot.position)
    history_lin.append(lin_dot.position)
    
    if len(history_gd) >= 2:
        trail_gd_ent.model.vertices = list(history_gd)
        trail_gd_ent.model.generate()
    
    if len(history_lin) >= 2:
        trail_lin_ent.model.vertices = list(history_lin)
        trail_lin_ent.model.generate()

app.run()