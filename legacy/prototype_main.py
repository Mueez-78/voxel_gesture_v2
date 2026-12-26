from ursina import *
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import os
import urllib.request
from PIL import Image

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

success, test_frame = cap.read()
while not success:
    success, test_frame = cap.read()

h, w, _ = test_frame.shape

app = Ursina(size=(w, h))
window.title = 'AR Voxel Builder'

# the model now lives in assets/ (only this path changed; the prototype is otherwise untouched)
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'hand_landmarker.task')
if not os.path.exists(model_path):
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", model_path)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2
)
landmarker = vision.HandLandmarker.create_from_options(options)

camera.position = (0, 0, 0)
camera.fov = 40
cam_dist = 20

video_bg = Entity(parent=camera, model='quad', position=(0, 0, cam_dist), unlit=True)

draw_anchor = Entity(position=(0, 0, 15))
cursor = Entity(parent=camera, model='wireframe_cube', color=color.rgba(0, 255, 255, 150), scale=0.8)

last_placed_pos = Vec3(999, 999, 999)
PINCH_THRESHOLD = 0.05

current_stroke = []
is_drawing = False

Text(text='AR Mode Active', position=(-0.85, 0.45), scale=2, color=color.cyan)
Text(text='RIGHT Hand: Pinch to Sketch -> Release to Fill\nLEFT Hand: Pinch to Rotate', position=(-0.85, 0.35), scale=1.2)

def update():
    global last_placed_pos, current_stroke, is_drawing
    
    plane_h = 2 * cam_dist * math.tan(math.radians(camera.fov / 2))
    plane_w = plane_h * window.aspect_ratio
    video_bg.scale = (plane_w, plane_h)
    
    success, frame = cap.read()
    if not success: return
    frame = cv2.flip(frame, 1)
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb_frame)
    video_bg.texture = Texture(img)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = landmarker.detect(mp_image)

    if results.hand_landmarks and results.handedness:
        for i in range(len(results.hand_landmarks)):
            landmarks = results.hand_landmarks[i]
            hand_label = results.handedness[i][0].category_name
            
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            
            dist = math.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y)

            if hand_label == 'Right':
                target_x = (index_tip.x - 0.5) * plane_w
                target_y = ((1.0 - index_tip.y) - 0.5) * plane_h
                
                cursor.position = lerp(cursor.position, (target_x, target_y, 15), time.dt * 15)
                
                if dist < PINCH_THRESHOLD:
                    cursor.color = color.rgba(0, 255, 255, 255)
                    is_drawing = True
                    
                    if distance(cursor.position, last_placed_pos) > 0.8:
                        new_voxel = Entity(parent=draw_anchor, model='wireframe_cube', color=color.cyan, scale=0.8)
                        new_voxel.world_position = cursor.world_position
                        current_stroke.append(new_voxel)
                        last_placed_pos = cursor.position
                else:
                    cursor.color = color.rgba(0, 255, 255, 100)
                    
                    if is_drawing:
                        for voxel in current_stroke:
                            voxel.model = 'cube'
                        current_stroke = []
                        is_drawing = False
                        
            elif hand_label == 'Left':
                if dist < PINCH_THRESHOLD:
                    rot_y = (index_tip.x - 0.5) * 180
                    rot_x = ((1.0 - index_tip.y) - 0.5) * 180
                    draw_anchor.rotation_y = lerp(draw_anchor.rotation_y, rot_y, time.dt * 5)
                    draw_anchor.rotation_x = lerp(draw_anchor.rotation_x, rot_x, time.dt * 5)

app.run()