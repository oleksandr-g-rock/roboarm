#!/usr/bin/env python3
"""
🤖 AGENTIC ROBOT ARM CONTROL SYSTEM
=================================================

Active system architecture:
┌──────────────────────────────────────────────────────────────────────┐
│                        CLOSED-LOOP AGENT                              │
│ Camera → Scene+Plan JSON → Safety → Act → Verify                      │
└──────────────────────────────────────────────────────────────────────┘

Modules:
- RobotController: TCP connection to the robot, sending G-code commands.
- VisionSystem: A4 calibration, AI->Robot coordinate conversion.
- AI Scene+Planner: one multimodal API call that sees the photo and returns
  observed_scene JSON + one Action JSON.
- MissionPlanner: OpenCV window for the camera, calibration, and visualization.
- SafetyValidator: coordinate safety validation before execution.

Coordinate systems:
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ AI (0-1000)  │ -> │Screen Pixels │ -> │Warped Pixels │ -> │ Robot (mm)   │
│ Normalized│    │ Camera frame │    │ A4 aligned │    │ X, Y, Z      │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘

"""

# ==========================================
# 1. IMPORTS
# ==========================================
import os
import sys
import termios
import socket
import time
import json
import base64
import re
import math
import asyncio
import threading
import logging
from collections import deque
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Tuple, List, Dict, Optional, Any, Literal, Type
from dataclasses import dataclass

import cv2
import numpy as np
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "y", "on")


def normalize_calibration_mode(value: Optional[str]) -> str:
    """Env-friendly calibration mode aliases: m/manual, a/aruco, c/auto."""
    mode = (value or "manual").strip().lower()
    aliases = {
        "m": "manual",
        "manual": "manual",
        "a": "aruco",
        "aruco": "aruco",
        "c": "auto",
        "auto": "auto",
    }
    return aliases.get(mode, "manual")


def parse_calibration_mode_choice(choice: str,
                                  default_mode: str = "manual") -> Optional[str]:
    """Parse terminal calibration menu choice. Empty means default."""
    raw = (choice or "").strip().lower()
    if not raw:
        return normalize_calibration_mode(default_mode)
    mode = normalize_calibration_mode(raw)
    if raw in ("m", "manual", "a", "aruco", "c", "auto"):
        return mode
    return None


# --- PHYSICAL DIMENSIONS (in cm and mm) ---
# A4 sheet dimensions for calibration
A4_WIDTH_CM = float(os.getenv("A4_WIDTH_CM", 29.7))
A4_HEIGHT_CM = float(os.getenv("A4_HEIGHT_CM", 21.0))
# Distance from the robot base to the center of the A4 sheet (mm)
BASE_TO_A4_CENTER_MM = int(os.getenv("BASE_TO_A4_CENTER_MM", 210))
# Gripper length - needed for coordinate correction
GRIPPER_LENGTH_MM = int(os.getenv("GRIPPER_LENGTH_MM", 50))

# --- COORDINATE CORRECTION ---
# Global X and Y offset (for fine tuning)
OFFSET_X = float(os.getenv("OFFSET_X", 0))
OFFSET_Y = float(os.getenv("OFFSET_Y", 0))

# --- PARALLAX CORRECTION ---
# The camera views at an angle, so distant objects are shifted
# Coefficients are tuned experimentally
# K = 0.1 means: add 10 mm of correction for every 100 mm of distance
PARALLAX_K_X = float(os.getenv("PARALLAX_K_X", 0.3))
PARALLAX_K_Y = float(os.getenv("PARALLAX_K_Y", 0.0))

# --- SERVO (GRIPPER) ---
# Gripper servo pin number
GRIPPER_PIN = int(os.getenv("GRIPPER_PIN", 0))
# Open and closed gripper angles (degrees)
ANGLE_OPEN = int(os.getenv("ANGLE_OPEN", 90))
ANGLE_CLOSE = int(os.getenv("ANGLE_CLOSE", 0))

# --- GRIPPER LIMITS (for LLM control) ---
# Minimum allowed closing angle (0 = fully closed)
GRIPPER_ANGLE_MIN = int(os.getenv("GRIPPER_ANGLE_MIN", 0))
# Maximum allowed opening angle
GRIPPER_ANGLE_MAX = int(os.getenv("GRIPPER_ANGLE_MAX", 90))

# --- Z HEIGHTS (in mm) ---
# Z_HIGH: Safe travel height (does not touch objects)
Z_HIGH = int(os.getenv("Z_HIGH", 150))
# Z_PICK: Height for grabbing a cube
Z_PICK = int(os.getenv("Z_PICK", 90))
# Z_PLACE: Height for placing a cube. Was 90 mm; raised by +1.5 cm,
# so PLACE_DOWN/RELEASE do not place the item too low.
Z_PLACE = int(os.getenv("Z_PLACE", 105))
# Z_PUSH: Height for pushing a cube from the side (gripper closed, touching the middle of the side wall)
# Higher than Z_PICK because the gripper does not grab, it pushes the cube side (~20 mm high)
# The value can be overridden through an environment variable for specific mechanics/cubes.
Z_PUSH = int(os.getenv("Z_PUSH", 101))
ROBOT_Z_MAX_MM = int(os.getenv("ROBOT_Z_MAX_MM", 200))
OBJECT_HEIGHT_MAX_MM = int(os.getenv("OBJECT_HEIGHT_MAX_MM", 200))
STACK_LEVEL_MAX = int(os.getenv("STACK_LEVEL_MAX", 10))

# Freenove server-side inverse-kinematics limits. These mirror Server/Code/arm.py
# so the client does not approve poses that Raspberry will reject as Motor 2/3 limit.
FREENOVE_IK_SAFETY_CHECK = env_bool("FREENOVE_IK_SAFETY_CHECK", True)
FREENOVE_IK_ORIGINAL_HEIGHT_MM = float(os.getenv("FREENOVE_IK_ORIGINAL_HEIGHT_MM", 90.0))
FREENOVE_IK_GROUND_HEIGHT_MM = float(os.getenv("FREENOVE_IK_GROUND_HEIGHT_MM", 0.0))
FREENOVE_IK_CLAMP_LENGTH_MM = float(os.getenv("FREENOVE_IK_CLAMP_LENGTH_MM", 15.0))
FREENOVE_IK_PEN_HEIGHT_MM = float(os.getenv("FREENOVE_IK_PEN_HEIGHT_MM", 0.0))
FREENOVE_IK_L1_MM = float(os.getenv("FREENOVE_IK_L1_MM", 150.0))
FREENOVE_IK_L2_MM = float(os.getenv("FREENOVE_IK_L2_MM", 150.0))
FREENOVE_IK_LIMIT_A1_MIN = float(os.getenv("FREENOVE_IK_LIMIT_A1_MIN", 26.0))
FREENOVE_IK_LIMIT_A1_MAX = float(os.getenv("FREENOVE_IK_LIMIT_A1_MAX", 150.0))
FREENOVE_IK_LIMIT_A2_MIN = float(os.getenv("FREENOVE_IK_LIMIT_A2_MIN", 0.0))
FREENOVE_IK_LIMIT_A2_MAX = float(os.getenv("FREENOVE_IK_LIMIT_A2_MAX", 110.0))
FREENOVE_IK_LIMIT_A3_MIN = float(os.getenv("FREENOVE_IK_LIMIT_A3_MIN", -12.0))
FREENOVE_IK_LIMIT_A3_MAX = float(os.getenv("FREENOVE_IK_LIMIT_A3_MAX", 110.0))
FREENOVE_IK_LIMIT_MARGIN_DEG = float(os.getenv("FREENOVE_IK_LIMIT_MARGIN_DEG", 2.0))

# --- MOVE SPEED ---
# Speed in mm/min for G-code commands
MOVE_SPEED = int(os.getenv("MOVE_SPEED", 10000))

# --- HOME POSITION ---
# Where the robot returns after completing a mission
HOME_X = int(os.getenv("HOME_X", 0))
HOME_Y = int(os.getenv("HOME_Y", 100))
# Was 100 mm; raised by ~5 cm so the scoop/gripper does not sit low at HOME.
HOME_Z = int(os.getenv("HOME_Z", 150))

# --- SAFETY LIMITS ---
# Minimum radius from the base (so it does not hit itself)
MIN_RADIUS_MM = int(os.getenv("MIN_RADIUS_MM", 40))
# Maximum radius (reach limit)
MAX_RADIUS_MM = int(os.getenv("MAX_RADIUS_MM", 300))
# Minimum Z height (so it does not hit the table)
MIN_Z_MM = int(os.getenv("MIN_Z_MM", 80))
# POINT_AT_OBJECT must not descend like PUSH. Keep pointing at least
# 6 cm above Z_PUSH if the robot upper limit allows it.
POINT_AT_OBJECT_HEIGHT_OFFSET_MM = int(os.getenv("POINT_AT_OBJECT_HEIGHT_OFFSET_MM", 60))
_MIN_POINT_Z = min(ROBOT_Z_MAX_MM, Z_PUSH + POINT_AT_OBJECT_HEIGHT_OFFSET_MM)
Z_POINT = min(
    ROBOT_Z_MAX_MM,
    max(MIN_Z_MM, _MIN_POINT_Z, int(os.getenv("Z_POINT", _MIN_POINT_Z)))
)

# --- AI COORDINATE LIMITS (0-1000) ---
# AI already sees the A4 crop, so all points on the sheet are valid. Physical safety
# is checked below after conversion to robot mm through SafetyValidator.
AI_X_MIN = int(os.getenv("AI_X_MIN", 0))
AI_X_MAX = int(os.getenv("AI_X_MAX", 1000))
AI_Y_MIN = int(os.getenv("AI_Y_MIN", 0))
AI_Y_MAX = int(os.getenv("AI_Y_MAX", 1000))
AI_COORD_MIN = int(os.getenv("AI_COORD_MIN", 0))
AI_COORD_MAX = int(os.getenv("AI_COORD_MAX", 1000))

# --- TIMINGS / BUFFERS / LIMITS ---
COMMAND_SEND_PAUSE_SECONDS = float(os.getenv("COMMAND_SEND_PAUSE_SECONDS", 0.02))
STARTUP_ENABLE_MOTORS_WAIT_SECONDS = float(os.getenv("STARTUP_ENABLE_MOTORS_WAIT_SECONDS", 1.0))
STARTUP_CALIBRATION_WAIT_SECONDS = float(os.getenv("STARTUP_CALIBRATION_WAIT_SECONDS", 12.0))
GRIPPER_OPEN_WAIT_SECONDS = float(os.getenv("GRIPPER_OPEN_WAIT_SECONDS", 0.25))
GRIPPER_GRADUAL_STEP_DEGREES = int(os.getenv("GRIPPER_GRADUAL_STEP_DEGREES", 10))
GRIPPER_GRADUAL_STEP_WAIT_SECONDS = float(os.getenv("GRIPPER_GRADUAL_STEP_WAIT_SECONDS", 0.08))
GRIPPER_PRE_MISSION_EXERCISE = env_bool("GRIPPER_PRE_MISSION_EXERCISE", True)
GRIPPER_EXERCISE_WAIT_SECONDS = float(os.getenv("GRIPPER_EXERCISE_WAIT_SECONDS", 0.25))
GRAB_SETTLE_SECONDS = float(os.getenv("GRAB_SETTLE_SECONDS", 0.5))
SERVO_DISABLE_WAIT_SECONDS = float(os.getenv("SERVO_DISABLE_WAIT_SECONDS", 0.1))
REAL_MOVE_MIN_WAIT_SECONDS = float(os.getenv("REAL_MOVE_MIN_WAIT_SECONDS", 0.2))
REAL_MOVE_MM_PER_SECOND = float(os.getenv("REAL_MOVE_MM_PER_SECOND", 30.0))
REAL_MOVE_DURATION_SCALE = float(os.getenv("REAL_MOVE_DURATION_SCALE", 1.0))
REAL_SERVO_WAIT_SECONDS = float(os.getenv("REAL_SERVO_WAIT_SECONDS", 0.35))
SIM_MOVE_WAIT_SECONDS = float(os.getenv("SIM_MOVE_WAIT_SECONDS", 0.2))
SIM_SERVO_WAIT_SECONDS = float(os.getenv("SIM_SERVO_WAIT_SECONDS", 0.1))
MOVE_WAIT_MARGIN_SECONDS = float(os.getenv("MOVE_WAIT_MARGIN_SECONDS", 0.05))
LIVE_CAMERA_POLL_SECONDS = float(os.getenv("LIVE_CAMERA_POLL_SECONDS", 0.033))
UI_REFRESH_SECONDS = float(os.getenv("UI_REFRESH_SECONDS", 0.033))
EXECUTION_CAMERA_POLL_SECONDS = float(
    os.getenv("EXECUTION_CAMERA_POLL_SECONDS", LIVE_CAMERA_POLL_SECONDS)
)
LLM_CAMERA_POLL_SECONDS = float(
    os.getenv("LLM_CAMERA_POLL_SECONDS", LIVE_CAMERA_POLL_SECONDS)
)
EXECUTION_LIVE_CAMERA = env_bool("EXECUTION_LIVE_CAMERA", True)
LLM_LIVE_CAMERA = env_bool("LLM_LIVE_CAMERA", True)
CAMERA_SETTLE_SECONDS = float(os.getenv("CAMERA_SETTLE_SECONDS", 1.0))
HOME_ARRIVAL_SETTLE_SECONDS = float(os.getenv("HOME_ARRIVAL_SETTLE_SECONDS", 5.0))
POST_EXECUTION_STABILITY_CHECK = env_bool("POST_EXECUTION_STABILITY_CHECK", False)
POST_EXECUTION_STABILITY_STRICT = env_bool("POST_EXECUTION_STABILITY_STRICT", False)
POST_EXECUTION_STABLE_FRAMES = int(os.getenv("POST_EXECUTION_STABLE_FRAMES", 8))
POST_EXECUTION_STABILITY_THRESHOLD = float(os.getenv("POST_EXECUTION_STABILITY_THRESHOLD", 2.5))
POST_EXECUTION_STABILITY_POLL_SECONDS = float(os.getenv("POST_EXECUTION_STABILITY_POLL_SECONDS", 0.2))
POST_EXECUTION_STABILITY_TIMEOUT_SECONDS = float(os.getenv("POST_EXECUTION_STABILITY_TIMEOUT_SECONDS", 45.0))
CAMERA_FLUSH_FRAMES = int(os.getenv("CAMERA_FLUSH_FRAMES", 5))
CAMERA_READ_RETRIES = int(os.getenv("CAMERA_READ_RETRIES", 3))
CAMERA_READ_RETRY_DELAY_SECONDS = float(os.getenv("CAMERA_READ_RETRY_DELAY_SECONDS", 0.05))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", 85))
A4_AI_CROP_SCALE_FACTOR = int(os.getenv("A4_AI_CROP_SCALE_FACTOR", 30))
VISION_SCALE_FACTOR = int(os.getenv("VISION_SCALE_FACTOR", 20))
MOVE_RELATIVE_MAX_DELTA_MM = int(os.getenv("MOVE_RELATIVE_MAX_DELTA_MM", 100))
VERIFY_TOLERANCE_MIN_PX = int(os.getenv("VERIFY_TOLERANCE_MIN_PX", 10))
VERIFY_TOLERANCE_MAX_PX = int(os.getenv("VERIFY_TOLERANCE_MAX_PX", 150))
HISTORY_MAX_ENTRIES = int(os.getenv("HISTORY_MAX_ENTRIES", 20))
AI_CONTEXT_MAX_ENTRIES = int(os.getenv("AI_CONTEXT_MAX_ENTRIES", 3))
AI_CONTEXT_MAX_CHARS = int(os.getenv("AI_CONTEXT_MAX_CHARS", 1600))
ACTION_PATH_MAX_POINTS = int(os.getenv("ACTION_PATH_MAX_POINTS", 5))
TEST_MOVE_DELTA_MM = int(os.getenv("TEST_MOVE_DELTA_MM", 20))
HUMAN_REVIEW_DEFAULT_AUTO_APPROVE = env_bool("HUMAN_REVIEW_DEFAULT_AUTO_APPROVE", False)
HUMAN_REVIEW_EXECUTION_CHECKPOINT = env_bool("HUMAN_REVIEW_EXECUTION_CHECKPOINT", False)
CALIBRATION_CLICK_DEBOUNCE_SECONDS = float(os.getenv("CALIBRATION_CLICK_DEBOUNCE_SECONDS", 0.45))
CALIBRATION_CLICK_DEBOUNCE_PX = int(os.getenv("CALIBRATION_CLICK_DEBOUNCE_PX", 8))
CONTROL_PANEL_WINDOW_WIDTH = int(os.getenv("CONTROL_PANEL_WINDOW_WIDTH", 1600))
CONTROL_PANEL_WINDOW_HEIGHT = int(os.getenv("CONTROL_PANEL_WINDOW_HEIGHT", 900))
AGENT_PANEL_WIDTH = int(os.getenv("AGENT_PANEL_WIDTH", 210))
AGENT_PANEL_HEIGHT = int(os.getenv("AGENT_PANEL_HEIGHT", 105))

# --- A4 CALIBRATION ---
# CALIBRATION_MODE aliases: m/manual, a/aruco, c/auto.
CALIBRATION_MODE = normalize_calibration_mode(os.getenv("CALIBRATION_MODE", "manual"))
ARUCO_DICTIONARY = os.getenv("ARUCO_DICTIONARY", "DICT_4X4_50")
# IDs in TL,TR,BL,BR order.
# Physical layout on a horizontal A4: TL=17, TR=18, BL=19, BR=16.
# image/calibration points below are stored in polygon order TL,TR,BR,BL.
ARUCO_CORNER_IDS = os.getenv("ARUCO_CORNER_IDS", "17,18,19,16")
ARUCO_CALIBRATION_FILE = os.getenv(
    "ARUCO_CALIBRATION_FILE",
    "aruco_corner_to_corner_calibration.json"
)
ARUCO_AUTO_SAVE = env_bool("ARUCO_AUTO_SAVE", True)
ARUCO_STABLE_FRAMES = max(1, int(os.getenv("ARUCO_STABLE_FRAMES", 1)))
ARUCO_MAX_JITTER_PX = float(os.getenv("ARUCO_MAX_JITTER_PX", 2.5))
ARUCO_MIN_MARKER_SIDE_PX = float(os.getenv("ARUCO_MIN_MARKER_SIDE_PX", 10.0))
ARUCO_TIMEOUT_SECONDS = float(os.getenv("ARUCO_TIMEOUT_SECONDS", 120.0))
ARUCO_LOAD_EXISTING = False
ARUCO_REUSE_EXISTING_WITHOUT_DETECT = False
ARUCO_A4_EDGE_OUTSET_RATIO = float(os.getenv("ARUCO_A4_EDGE_OUTSET_RATIO", 0.25))
ARUCO_PAGE_EDGE_SCAN = False
ARUCO_EDGE_SCAN_SAMPLES = int(os.getenv("ARUCO_EDGE_SCAN_SAMPLES", 28))
ARUCO_EDGE_SCAN_MAX_PX = float(os.getenv("ARUCO_EDGE_SCAN_MAX_PX", 160.0))
ARUCO_EDGE_SCAN_MIN_GRAD = float(os.getenv("ARUCO_EDGE_SCAN_MIN_GRAD", 7.0))
ARUCO_MARKER_CENTER_INSET_X_MM = float(os.getenv("ARUCO_MARKER_CENTER_INSET_X_MM", 15.0))
ARUCO_MARKER_CENTER_INSET_Y_MM = float(os.getenv("ARUCO_MARKER_CENTER_INSET_Y_MM", 15.0))
ARUCO_HISTORY_RESET_JUMP_PX = float(os.getenv("ARUCO_HISTORY_RESET_JUMP_PX", 45.0))
ARUCO_MIN_A4_AREA_RATIO = float(os.getenv("ARUCO_MIN_A4_AREA_RATIO", 0.025))
ARUCO_METHOD = "marker_outer_edges_v4"
# Runtime VisionSystem/crop order inherited from the original working code.
RUNTIME_CALIBRATION_POINTS_ORDER = ["TL", "TR", "BL", "BR"]
# ArUco/save/homography order is the non-crossing polygon order.
ARUCO_IMAGE_POINTS_ORDER = ["TL", "TR", "BR", "BL"]
ARUCO_A4_POINTS_MM = np.array([
    [0.0, 0.0],
    [A4_WIDTH_CM * 10.0, 0.0],
    [A4_WIDTH_CM * 10.0, A4_HEIGHT_CM * 10.0],
    [0.0, A4_HEIGHT_CM * 10.0],
], dtype=np.float32)

# --- AI JSON / RETRY ---
AI_JSON_MAX_RETRIES = int(os.getenv("AI_JSON_MAX_RETRIES", 3))
AI_USE_RESPONSE_FORMAT = env_bool("AI_USE_RESPONSE_FORMAT", True)
AI_INCLUDE_JSON_SCHEMA_IN_PROMPT = env_bool("AI_INCLUDE_JSON_SCHEMA_IN_PROMPT", True)


# ==========================================
# 2. LOGGER SETUP
# ==========================================
def setup_logger() -> logging.Logger:
    """
    Configures logging to robot.log with rotation.
    
    Why a file instead of the console?
    - The console is used for user input()
    - Logs are saved for analysis after the session
    
    Rotation:
    - Maximum 5MB per file
    - Keeps 3 backup copies (robot.log.1, .2, .3)
    
    Returns:
        logging.Logger: Configured logger object
    """
    logger = logging.getLogger("RobotArm")
    logger.setLevel(logging.DEBUG)
    
    formatter = logging.Formatter(
        '%(asctime)s [%(name)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler = RotatingFileHandler(
        "robot.log",
        maxBytes=5*1024*1024,
        backupCount=3,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(file_handler)
    
    return logger


log = setup_logger()


# ==========================================
# 3. CONFIGURATION (defaults + environment variables)
# ==========================================

# --- NETWORK ---
# IP address of the Raspberry Pi running the robot server
RASPBERRY_IP = os.getenv("RASPBERRY_IP", "192.168.0.24")
# TCP port for connection
PORT = int(os.getenv("PORT", 5000))

# --- CAMERA ---
# Camera index (0 = built-in, 1 = USB camera)
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))
# Camera resolution in pixels
CAM_WIDTH = int(os.getenv("CAM_WIDTH", 1280))
CAM_HEIGHT = int(os.getenv("CAM_HEIGHT", 720))

# --- ARTIFICIAL INTELLIGENCE (OpenRouter API) ---
# API key for OpenRouter access
AI_API_KEY = os.getenv("AI_API_KEY")
# AI model for image analysis
AI_MODEL = os.getenv("AI_MODEL", "google/gemini-3-flash-preview")

# Default goal for the agent loop (if Enter is pressed without text)
DEFAULT_GOAL = "Arrange the letter cubes to form the word TEA"
MAX_ACTIONS_PER_BATCH = int(os.getenv("MAX_ACTIONS_PER_BATCH", 6))
VERIFY_TOLERANCE_PX = int(os.getenv("VERIFY_TOLERANCE_PX", 50))
MIN_OBJECT_MOVE_PX = int(os.getenv("MIN_OBJECT_MOVE_PX", 35))
PLANNER_ACTION_TYPE_NAMES = (
    "PUSH_OBJECT",
    "DRAG_OBJECT",
    "PICK_AND_PLACE",
    "POINT_AT_OBJECT",
    "MOVE_ARM_RELATIVE",
    "MOVE_ARM_ABSOLUTE",
    "SET_GRIPPER",
    "GO_HOME",
    "OBSERVE_AGAIN",
)

# Single multimodal prompt: photo + goal + robot state -> Scene JSON + one Action JSON.
AI_ONE_STEP_SYSTEM_PROMPT = f"""You are a multimodal scene-and-action agent for a 4-axis robot arm.
You receive an aligned photo of the A4 workspace, the user goal, the commanded arm pose, and brief feedback from previous steps.
Return exactly one valid JSON object with two sections:
1. "observed_scene" — only the actually visible scene from the photo.
2. "plan" — exactly one next action planned from observed_scene, goal, and robot state.

CRITICAL RULE ABOUT LETTERS AND THE GOAL:
- First describe only what is actually visible in the photo.
- Do not change recognized letters to fit the user goal.
- If W is visible, return label="W" even if the goal requires E.
- If the required letter or required object is not actually in the photo, set plan.status="BLOCKED".
- If the scene/letter/path is not clear enough, set plan.status="UNCERTAIN" or action_type="OBSERVE_AGAIN".
- Do not invent objects, bbox, clear space, or goal success.

CRITICAL RULE ABOUT WHETHER THE ARM IS HOLDING SOMETHING:
- At the start of every agent step, the robot is NOT holding an item in the gripper.
- During the previous execution the arm may have temporarily picked up an item, but after the step finishes and returns HOME it is considered empty-handed.
- If the photo shows the gripper above an object or closed, do NOT conclude that the object is in the gripper. It may be top overlap, a shadow, occlusion, or simply a closed gripper.
- Do not plan to "deliver/release an item the arm is already holding". If an item must be moved, plan a complete new action from the object on the table.
- The previous action may have failed and the item may have fallen/remained on the table; always plan only from the current observed_scene.

Coordinates are always in normalized AI space 0-1000:
- X: left to right.
- Y: top to bottom.
- bbox: [x1, y1, x2, y2].
- center/start/end/target/path: [x, y].
- Allowed AI points on A4: X {AI_X_MIN}-{AI_X_MAX}, Y {AI_Y_MIN}-{AI_Y_MAX}.
- These are the A4 crop bounds; local SafetyValidator checks physical coordinate safety in robot mm after AI.
- Robot coordinates for MOVE_ARM_* are in millimeters; radius must be {MIN_RADIUS_MM}-{MAX_RADIUS_MM}mm, Z {MIN_Z_MM}-{ROBOT_Z_MAX_MM}mm.

Allowed action_type values:
1. PUSH_OBJECT — push/nudge/move an item along the table when push/nudge is exactly needed.
2. DRAG_OBJECT — drag/move an item along the table on a route, especially when other objects must be avoided and not touched.
3. PICK_AND_PLACE — pick up and carry an item only if motion on the table is unsuitable or impossible/unsafe without lifting.
4. POINT_AT_OBJECT — point above an item without touching it and without moving it.
5. MOVE_ARM_RELATIVE — shift the arm from the current commanded pose by delta_mm.
6. MOVE_ARM_ABSOLUTE — move the arm to specific robot mm coordinates.
7. SET_GRIPPER — open or close the gripper.
8. GO_HOME — return the arm to HOME.
9. OBSERVE_AGAIN — do not move; request a new frame.
Legacy alias "PUSH" means "PUSH_OBJECT", but prefer the full name in the response.

Action rules:
- For PUSH_OBJECT, DRAG_OBJECT, PICK_AND_PLACE, and POINT_AT_OBJECT, do not choose z_*, gripper_*, or speed: local code has fixed mechanical profiles.
- POINT_AT_OBJECT should only point at an object from above; do not request touching the cube, local Z_POINT is kept at least 60 mm above push-height.
- By default, for table movement choose DRAG_OBJECT or PUSH_OBJECT, not PICK_AND_PLACE.
- Choose PUSH_OBJECT only when the item truly needs to be pushed/nudged/moved aside: a short direct push or several push segments up to {ACTION_PATH_MAX_POINTS} points.
- Choose DRAG_OBJECT when the object specifically needs to be dragged/moved to a new place along a route while avoiding other objects' bbox. This is also table motion with a closed gripper, without grabbing.
- start for PUSH_OBJECT and DRAG_OBJECT must be the item center from observed_scene, not a bbox edge. The local compiler will replace the first path point with object.center anyway.
- start for PICK_AND_PLACE is the item center; end/target is the center of the place where the item should be put.
- PICK_AND_PLACE may be used when the item must be lifted, placed in an exact location, inside/on a container/plate, or when PUSH_OBJECT/DRAG_OBJECT will not produce the needed result.
- Target proximity to a plate/container/object does NOT itself forbid PICK_AND_PLACE: if the goal asks to put the item in/on that area, plan a normal pick/place.
- When cubes are close/clustered, you may use PUSH_OBJECT/DRAG_OBJECT if that is better, but do not block PICK_AND_PLACE only because objects are nearby.
- For PICK_AND_PLACE, the local controller smoothly opens/closes the gripper during GRAB/RELEASE; do not request abrupt gripper/speed moves in JSON.
- To save tokens and time, you may make one action with "path": [[x,y], ...] from 2 to {ACTION_PATH_MAX_POINTS} points. For PUSH_OBJECT this is one execution with several PUSH_SLIDE segments; for DRAG_OBJECT, several DRAG_SLIDE segments.
- If one straight move is enough, provide only start/end or a path with 2 points. If detour/several moves of the same object are needed, provide a path with 3-{ACTION_PATH_MAX_POINTS} points.
- If an object is already close to the target, do not move it back and forth; choose the next object or COMPLETED.
- expected_result is needed for local verification after execution.

Response format: JSON only:
{{
  "observed_scene": {{
    "scene_id": "frame_001",
    "summary": "short description in English",
    "objects": [
      {{
        "id": "obj_1",
        "type": "letter_cube|cube|object|unknown",
        "label": "T|null",
        "color": "blue|null",
        "center": [x, y],
        "bbox": [x1, y1, x2, y2],
        "height_estimate_mm": 20,
        "stack_level": 0,
        "confidence": 0.0
      }}
    ],
    "robot": {{
      "gripper_visible": false,
      "gripper_center": null,
      "gripper_state": "open|closed|unknown",
      "confidence": 0.0
    }},
    "workspace": {{
      "clear_regions": []
    }},
    "uncertainties": []
  }},
  "plan": {{
    "status": "CONTINUE|COMPLETED|BLOCKED|UNCERTAIN",
    "action_type": "{'|'.join(PLANNER_ACTION_TYPE_NAMES)}",
    "reasoning": "in English: what you see, what you do, and why",
    "action": {{
      "type": "same as action_type",
      "object_id": "obj_1|null",
      "point": [x, y],
      "start": [x, y],
      "end": [x, y],
      "target": [x, y],
      "path": [[x, y], [x, y]],
      "waypoints": [[x, y]],
      "delta_mm": {{"x": 0, "y": 0, "z": 0}},
      "target_mm": {{"x": 0, "y": 150, "z": 120}},
      "state": "open|closed",
      "gripper_angle": {ANGLE_OPEN}
    }},
    "expected_result": {{
      "object_id": "obj_1|null",
      "target_center": [x, y],
      "tolerance_px": {VERIFY_TOLERANCE_PX},
      "description": "what should change"
    }}
  }}
}}

If the goal is already completed:
{{"observed_scene": {{"objects": [], "uncertainties": []}}, "plan": {{"status": "COMPLETED", "action_type": "OBSERVE_AGAIN", "reasoning": "in English", "action": {{"type": "OBSERVE_AGAIN"}}, "expected_result": {{}}}}}}"""

# Compatibility alias for older tests/tools. Runtime uses AI_ONE_STEP_SYSTEM_PROMPT.
AI_AGENT_SYSTEM_PROMPT = AI_ONE_STEP_SYSTEM_PROMPT

ActionType = Literal[
    "PUSH_OBJECT",
    "DRAG_OBJECT",
    "PICK_AND_PLACE",
    "POINT_AT_OBJECT",
    "MOVE_ARM_RELATIVE",
    "MOVE_ARM_ABSOLUTE",
    "SET_GRIPPER",
    "GO_HOME",
    "OBSERVE_AGAIN",
]


def _coerce_ai_point(value: Any, *, length: int, field_name: str) -> Optional[List[int]]:
    if value is None or value == "null":
        return None
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{field_name} must be a list of {length} numbers")
    point = [int(round(float(item))) for item in value]
    if any(coord < AI_COORD_MIN or coord > AI_COORD_MAX for coord in point):
        raise ValueError(
            f"{field_name} coordinates must be in {AI_COORD_MIN}-{AI_COORD_MAX}: {point}"
        )
    return point


def _coerce_ai_path(value: Any, *, field_name: str) -> Optional[List[List[int]]]:
    if value is None or value == "null":
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of [x, y] points")
    if len(value) > ACTION_PATH_MAX_POINTS:
        raise ValueError(f"{field_name} must contain at most {ACTION_PATH_MAX_POINTS} points")
    return [
        _coerce_ai_point(point, length=2, field_name=f"{field_name}[{idx}]")
        for idx, point in enumerate(value)
    ]


class SceneObjectModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    type: str = "unknown"
    label: Optional[str] = None
    color: Optional[str] = None
    center: Optional[List[int]] = None
    bbox: Optional[List[int]] = None
    height_estimate_mm: int = Field(default=20, ge=0, le=OBJECT_HEIGHT_MAX_MM)
    stack_level: int = Field(default=0, ge=0, le=STACK_LEVEL_MAX)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("center", mode="before")
    @classmethod
    def validate_center(cls, value: Any) -> Optional[List[int]]:
        return _coerce_ai_point(value, length=2, field_name="center")

    @field_validator("bbox", mode="before")
    @classmethod
    def validate_bbox(cls, value: Any) -> Optional[List[int]]:
        return _coerce_ai_point(value, length=4, field_name="bbox")

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_confidence(cls, value: Any) -> float:
        parsed = float(value or 0.0)
        if 1.0 < parsed <= 100.0:
            parsed = parsed / 100.0
        return parsed


class SceneRobotModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gripper_visible: bool = False
    gripper_center: Optional[List[int]] = None
    gripper_state: str = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("gripper_center", mode="before")
    @classmethod
    def validate_gripper_center(cls, value: Any) -> Optional[List[int]]:
        return _coerce_ai_point(value, length=2, field_name="gripper_center")

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_confidence(cls, value: Any) -> float:
        parsed = float(value or 0.0)
        if 1.0 < parsed <= 100.0:
            parsed = parsed / 100.0
        return parsed


class SceneWorkspaceModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    clear_regions: List[List[int]] = Field(default_factory=list)

    @field_validator("clear_regions", mode="before")
    @classmethod
    def validate_clear_regions(cls, value: Any) -> List[List[int]]:
        if value in (None, "null"):
            return []
        if not isinstance(value, list):
            raise ValueError("clear_regions must be a list")
        regions = []
        for region in value:
            parsed = _coerce_ai_point(region, length=4, field_name="clear_region")
            if parsed is not None:
                regions.append(parsed)
        return regions


class SceneModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scene_id: str = Field(default_factory=lambda: f"frame_{int(time.time() * 1000)}")
    summary: str = ""
    objects: List[SceneObjectModel] = Field(default_factory=list)
    robot: SceneRobotModel = Field(default_factory=SceneRobotModel)
    workspace: SceneWorkspaceModel = Field(default_factory=SceneWorkspaceModel)
    uncertainties: List[str] = Field(default_factory=list)


class RobotDeltaModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    x: int = 0
    y: int = 0
    z: int = 0


class RobotTargetModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    x: int = HOME_X
    y: int = HOME_Y
    z: int = HOME_Z


class ActionPayloadModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Optional[ActionType] = None
    object_id: Optional[str] = None
    point: Optional[List[int]] = None
    start: Optional[List[int]] = None
    end: Optional[List[int]] = None
    target: Optional[List[int]] = None
    path: Optional[List[List[int]]] = None
    waypoints: Optional[List[List[int]]] = None
    delta_mm: Optional[RobotDeltaModel] = None
    target_mm: Optional[RobotTargetModel] = None
    z_push: Optional[int] = None
    z_pick: Optional[int] = None
    z_place: Optional[int] = None
    gripper_close_angle: Optional[int] = None
    gripper_angle: Optional[int] = None
    state: Optional[str] = None

    @field_validator("type", mode="before")
    @classmethod
    def validate_type(cls, value: Any) -> Optional[str]:
        if value in (None, "null"):
            return None
        return _normalize_action_type(value)

    @field_validator("point", "start", "end", "target", mode="before")
    @classmethod
    def validate_action_point(cls, value: Any) -> Optional[List[int]]:
        return _coerce_ai_point(value, length=2, field_name="action point")

    @field_validator("path", "waypoints", mode="before")
    @classmethod
    def validate_action_path(cls, value: Any) -> Optional[List[List[int]]]:
        return _coerce_ai_path(value, field_name="action path")


class ExpectedResultModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    object_id: Optional[str] = None
    target_center: Optional[List[int]] = None
    tolerance_px: int = VERIFY_TOLERANCE_PX
    description: str = ""

    @field_validator("target_center", mode="before")
    @classmethod
    def validate_target_center(cls, value: Any) -> Optional[List[int]]:
        return _coerce_ai_point(value, length=2, field_name="target_center")

    @field_validator("tolerance_px", mode="before")
    @classmethod
    def validate_tolerance(cls, value: Any) -> int:
        return max(
            VERIFY_TOLERANCE_MIN_PX,
            min(VERIFY_TOLERANCE_MAX_PX, int(value or VERIFY_TOLERANCE_PX))
        )


class ActionPlanModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["CONTINUE", "COMPLETED", "BLOCKED", "UNCERTAIN"] = "CONTINUE"
    action_type: ActionType = "OBSERVE_AGAIN"
    reasoning: str = ""
    action: ActionPayloadModel = Field(default_factory=ActionPayloadModel)
    expected_result: ExpectedResultModel = Field(default_factory=ExpectedResultModel)

    @model_validator(mode="before")
    @classmethod
    def fill_action_type(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        action = data.get("action")
        if not isinstance(action, dict):
            action = {}
            data["action"] = action
        if "action_type" not in data and "type" in action:
            data["action_type"] = action["type"]
        if "action_type" in data:
            data["action_type"] = _normalize_action_type(data["action_type"])
        if "status" in data and isinstance(data["status"], str):
            data["status"] = data["status"].upper()
        return data

    @model_validator(mode="after")
    def align_nested_action_type(self) -> "ActionPlanModel":
        if self.action.type is None:
            self.action.type = self.action_type
        return self


class AgentStepModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    observed_scene: SceneModel = Field(default_factory=SceneModel)
    plan: ActionPlanModel = Field(default_factory=ActionPlanModel)

    @model_validator(mode="before")
    @classmethod
    def accept_common_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "observed_scene" not in data:
            if "scene" in data:
                data["observed_scene"] = data["scene"]
            elif "current_scene" in data:
                data["observed_scene"] = data["current_scene"]
        if "plan" not in data:
            if "action_plan" in data:
                data["plan"] = data["action_plan"]
            elif "action" in data and "action_type" in data:
                data["plan"] = data
        return data

# ==========================================
# 4. HELPER FUNCTIONS (shared repeated code)
# ==========================================
def create_move_command(step: int, cube_id: int, action: str, 
                        x: int, y: int, z: int, 
                        gripper_angle: int) -> Dict[str, Any]:
    """
    Creates a movement command in the standard JSON format.
    
    This is a factory function: instead of repeating the dictionary everywhere,
    call this function with parameters.
    
    Args:
        step: Step number in the sequence
        cube_id: Cube ID (for tracking)
        action: Action type (PICK_HOVER, GRAB, LIFT, etc.)
        x, y, z: Coordinates in mm
        gripper_angle: Gripper angle (ANGLE_OPEN or ANGLE_CLOSE)
    
    Returns:
        Dict: Command in the format for execute_json()
    """
    return {
        "step": step,
        "cube_id": cube_id,
        "action": action,
        "coords": {"x": x, "y": y, "z": z},
        "servo": {"pin": GRIPPER_PIN, "angle": gripper_angle}
    }


def create_home_commands(start_step: int, gripper_angle: int,
                         current_x: int, current_y: int,
                         current_z: int) -> List[Dict[str, Any]]:
    """Creates a safe return home through the highest IK-safe Z."""
    current_safe_z = safe_high_z_for_xy(
        current_x, current_y, Z_HIGH, min_z=MIN_Z_MM
    )
    home_safe_z = safe_high_z_for_xy(HOME_X, HOME_Y, Z_HIGH, min_z=HOME_Z)
    travel_z = min(current_safe_z, home_safe_z)
    return [
        create_move_command(
            start_step, 0, "HOME_LIFT",
            current_x, current_y, travel_z, gripper_angle
        ),
        create_move_command(
            start_step + 1, 0, "HOME_XY",
            HOME_X, HOME_Y, travel_z, gripper_angle
        ),
        create_move_command(
            start_step + 2, 0, "HOME_Z",
            HOME_X, HOME_Y, HOME_Z, gripper_angle
        ),
    ]


def calculate_radius(x: int, y: int) -> float:
    """
    Calculates the distance from the robot base to point (x, y).
    
    Formula: r = sqrt(x^2 + y^2)
    
    Used to check whether the point is within reach.
    
    Args:
        x: X coordinate in mm
        y: Y coordinate in mm
    
    Returns:
        float: Radius (distance) in mm
    """
    return math.sqrt(x**2 + y**2)


def _freenove_sides_to_angle(a: float, b: float, c: float) -> float:
    denominator = abs(2 * b * c)
    if denominator <= 0.0:
        raise ValueError("invalid IK triangle denominator")
    cos_a = (b * b + c * c - a * a) / denominator
    if cos_a < -1.0 or cos_a > 1.0:
        raise ValueError(f"invalid IK triangle cos={cos_a:.3f}")
    return math.degrees(math.acos(cos_a))


def freenove_ik_angles(x: float, y: float, z: float) -> Tuple[float, float, float, float]:
    """Mirror Server/Code/arm.py coordinateToAngle() for safety validation."""
    angle0 = math.degrees(math.atan2(y, x))
    d_plane = abs(math.sqrt(x * x + y * y))
    d1_plane = d_plane - FREENOVE_IK_CLAMP_LENGTH_MM
    z_height = (
        z
        - FREENOVE_IK_ORIGINAL_HEIGHT_MM
        - FREENOVE_IK_GROUND_HEIGHT_MM
        + FREENOVE_IK_PEN_HEIGHT_MM
    )
    d_hypotenuse = math.sqrt(d1_plane * d1_plane + z_height * z_height)
    angle1 = _freenove_sides_to_angle(
        FREENOVE_IK_L2_MM,
        FREENOVE_IK_L1_MM,
        d_hypotenuse,
    )
    angle2 = math.degrees(math.atan2(abs(z_height), d1_plane))
    if z_height > 0:
        angle3 = angle1 + angle2
    else:
        angle3 = angle1 - angle2
    angle4 = 180 - (2 * angle1)
    angle5 = 180 - (angle3 + angle4)
    limit_angle = 180 - angle3 - angle5
    return angle0, angle3, angle5, limit_angle


def check_freenove_ik_pose(x: float, y: float, z: float) -> Tuple[bool, str]:
    if not FREENOVE_IK_SAFETY_CHECK:
        return True, "OK"
    try:
        angle0, angle2, angle3, limit_angle = freenove_ik_angles(x, y, z)
    except Exception as e:
        return False, f"Freenove IK failed: {e}"

    errors = []
    margin = max(0.0, FREENOVE_IK_LIMIT_MARGIN_DEG)
    a1_min = FREENOVE_IK_LIMIT_A1_MIN + margin
    a1_max = FREENOVE_IK_LIMIT_A1_MAX - margin
    a2_min = FREENOVE_IK_LIMIT_A2_MIN + margin
    a2_max = FREENOVE_IK_LIMIT_A2_MAX - margin
    a3_min = FREENOVE_IK_LIMIT_A3_MIN + margin
    a3_max = FREENOVE_IK_LIMIT_A3_MAX - margin

    if not (a1_min < limit_angle < a1_max):
        errors.append(
            f"link angle {limit_angle:.1f} not in "
            f"({a1_min:.0f},{a1_max:.0f})"
        )
    if not (a2_min < angle2 < a2_max):
        errors.append(
            f"motor2 angle {angle2:.1f} not in "
            f"({a2_min:.0f},{a2_max:.0f})"
        )
    if not (a3_min < angle3 < a3_max):
        errors.append(
            f"motor3 angle {angle3:.1f} not in "
            f"({a3_min:.0f},{a3_max:.0f})"
        )
    if errors:
        return (
            False,
            f"Freenove IK limit at X{x:.0f} Y{y:.0f} Z{z:.0f}: "
            + "; ".join(errors)
            + f" (base={angle0:.1f})"
        )
    return True, "OK"


def safe_high_z_for_xy(x: int, y: int, desired_z: int = Z_HIGH,
                       min_z: int = MIN_Z_MM) -> int:
    """
    Return the highest Z<=desired_z that Freenove IK accepts for this XY.
    If none is found, return desired_z and let SafetyValidator reject the pose.
    """
    desired = int(round(desired_z))
    lower = int(round(min_z))
    if not FREENOVE_IK_SAFETY_CHECK:
        return desired
    ok, _ = check_freenove_ik_pose(x, y, desired)
    if ok:
        return desired
    for z in range(desired - 1, lower - 1, -1):
        ok, _ = check_freenove_ik_pose(x, y, z)
        if ok:
            return z
    return desired


def estimate_move_duration(is_real_mode: bool,
                           start: Tuple[int, int, int],
                           end: Tuple[int, int, int]) -> float:
    """Estimates movement wait time from distance and MOVE_SPEED."""
    if not is_real_mode:
        return SIM_MOVE_WAIT_SECONDS
    distance = math.sqrt(
        (end[0] - start[0]) ** 2 +
        (end[1] - start[1]) ** 2 +
        (end[2] - start[2]) ** 2
    )
    speed_mm_per_sec = max(REAL_MOVE_MM_PER_SECOND, 1.0)
    return max(
        REAL_MOVE_MIN_WAIT_SECONDS,
        (distance / speed_mm_per_sec) * REAL_MOVE_DURATION_SCALE + MOVE_WAIT_MARGIN_SECONDS
    )


def get_sleep_duration(is_real_mode: bool, action_type: str) -> float:
    """
    Returns pause duration depending on mode and action type.
    
    In real mode, the code must wait while the robot physically moves.
    In simulation, use minimal pauses for fast testing.
    
    Args:
        is_real_mode: True if connected to the real robot
        action_type: "move" for motion, "servo" for the gripper
    
    Returns:
        float: Pause duration in seconds
    """
    if is_real_mode:
        return REAL_MOVE_MIN_WAIT_SECONDS if action_type == "move" else REAL_SERVO_WAIT_SECONDS
    else:
        return SIM_MOVE_WAIT_SECONDS if action_type == "move" else SIM_SERVO_WAIT_SECONDS


# ==========================================
# 5. SAFETY VALIDATOR
# ==========================================
@dataclass
class SafetyCheckResult:
    """Coordinate safety check result."""
    is_safe: bool
    message: str
    radius: float = 0.0


class CameraFrameError(RuntimeError):
    """The camera could not provide a fresh frame after several attempts."""


@dataclass
class RobotState:
    """
    Software estimate of the arm position.

    This is not encoder feedback. This is the commanded pose: the last position
    that Python successfully sent to the controller. After home/calibration
    this is enough for relative moves such as "20 mm forward".
    """
    commanded_x: int = HOME_X
    commanded_y: int = HOME_Y
    commanded_z: int = HOME_Z
    gripper_angle: int = ANGLE_OPEN
    homed: bool = False
    source: str = "commanded_estimate"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "commanded_pose_mm": {
                "x": self.commanded_x,
                "y": self.commanded_y,
                "z": self.commanded_z,
            },
            "gripper_angle": self.gripper_angle,
            "holding_object": False,
            "between_agent_steps_gripper_is_empty": True,
            "holding_note": (
                "Do not infer object-in-hand from gripper angle or image overlap; "
                "each agent step starts empty-handed."
            ),
            "homed": self.homed,
            "source": self.source,
        }


class SafetyValidator:
    """
    Checks coordinate safety before sending them to the robot.
    
    Four types of checks:
    1. Radius is not too small (the robot will not hit itself)
    2. Radius is not too large (within reach)
    3. Z height is not too low (will not hit the table)
    4. Z height is not too high (will not hit mechanical limits/camera)
    
    Usage example:
        validator = SafetyValidator()
        result = validator.check(x=100, y=150, z=100)
        if not result.is_safe:
            print(f"UNSAFE: {result.message}")
    """
    
    def __init__(self, 
                 min_radius: int = MIN_RADIUS_MM,
                 max_radius: int = MAX_RADIUS_MM,
                 min_z: int = MIN_Z_MM,
                 max_z: int = ROBOT_Z_MAX_MM):
        """
        Initializes the validator with safety bounds.
        
        Args:
            min_radius: Minimum distance from the base (mm)
            max_radius: Maximum distance from the base (mm)
            min_z: Minimum Z height (mm)
            max_z: Maximum Z height (mm)
        """
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.min_z = min_z
        self.max_z = max_z
    
    def check(self, x: int, y: int, z: int) -> SafetyCheckResult:
        """
        Checks one point for safety.
        
        Args:
            x, y, z: Coordinates in mm
        
        Returns:
            SafetyCheckResult: Result with is_safe, message, radius
        """
        errors = []
        radius = calculate_radius(x, y)
        
        # Check 1: Too close to the base
        if radius < self.min_radius:
            errors.append(
                f"Radius {radius:.0f}mm < min {self.min_radius}mm (too close to the base)"
            )
        
        # Check 2: Out of reach
        if radius > self.max_radius:
            errors.append(
                f"Radius {radius:.0f}mm > max {self.max_radius}mm (out of reach)"
            )
        
        # Check 3: Too low
        if z < self.min_z:
            errors.append(
                f"Z={z}mm < min {self.min_z}mm (risk of hitting the table)"
            )

        # Check 4: Too high
        if z > self.max_z:
            errors.append(
                f"Z={z}mm > max {self.max_z}mm (risk of hitting a mechanical limit/camera)"
            )

        ik_ok, ik_reason = check_freenove_ik_pose(x, y, z)
        if not ik_ok:
            errors.append(ik_reason)
        
        if errors:
            return SafetyCheckResult(
                is_safe=False,
                message="; ".join(errors),
                radius=radius
            )
        
        return SafetyCheckResult(is_safe=True, message="OK", radius=radius)
    
    def check_command(self, cmd: Dict) -> SafetyCheckResult:
        """Checks a command with coords."""
        if cmd.get('action') == 'SET_GRIPPER':
            return SafetyCheckResult(is_safe=True, message="OK", radius=0.0)
        return self.check(
            cmd['coords']['x'],
            cmd['coords']['y'],
            cmd['coords']['z']
        )
    
    def check_path(self, commands: List[Dict]) -> Tuple[bool, List[str]]:
        """
        Checks the whole path for safety.
        
        Args:
            commands: Command list
        
        Returns:
            Tuple[bool, List[str]]: (all_safe, error_list)
        """
        errors = []
        for cmd in commands:
            result = self.check_command(cmd)
            if not result.is_safe:
                errors.append(
                    f"Step {cmd['step']} ({cmd.get('action', 'MOVE')}): {result.message}"
                )
        
        return len(errors) == 0, errors


# Global validator (usable everywhere)
safety_validator = SafetyValidator()

# Async OpenAI client for agent mode (initialized lazily)
_async_ai_client: Optional[AsyncOpenAI] = None


def _get_async_client() -> AsyncOpenAI:
    """Returns (or creates) the async OpenAI client for OpenRouter."""
    global _async_ai_client
    if not AI_API_KEY:
        raise ValueError("Missing AI_API_KEY in environment variables")
    if _async_ai_client is None:
        _async_ai_client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=AI_API_KEY,
        )
    return _async_ai_client


# ==========================================
# 6. ROBOT CONTROLLER
# ==========================================
class RobotController:
    """
    Manages the connection and commands to the robot.
    
    Supports two modes:
    1. ONLINE: Real TCP connection to Raspberry Pi
    2. SIMULATION: Command logging without real execution
    
    Communication protocol:
    - Motion commands: "G0 X100 Y200 Z150 F2000\\r\\n"
    - Servo commands: "S9 I0 A90\\r\\n"
    - Calibration: "S8 E0", "S10 F1"
    
    Usage example:
        robot = RobotController()
        if robot.connect():
            robot.startup_routine()
            robot.execute_json(commands)
        robot.close()
    """
    
    def __init__(self):
        """Initializes the controller without a connection."""
        self.sock: Optional[socket.socket] = None
        self.state = RobotState()
        self.execution_lock = threading.Lock()
    
    @property
    def is_real_mode(self) -> bool:
        """Whether the real robot is connected."""
        return self.sock is not None
    
    def connect(self) -> bool:
        """
        Attempts a TCP connection to the robot.
        
        If connection fails, switches to simulation mode.
        Connection timeout: 2 seconds.
        
        Returns:
            bool: True if connected, False for simulation
        """
        try:
            log.info(f"📡 Connecting to {RASPBERRY_IP}:{PORT}...")
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(2)
            self.sock.connect((RASPBERRY_IP, PORT))
            log.info("✅ ROBOT CONNECTED! (online mode)")
            return True
        except socket.error as e:
            log.info(f"⚠️ Could not connect: {e}")
            log.info("🔄 Enabling SIMULATION mode (offline)")
            if self.sock:
                try:
                    self.sock.close()
                except socket.error:
                    pass
            self.sock = None
            return False

    def _drop_socket(self) -> None:
        """Closes a broken socket and switches the controller to simulation/offline state."""
        if self.sock:
            try:
                self.sock.close()
            except socket.error:
                pass
            finally:
                self.sock = None
    
    def send_raw(self, command: str) -> bool:
        """
        Sends a raw command to the robot.
        
        Format: command + "\\r\\n" (carriage return + newline)
        
        Args:
            command: G-code or another command
        
        Returns:
            bool: True if sent successfully
        """
        if self.sock:
            try:
                full_command = command + "\r\n"
                self.sock.send(full_command.encode('utf-8'))
                time.sleep(COMMAND_SEND_PAUSE_SECONDS)
                return True
            except socket.error as e:
                log.error(f"❌ Send error: {e}")
                self._drop_socket()
                log.error("🔌 Socket dropped. The controller no longer considers the robot ONLINE.")
                return False
        else:
            # Simulation mode: only log
            log.debug(f"[SIM] Command: {command}")
            return True

    def _send_gripper_angle(self, pin: int, angle: int, *, gradual: bool = False) -> bool:
        """Sends the gripper angle; for GRAB/RELEASE in real mode, moves the servo smoothly."""
        angle = int(angle)
        if angle < 0:
            return self.send_raw(f"S9 I{pin} A{angle}")

        use_gradual = (
            gradual
            and self.is_real_mode
            and GRIPPER_GRADUAL_STEP_DEGREES > 0
        )
        if not use_gradual:
            if not self.send_raw(f"S9 I{pin} A{angle}"):
                return False
            self.state.gripper_angle = angle
            time.sleep(get_sleep_duration(self.is_real_mode, "servo"))
            return True

        current = int(self.state.gripper_angle)
        if current == angle:
            angles = [angle]
        else:
            step = max(1, abs(GRIPPER_GRADUAL_STEP_DEGREES))
            direction = 1 if angle > current else -1
            angles = list(range(current + direction * step, angle, direction * step))
            angles.append(angle)

        log.info(
            f"🤏 Smooth gripper: {current}° → {angle}° "
            f"({len(angles)} servo step, pause={GRIPPER_GRADUAL_STEP_WAIT_SECONDS}s)"
        )
        for next_angle in angles:
            if not self.send_raw(f"S9 I{pin} A{next_angle}"):
                return False
            self.state.gripper_angle = next_angle
            time.sleep(GRIPPER_GRADUAL_STEP_WAIT_SECONDS)
        time.sleep(get_sleep_duration(self.is_real_mode, "servo"))
        return True
    
    def startup_routine(self) -> None:
        """
        Runs the initial robot calibration.
        
        Sequence:
        1. S8 E0 - Enable motors
        2. Pause 1 sec
        3. S10 F1 - Axis calibration
        4. Pause 12 sec (robot moves to home)
        
        In simulation mode: logging only.
        """
        if not self.sock:
            log.info("🔧 [SIM] Calibration (virtual)...")
            self.mark_home(homed=True)
            return
        
        log.info("🔧 Robot calibration...")
        self.send_raw("S8 E0")  # Enable motors
        time.sleep(STARTUP_ENABLE_MOTORS_WAIT_SECONDS)
        self.send_raw("S10 F1")  # Start calibration
        time.sleep(STARTUP_CALIBRATION_WAIT_SECONDS)
        self.mark_home(homed=True)
        log.info("✅ Calibration complete.")

    def mark_home(self, homed: bool = True) -> None:
        """Updates software state after home/calibration."""
        self.state.commanded_x = HOME_X
        self.state.commanded_y = HOME_Y
        self.state.commanded_z = HOME_Z
        self.state.homed = homed
        self.state.source = "commanded_estimate"

    def open_gripper(self) -> None:
        """Opens the gripper to ANGLE_OPEN regardless of current state."""
        if self._send_gripper_angle(GRIPPER_PIN, ANGLE_OPEN, gradual=False):
            time.sleep(GRIPPER_OPEN_WAIT_SECONDS)
            log.info(f"🤏 Gripper opened (ANGLE_OPEN={ANGLE_OPEN}°)")
        else:
            log.warning("⚠️ Could not open the gripper")

    def exercise_gripper_before_mission(self) -> None:
        """
        Once before a mission, physically moves the gripper and returns it to the previous
        commanded angle. This does not move the XYZ axes; it only checks/wakes the servo.
        """
        if not GRIPPER_PRE_MISSION_EXERCISE:
            return

        start_angle = int(self.state.gripper_angle)
        sequence = [ANGLE_OPEN, ANGLE_CLOSE, ANGLE_OPEN]
        if start_angle != ANGLE_OPEN:
            sequence.append(start_angle)

        log.info(
            "🤏 PRE-MISSION gripper exercise: "
            f"open → close → open → return {start_angle}°"
        )
        for angle in sequence:
            if not self._send_gripper_angle(GRIPPER_PIN, angle, gradual=True):
                log.warning("⚠️ PRE-MISSION gripper exercise failed")
                return
            time.sleep(max(0.0, GRIPPER_EXERCISE_WAIT_SECONDS))

    def go_home_safely(self) -> bool:
        """Returns the arm home through a safe height."""
        commands = create_home_commands(
            0,
            self.state.gripper_angle,
            self.state.commanded_x,
            self.state.commanded_y,
            self.state.commanded_z,
        )
        ok = self.execute_json(commands, validate_safety=True, return_home=False)
        if ok:
            self.wait_after_home_arrival()
            self.mark_home(homed=True)
        return ok

    def wait_after_home_arrival(self) -> None:
        """Gives the real arm time to physically finish HOME before camera/AI."""
        if not self.is_real_mode:
            return
        wait_s = max(0.0, HOME_ARRIVAL_SETTLE_SECONDS)
        if wait_s <= 0.0:
            return
        log.info(f"🏠 HOME ARRIVAL: waiting {wait_s:.1f}s before the next frame/AI")
        time.sleep(wait_s)

    def execute_json(self, commands: List[Dict], 
                     validate_safety: bool = True,
                     return_home: bool = True) -> bool:
        """
        Executes a sequence of commands.
        
        Each command contains:
        - coords: {x, y, z} - coordinates in mm
        - servo: {pin, angle} - gripper parameters
        - action: action type for logging
        
        Args:
            commands: List of commands to execute
            validate_safety: Whether to check safety (default True)
            return_home: Whether to return the arm to HOME after the sequence
        
        Returns:
            bool: True if all commands were executed
        """
        if not commands:
            log.warning("⚠️ Empty command list")
            return True
        
        # Safety check (if enabled)
        if validate_safety:
            is_safe, errors = safety_validator.check_path(commands)
            if not is_safe:
                log.error("🛑 UNSAFE PATH! Execution canceled:")
                for err in errors:
                    log.error(f"   {err}")
                return False
        
        log.info(f"\n🚀 STARTING MISSION ({len(commands)} steps)...")
        
        for cmd in commands:
            step = cmd['step']
            action = cmd.get('action', 'MOVE')
            x, y, z = cmd['coords']['x'], cmd['coords']['y'], cmd['coords']['z']
            pin, angle = cmd['servo']['pin'], cmd['servo']['angle']
            
            # Logging with mode marker
            prefix = "🤖 [REAL]" if self.is_real_mode else "👻 [SIM]"
            log.info(f"{prefix} Step {step} ({action}): X{x} Y{y} Z{z} | Gripper: {angle}°")

            if action == 'SET_GRIPPER':
                if not self._send_gripper_angle(pin, angle, gradual=False):
                    return False
                continue
            
            # Sending movement command
            prev_pose = (
                self.state.commanded_x,
                self.state.commanded_y,
                self.state.commanded_z,
            )
            if not self.send_raw(f"G0 X{x} Y{y} Z{z} F{MOVE_SPEED}"):
                return False
            self.state.commanded_x = x
            self.state.commanded_y = y
            self.state.commanded_z = z
            self.state.source = "commanded_estimate"
            time.sleep(estimate_move_duration(self.is_real_mode, prev_pose, (x, y, z)))
            
            # Sending gripper command. For pick-and-place GRAB/RELEASE
            # move the servo gradually to avoid hitting the cube with an abrupt 90-degree jump.
            gradual_gripper = action in ('GRAB', 'RELEASE')
            if not self._send_gripper_angle(pin, angle, gradual=gradual_gripper):
                return False
            
            # After GRAB, keep the last A0 command active until RELEASE.
            # A-1 on the Freenove server is not a reliable "relax" in this protocol:
            # it confuses the real gripper state and can break cube transfer.
            if action == 'GRAB':
                time.sleep(GRAB_SETTLE_SECONDS)
        
        # Return home
        if return_home:
            log.info(f"🏁 Mission finished. Returning safely: X{HOME_X} Y{HOME_Y} Z{HOME_Z}")
            return self.go_home_safely()
        
        return True
    
    def close(self) -> None:
        """Closes the robot connection."""
        if self.sock:
            try:
                self.sock.close()
                log.info("🔌 Connection closed")
            except socket.error:
                pass
            finally:
                self.sock = None


# ==========================================
# 7. COMPUTER VISION SYSTEM
# ==========================================
class VisionSystem:
    """
    Handles camera calibration and coordinate conversion.
    
    Calibration:
    - The user clicks the 4 corners of the A4 sheet on screen
    - The system calculates the perspective transform matrix
    - This matrix is used to align the image
    
    Coordinate conversion:
    AI (0-1000) → Screen Pixels → Warped Pixels → Robot MM
    
    Parallax correction:
    The camera is not exactly above the table, so objects at
    the image edges are shifted. The K_X and K_Y coefficients
    compensate for this shift.
    """
    
    def __init__(self):
        """Initializes the vision system without calibration."""
        # Calibration points (A4 corners on screen)
        self.calibration_points: List[List[int]] = []
        # Perspective transform matrix (3x3)
        self.matrix: Optional[np.ndarray] = None
        # Inverse matrix (cached so it is not recalculated each time)
        self.matrix_inv: Optional[np.ndarray] = None
        
        # Scale factor: pixels per centimeter
        # 20 px/cm gives reasonable accuracy without a large image
        self.scale_factor = VISION_SCALE_FACTOR
        
        # Dimensions of the aligned image in pixels
        self.cols_warp = int(A4_WIDTH_CM * self.scale_factor)  # 594 px
        self.rows_warp = int(A4_HEIGHT_CM * self.scale_factor)  # 420 px
    
    def add_point(self, x: int, y: int) -> int:
        """
        Adds a calibration point.
        
        Point order:
        1. Top-left A4 corner
        2. Top-right A4 corner
        3. Bottom-left A4 corner
        4. Bottom-right A4 corner
        
        Args:
            x, y: Click coordinates in screen pixels
        
        Returns:
            int: Number of added points (1-4)
        """
        if len(self.calibration_points) < 4:
            self.calibration_points.append([x, y])
            log.info(f"📍 Point {len(self.calibration_points)}/4: ({x}, {y})")
            
            if len(self.calibration_points) == 4:
                self._calculate_matrix()
        
        return len(self.calibration_points)

    def set_calibration_points(self, points: List[List[int]]) -> None:
        """
        Sets all 4 calibration points at once.

        Runtime order follows the original working code: TL, TR, BL, BR.
        ArUco is converted from its polygon order before being written here.
        """
        if len(points) != 4:
            raise ValueError("Calibration requires exactly 4 points ordered TL,TR,BL,BR")
        parsed: List[List[int]] = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Calibration point must be [x, y]")
            parsed.append([int(round(float(point[0]))), int(round(float(point[1])))])
        self.calibration_points = parsed
        self._calculate_matrix()
    
    def _calculate_matrix(self) -> None:
        """
        Calculates the perspective transform matrix.
        
        Uses cv2.getPerspectiveTransform():
        - Input: 4 screen points (A4 corners as seen by the camera)
        - Output: 4 points of the aligned rectangle (ideal A4)
        
        Result: a 3x3 matrix for cv2.warpPerspective()
        """
        # Source points (as seen by the camera, possibly skewed)
        pts_source = np.float32(self.calibration_points)
        
        # Destination points (ideal rectangle)
        pts_dest = np.float32([
            [0, 0],                           # Top left
            [self.cols_warp, 0],              # Top right
            [0, self.rows_warp],              # Bottom left
            [self.cols_warp, self.rows_warp]  # Bottom right
        ])
        
        self.matrix = cv2.getPerspectiveTransform(pts_source, pts_dest)
        self.matrix_inv = np.linalg.inv(self.matrix)
        log.info("📐 Calibration matrix calculated!")
    
    def get_screen_pixel_from_ai(self, ai_x: int, ai_y: int) -> Tuple[int, int]:
        """
        Converts AI coordinates (0-1000) to screen pixels.
        
        AI provides normalized coordinates from 0 to 1000.
        We need to convert them back to screen pixels,
        to show the user and generate a path.
        
        Algorithm:
        1. AI (0-1000) → Warped pixels (scaling)
        2. Warped pixels → Screen pixels (matrix inversion)
        
        Args:
            ai_x: X coordinate from AI (0-1000)
            ai_y: Y coordinate from AI (0-1000)
        
        Returns:
            Tuple[int, int]: (x, y) in screen pixels
        """
        if self.matrix is None:
            return 0, 0
        
        # Step 1: AI → Warped (proportional scaling)
        warp_x = (ai_x / 1000.0) * self.cols_warp
        warp_y = (ai_y / 1000.0) * self.rows_warp
        
        # Step 2: Warped → Screen (through the cached inverse matrix)
        point = np.array([[[warp_x, warp_y]]], dtype=np.float32)
        original = cv2.perspectiveTransform(point, self.matrix_inv)
        
        return int(original[0][0][0]), int(original[0][0][1])
    
    def convert_coords(self, u: float, v: float) -> Tuple[int, int]:
        """
        Converts warped pixels to robot coordinates (mm).
        
        This is the most important function! This is where all the work happens:
        1. Find the offset from the A4 center (in pixels)
        2. Convert pixels to centimeters
        3. Convert centimeters to millimeters
        4. Account for the A4 position relative to the robot base
        5. Account for gripper length
        6. Apply parallax correction
        7. Add global offsets OFFSET_X, OFFSET_Y
        
        Robot coordinate system:
        - X: left (+) / right (-) from center
        - Y: forward from the base
        - Z: up
        
        Args:
            u: X coordinate in warped pixels
            v: Y coordinate in warped pixels
        
        Returns:
            Tuple[int, int]: (x, y) robot coordinates in mm
        """
        # A4 center in warped pixels
        cx_a4 = self.cols_warp / 2  # 297 px
        cy_a4 = self.rows_warp / 2  # 210 px
        
        # Offset from center (in pixels)
        # In this physical setup, A4/camera Y and robot Y have the same direction:
        # lower in the image -> larger robot Y.
        dist_px_x = u - cx_a4
        dist_px_y = v - cy_a4
        
        # Convert to centimeters
        cam_x_cm = dist_px_x / self.scale_factor
        cam_y_cm = dist_px_y / self.scale_factor
        
        # Convert to millimeters and account for the A4 position
        real_robot_x = cam_x_cm * 10
        real_robot_y = BASE_TO_A4_CENTER_MM + (cam_y_cm * 10)
        
        # Account for gripper length
        # The gripper hangs forward from the Z axis, so subtract its length
        wrist_x = real_robot_x
        wrist_y = real_robot_y - GRIPPER_LENGTH_MM
        
        # === PARALLAX CORRECTION ===
        # The farther from center, the more the camera lies
        delta_x = wrist_x  # X offset from axis
        delta_y = wrist_y - BASE_TO_A4_CENTER_MM  # Y offset from center
        
        # Apply correction coefficients
        correction_x = delta_x * PARALLAX_K_X
        correction_y = delta_y * PARALLAX_K_Y
        
        # Final coordinates.
        # The physical Freenove X axis in this setup is opposite to camera/A4 X:
        # an object on the left in the image should move to robot +X, not -X.
        final_x = round(-(wrist_x - correction_x) + OFFSET_X)
        final_y = round(wrist_y - correction_y + OFFSET_Y)
        
        return final_x, final_y
    
    def get_mouse_real_coords(self, mx: int, my: int) -> Tuple[int, int]:
        """
        Converts mouse coordinates to robot coordinates.
        
        Used for the HUD: shows real coordinates
        under the mouse cursor.
        
        Args:
            mx, my: Mouse coordinates on screen
        
        Returns:
            Tuple[int, int]: Robot coordinates (mm)
        """
        if self.matrix is None:
            return 0, 0
        
        # Screen → Warped
        mouse_pt = np.array([[[mx, my]]], dtype=np.float32)
        warped_pt = cv2.perspectiveTransform(mouse_pt, self.matrix)
        
        # Warped → Robot
        return self.convert_coords(warped_pt[0][0][0], warped_pt[0][0][1])

    def _screen_path_to_robot_points(self, path_points: List[List[int]]) -> List[Tuple[int, int]]:
        """Converts a screen-pixel path to robot XY points through the calibration matrix."""
        if self.matrix is None or not path_points:
            return []
        pts_array = np.float32(path_points).reshape(-1, 1, 2)
        warped_pts = cv2.perspectiveTransform(pts_array, self.matrix)
        return [
            self.convert_coords(pt[0][0], pt[0][1])
            for pt in warped_pts
        ]
    
    def generate_path(self, path_points: List[List[int]], 
                      cube_id: int, start_step: int,
                      z_pick: Optional[int] = None,
                      z_place: Optional[int] = None,
                      gripper_close_angle: Optional[int] = None) -> Tuple[List[Dict], int]:
        """
        Generates a full Pick & Place command sequence.
        
        From a simple path [point1, point2, ...], generates
        a professional movement sequence:
        
        For the first point (PICK):
        1. PICK_HOVER - move above the object
        2. PICK_DOWN - descend
        3. GRAB - grab (close the gripper)
        4. LIFT - lift
        
        For intermediate points (WAYPOINTS):
        5. WAYPOINT - fly through the point
        
        For the last point (PLACE):
        6. PLACE_HOVER - move above the place
        7. PLACE_DOWN - descend
        8. RELEASE - release (open the gripper)
        9. RETRACT - retract
        
        Args:
            path_points: List of points [[x,y], ...] in screen pixels
            cube_id: Cube ID for tracking
            start_step: Starting step number
        
        Returns:
            Tuple[List[Dict], int]: (command_list, next_step_number)
        """
        robot_points = self._screen_path_to_robot_points(path_points)
        if not robot_points:
            return [], start_step
        
        commands = []
        step = start_step
        _z_pick = z_pick if z_pick is not None else Z_PICK
        _z_place = z_place if z_place is not None else Z_PLACE
        _grip_close = gripper_close_angle if gripper_close_angle is not None else ANGLE_CLOSE

        for i, (rx, ry) in enumerate(robot_points):
            if i == 0:
                hover_z = safe_high_z_for_xy(rx, ry, Z_HIGH, min_z=_z_pick)
                # === FIRST POINT: PICK (grab) ===
                # 1. Move above the object
                commands.append(create_move_command(
                    step, cube_id, "PICK_HOVER", rx, ry, hover_z, ANGLE_OPEN
                ))
                step += 1
                
                # 2. Descend to the object
                commands.append(create_move_command(
                    step, cube_id, "PICK_DOWN", rx, ry, _z_pick, ANGLE_OPEN
                ))
                step += 1
                
                # 3. Grab (close the gripper)
                commands.append(create_move_command(
                    step, cube_id, "GRAB", rx, ry, _z_pick, _grip_close
                ))
                step += 1
                
                # 4. Lift with the object
                commands.append(create_move_command(
                    step, cube_id, "LIFT", rx, ry, hover_z, _grip_close
                ))
                step += 1
                
            elif i == len(robot_points) - 1:
                hover_z = safe_high_z_for_xy(rx, ry, Z_HIGH, min_z=_z_place)
                # === LAST POINT: PLACE (placement) ===
                # 5. Move above the place
                commands.append(create_move_command(
                    step, cube_id, "PLACE_HOVER", rx, ry, hover_z, _grip_close
                ))
                step += 1
                
                # 6. Descend
                commands.append(create_move_command(
                    step, cube_id, "PLACE_DOWN", rx, ry, _z_place, _grip_close
                ))
                step += 1
                
                # 7. Release (open the gripper)
                commands.append(create_move_command(
                    step, cube_id, "RELEASE", rx, ry, _z_place, ANGLE_OPEN
                ))
                step += 1
                
                # 8. Retract
                commands.append(create_move_command(
                    step, cube_id, "RETRACT", rx, ry, hover_z, ANGLE_OPEN
                ))
                step += 1
                
            else:
                hover_z = safe_high_z_for_xy(
                    rx, ry, Z_HIGH, min_z=max(_z_pick, _z_place)
                )
                # === INTERMEDIATE POINTS: WAYPOINTS ===
                commands.append(create_move_command(
                    step, cube_id, "WAYPOINT", rx, ry, hover_z, _grip_close
                ))
                step += 1
        
        return commands, step
    
    def generate_push_path(self, path_points: List[List[int]],
                           cube_id: int, start_step: int,
                           z_push: Optional[int] = None,
                           action_prefix: str = "PUSH") -> Tuple[List[Dict], int]:
        """
        Generates a command sequence for PUSH/DRAG movement of an item on the table.
        
        Instead of Pick & Place (lift -> carry -> place),
        PUSH/DRAG moves the item along the table surface with the edge of the closed gripper.
        
        This is faster and more reliable when a cube needs to be shifted a short distance
        or when grabbing is not needed (for example, alignment).
        
        Sequence:
        1. *_HOVER  — move above the start point
        2. *_DOWN   — descend to cube level (gripper closed)
        3. *_SLIDE  — horizontal motion through all route points (the cube moves)
        4. *_RETRACT — lift away from the cube
        
        The gripper is closed the whole time: we push with the end of the gripper.
        
        Args:
        path_points: [[start_x, start_y], ..., [end_x, end_y]] in screen pixels
            cube_id: Cube ID for logging
            start_step: Starting step number
            z_push: Push height (mm). Default: Z_PUSH.
            action_prefix: PUSH or DRAG for local step names.
        
        Returns:
            Tuple[List[Dict], int]: (command_list, next_step_number)
        """
        robot_points = self._screen_path_to_robot_points(path_points)
        if len(robot_points) < 2:
            return [], start_step
        
        _z_push = z_push if z_push is not None else Z_PUSH
        prefix = str(action_prefix or "PUSH").upper()
        rx_s, ry_s = robot_points[0]
        rx_e, ry_e = robot_points[-1]
        
        commands = []
        step = start_step
        hover_start_z = safe_high_z_for_xy(rx_s, ry_s, Z_HIGH, min_z=_z_push)
        hover_end_z = safe_high_z_for_xy(rx_e, ry_e, Z_HIGH, min_z=_z_push)
        
        # 1. Move above the start point (gripper closed: we will push with the end)
        commands.append(create_move_command(
            step, cube_id, f"{prefix}_HOVER", rx_s, ry_s, hover_start_z, ANGLE_CLOSE
        ))
        step += 1
        
        # 2. Descend to cube level
        commands.append(create_move_command(
            step, cube_id, f"{prefix}_DOWN", rx_s, ry_s, _z_push, ANGLE_CLOSE
        ))
        step += 1
        
        # 3. Horizontal motion: push the cube through all intermediate points
        for rx, ry in robot_points[1:]:
            commands.append(create_move_command(
                step, cube_id, f"{prefix}_SLIDE", rx, ry, _z_push, ANGLE_CLOSE
            ))
            step += 1
        
        # 4. Lift up
        commands.append(create_move_command(
            step, cube_id, f"{prefix}_RETRACT", rx_e, ry_e, hover_end_z, ANGLE_CLOSE
        ))
        step += 1
        
        return commands, step

    def generate_point_path(self, point: List[int],
                            cube_id: int, start_step: int,
                            z_point: Optional[int] = None) -> Tuple[List[Dict], int]:
        """
        Generates a short "point" action: move above, descend to one point,
        then lift back up. There is no horizontal motion at low height.
        """
        robot_points = self._screen_path_to_robot_points([point] if point else [])
        if not robot_points:
            return [], start_step

        rx, ry = robot_points[0]
        _z_point = z_point if z_point is not None else Z_POINT
        hover_z = safe_high_z_for_xy(rx, ry, Z_HIGH, min_z=_z_point)

        commands = []
        step = start_step

        commands.append(create_move_command(
            step, cube_id, "POINT_HOVER", rx, ry, hover_z, ANGLE_CLOSE
        ))
        step += 1

        commands.append(create_move_command(
            step, cube_id, "POINT_DOWN", rx, ry, _z_point, ANGLE_CLOSE
        ))
        step += 1

        commands.append(create_move_command(
            step, cube_id, "POINT_RETRACT", rx, ry, hover_z, ANGLE_CLOSE
        ))
        step += 1

        return commands, step
    
    def reset(self) -> None:
        """Resets calibration."""
        self.calibration_points = []
        self.matrix = None
        self.matrix_inv = None
        log.info("🔄 Calibration reset")


# ==========================================
# 8. AI BRAIN
# ==========================================
def crop_a4_from_image(image: np.ndarray, 
                       points: List[List[int]]) -> np.ndarray:
    """
    Crops and aligns the A4 area from the image.
    
    Why is this needed?
    - AI receives only the relevant area (table with cubes)
    - The image is aligned (no perspective distortion)
    - Smaller size = faster processing
    
    Args:
        image: Original camera image
        points: 4 calibration points [[x,y], ...]
    
    Returns:
        np.ndarray: Aligned A4 area image
    """
    if len(points) != 4:
        return image
    
    # Scale for the AI crop does not have to match VisionSystem scale_factor:
    # AI then works in normalized 0-1000 coordinates.
    scale = A4_AI_CROP_SCALE_FACTOR
    width = int(A4_WIDTH_CM * scale)   # 891 px
    height = int(A4_HEIGHT_CM * scale)  # 630 px
    
    pts_source = np.float32(points)
    pts_dest = np.float32([
        [0, 0], [width, 0],
        [0, height], [width, height]
    ])
    
    matrix = cv2.getPerspectiveTransform(pts_source, pts_dest)
    warped = cv2.warpPerspective(image, matrix, (width, height))
    
    return warped

def agent_log(msg: str) -> None:
    """
    Prints a message to the terminal AND writes it to robot.log.
    So the full agent history is visible when reviewing logs.
    """
    print(msg)
    log.info(msg)


# ==========================================
# 8.1. ARUCO A4 CALIBRATION
# ==========================================
def parse_aruco_corner_ids(value: str) -> Dict[str, int]:
    """Parse IDs in TL,TR,BL,BR order."""
    vals = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if len(vals) != 4:
        raise ValueError("ARUCO_CORNER_IDS must be TL,TR,BL,BR, example: 17,18,19,16")
    return {"tl": vals[0], "tr": vals[1], "bl": vals[2], "br": vals[3]}


def make_aruco_detector(dictionary_name: str = ARUCO_DICTIONARY) -> Any:
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "cv2.aruco not found. Install opencv-contrib-python, not plain opencv-python."
        )

    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"Unknown ArUco dictionary: {dictionary_name}")
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))

    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 31
        params.adaptiveThreshWinSizeStep = 4
        params.minMarkerPerimeterRate = 0.02
        params.maxMarkerPerimeterRate = 4.0
        params.polygonalApproxAccuracyRate = 0.03
        params.minCornerDistanceRate = 0.02
        params.minDistanceToBorder = 1
        if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            params.cornerRefinementWinSize = 5
            params.cornerRefinementMaxIterations = 30
            params.cornerRefinementMinAccuracy = 0.05
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        def detect(gray: np.ndarray) -> Tuple[Any, Any, Any]:
            return detector.detectMarkers(gray)

        return detect

    params = cv2.aruco.DetectorParameters_create()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 31
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 4.0
    params.polygonalApproxAccuracyRate = 0.03
    params.minCornerDistanceRate = 0.02
    params.minDistanceToBorder = 1
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.05

    def detect(gray: np.ndarray) -> Tuple[Any, Any, Any]:
        return cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    return detect


def marker_side_px(marker_corners: Any) -> float:
    pts = np.array(marker_corners, dtype=np.float32).reshape(4, 2)
    sides = [
        np.linalg.norm(pts[1] - pts[0]),
        np.linalg.norm(pts[2] - pts[1]),
        np.linalg.norm(pts[3] - pts[2]),
        np.linalg.norm(pts[0] - pts[3]),
    ]
    return float(np.mean(sides))


def choose_physical_corner(points: Any, which: str) -> np.ndarray:
    """
    Pick physical marker corner in image coordinates, independent of marker rotation.

    The physical setup is marker corner == A4 corner, so center points are not used.
    """
    pts = np.array(points, dtype=np.float32).reshape(4, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    if which == "tl":
        idx = np.argmin(x + y)
    elif which == "tr":
        idx = np.argmax(x - y)
    elif which == "bl":
        idx = np.argmax(y - x)
    elif which == "br":
        idx = np.argmax(x + y)
    else:
        raise ValueError(which)
    return pts[idx]


def marker_image_corners(points: Any) -> Dict[str, np.ndarray]:
    """Return marker corners sorted by image position: tl,tr,br,bl."""
    pts = np.array(points, dtype=np.float32).reshape(4, 2)
    return {
        "tl": choose_physical_corner(pts, "tl"),
        "tr": choose_physical_corner(pts, "tr"),
        "br": choose_physical_corner(pts, "br"),
        "bl": choose_physical_corner(pts, "bl"),
    }


def _offset_marker_side_outward(p1: np.ndarray,
                                p2: np.ndarray,
                                marker_center: np.ndarray,
                                edge_outset_ratio: float) -> Tuple[np.ndarray, np.ndarray]:
    """Move one marker side outward from marker center by ratio*side_length."""
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    edge = p2 - p1
    length = float(np.linalg.norm(edge))
    ratio = max(0.0, float(edge_outset_ratio))
    if length <= 1e-6 or ratio <= 0.0:
        return p1, p2

    normal = np.array([-edge[1], edge[0]], dtype=np.float32) / length
    midpoint = (p1 + p2) * 0.5
    away = midpoint - marker_center
    if float(np.dot(normal, away)) < 0.0:
        normal = -normal
    offset = normal * (length * ratio)
    return p1 + offset, p2 + offset


def marker_side_points(points: Any,
                       side: str,
                       edge_outset_ratio: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return two image points for one outer side of a marker."""
    corners = marker_image_corners(points)
    marker_center = np.mean(np.array(list(corners.values()), dtype=np.float32), axis=0)
    side_map = {
        "top": ("tl", "tr"),
        "right": ("tr", "br"),
        "bottom": ("bl", "br"),
        "left": ("tl", "bl"),
    }
    if side not in side_map:
        raise ValueError(side)
    a, b = side_map[side]
    return _offset_marker_side_outward(
        corners[a], corners[b], marker_center, edge_outset_ratio
    )


def _line_from_points(points: List[np.ndarray]) -> Optional[Tuple[float, float, float]]:
    """Fit ax+by+c=0 line through points."""
    pts = np.array(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(4)
    a = -float(vy)
    b = float(vx)
    c = -(a * float(x0) + b * float(y0))
    norm = math.hypot(a, b)
    if norm <= 1e-9:
        return None
    return a / norm, b / norm, c / norm


def _line_intersection(line1: Tuple[float, float, float],
                       line2: Tuple[float, float, float]) -> Optional[np.ndarray]:
    a1, b1, c1 = line1
    a2, b2, c2 = line2
    det = a1 * b2 - a2 * b1
    if abs(det) <= 1e-9:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float32)


def get_markers_by_id(corners: Any, ids: Any) -> Dict[int, Dict[str, Any]]:
    markers: Dict[int, Dict[str, Any]] = {}
    if ids is None:
        return markers
    ids_flat = np.array(ids).flatten().astype(int)
    for marker_corners, marker_id in zip(corners, ids_flat):
        marker_pts = np.array(marker_corners, dtype=np.float32).reshape(4, 2)
        side_px = marker_side_px(marker_pts)
        if not np.isfinite(side_px) or side_px < 2.0:
            continue
        marker_id = int(marker_id)
        existing = markers.get(marker_id)
        if existing is not None and side_px <= float(existing.get("side_px", 0.0)):
            continue
        markers[marker_id] = {
            "corners": marker_pts,
            "center": np.mean(marker_pts, axis=0).astype(np.float32),
            "side_px": side_px,
            "area_px": abs(float(cv2.contourArea(marker_pts))),
        }
    return markers


def _required_aruco_ids(corner_ids: Dict[str, int]) -> List[int]:
    return [
        corner_ids["tl"],
        corner_ids["tr"],
        corner_ids["bl"],
        corner_ids["br"],
    ]


def _max_points_delta(points_a: Any, points_b: Any) -> float:
    a = np.array(points_a, dtype=np.float32).reshape(4, 2)
    b = np.array(points_b, dtype=np.float32).reshape(4, 2)
    return float(np.linalg.norm(a - b, axis=1).max())


def validate_a4_img_points(points: Any,
                           frame_shape: Optional[Tuple[int, ...]] = None,
                           markers: Optional[Dict[int, Dict[str, Any]]] = None,
                           corner_ids: Optional[Dict[str, int]] = None) -> Tuple[bool, str]:
    try:
        pts = np.array(points, dtype=np.float32).reshape(4, 2)
    except Exception as e:
        return False, f"bad point array: {e}"
    if not np.isfinite(pts).all():
        return False, "non-finite A4 points"

    contour = pts.reshape(-1, 1, 2)
    area = abs(float(cv2.contourArea(contour)))
    if area < 1000.0:
        return False, f"A4 polygon area too small {area:.0f}px"

    int_contour = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(int_contour):
        return False, "A4 polygon is not convex"

    sides = [
        float(np.linalg.norm(pts[1] - pts[0])),
        float(np.linalg.norm(pts[2] - pts[1])),
        float(np.linalg.norm(pts[3] - pts[2])),
        float(np.linalg.norm(pts[0] - pts[3])),
    ]
    if min(sides) < 25.0:
        return False, f"A4 side too short {min(sides):.1f}px"

    if frame_shape is not None and len(frame_shape) >= 2:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        min_area = float(w * h) * max(0.0, ARUCO_MIN_A4_AREA_RATIO)
        if area < min_area:
            return False, f"A4 polygon area {area:.0f}px below {min_area:.0f}px"
        margin = max(w, h) * 0.30
        if (
            pts[:, 0].min() < -margin or pts[:, 0].max() > w + margin or
            pts[:, 1].min() < -margin or pts[:, 1].max() > h + margin
        ):
            return False, "A4 polygon is too far outside the camera frame"

    if markers is not None and corner_ids is not None:
        required_ids = _required_aruco_ids(corner_ids)
        contour_for_test = pts.astype(np.float32)
        for marker_id in required_ids:
            marker = markers.get(marker_id)
            if marker is None:
                continue
            center = marker["center"]
            slack = max(4.0, float(marker.get("side_px", 0.0)) * 0.35)
            if cv2.pointPolygonTest(contour_for_test, tuple(center), True) < -slack:
                return False, f"marker {marker_id} is outside A4 polygon"

    return True, "OK"


def _scan_side_edge_line(gray: np.ndarray,
                         p1: np.ndarray,
                         p2: np.ndarray,
                         page_center: np.ndarray,
                         avg_marker_side_px: float) -> Tuple[Optional[Tuple[float, float, float]], int]:
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    edge = p2 - p1
    length = float(np.linalg.norm(edge))
    if length < 10.0:
        return None, 0

    direction = edge / length
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    mid = (p1 + p2) * 0.5
    if float(np.dot(page_center - mid, normal)) > 0.0:
        normal = -normal

    max_scan = max(30.0, ARUCO_EDGE_SCAN_MAX_PX, avg_marker_side_px * 4.5)
    skip_px = max(3.0, avg_marker_side_px * 0.55)
    samples = max(8, ARUCO_EDGE_SCAN_SAMPLES)
    scan_steps = max(32, int(round(max_scan)))
    h, w = gray.shape[:2]
    hits: List[np.ndarray] = []

    for t in np.linspace(0.06, 0.94, samples):
        origin = (p1 * (1.0 - float(t))) + (p2 * float(t))
        values: List[float] = []
        distances: List[float] = []
        for step in range(scan_steps + 1):
            dist = max_scan * (step / scan_steps)
            xy = origin + normal * dist
            x = int(round(float(xy[0])))
            y = int(round(float(xy[1])))
            if x < 0 or x >= w or y < 0 or y >= h:
                break
            values.append(float(gray[y, x]))
            distances.append(dist)

        if len(values) < 6:
            continue
        vals = np.array(values, dtype=np.float32)
        diffs = np.abs(np.diff(vals))
        if len(diffs) >= 5:
            diffs = np.convolve(diffs, np.ones(3, dtype=np.float32) / 3.0, mode="same")
        start_idx = min(max(0, int(round(skip_px))), len(diffs) - 1)
        if start_idx >= len(diffs):
            continue
        local = diffs[start_idx:]
        candidate_idxs = np.flatnonzero(local >= ARUCO_EDGE_SCAN_MIN_GRAD)
        if len(candidate_idxs) == 0:
            continue

        best_idx = start_idx + int(candidate_idxs[0])
        for rel_idx in candidate_idxs:
            idx = start_idx + int(rel_idx)
            lo = max(start_idx, idx - 1)
            hi = min(len(diffs), idx + 2)
            if float(np.max(diffs[lo:hi])) >= ARUCO_EDGE_SCAN_MIN_GRAD:
                best_idx = idx
                break
        strength = float(diffs[best_idx])
        if strength < ARUCO_EDGE_SCAN_MIN_GRAD:
            continue
        hit_dist = float(distances[min(best_idx + 1, len(distances) - 1)])
        hits.append((origin + normal * hit_dist).astype(np.float32))

    min_hits = max(5, samples // 4)
    if len(hits) < min_hits:
        return None, len(hits)
    return _line_from_points(hits), len(hits)


def compute_a4_points_from_page_edges(frame: np.ndarray,
                                      markers: Dict[int, Dict[str, Any]],
                                      corner_ids: Dict[str, int]) -> Tuple[Optional[np.ndarray], str]:
    if frame is None:
        return None, "no frame for page edge scan"
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    marker_tl = markers[corner_ids["tl"]]
    marker_tr = markers[corner_ids["tr"]]
    marker_bl = markers[corner_ids["bl"]]
    marker_br = markers[corner_ids["br"]]
    centers = {
        "tl": marker_tl["center"],
        "tr": marker_tr["center"],
        "bl": marker_bl["center"],
        "br": marker_br["center"],
    }
    page_center = np.mean(np.array(list(centers.values()), dtype=np.float32), axis=0)
    avg_side = float(np.mean([
        marker_tl["side_px"],
        marker_tr["side_px"],
        marker_bl["side_px"],
        marker_br["side_px"],
    ]))

    side_defs = {
        "top": ("tl", "tr"),
        "right": ("tr", "br"),
        "bottom": ("bl", "br"),
        "left": ("tl", "bl"),
    }
    lines: Dict[str, Tuple[float, float, float]] = {}
    hit_counts: Dict[str, int] = {}
    for name, (a, b) in side_defs.items():
        line, count = _scan_side_edge_line(
            gray, centers[a], centers[b], page_center, avg_side
        )
        hit_counts[name] = count
        if line is None:
            return None, f"page edge scan failed on {name} ({count} hits)"
        lines[name] = line

    tl_px = _line_intersection(lines["top"], lines["left"])
    tr_px = _line_intersection(lines["top"], lines["right"])
    br_px = _line_intersection(lines["bottom"], lines["right"])
    bl_px = _line_intersection(lines["bottom"], lines["left"])
    if any(point is None for point in (tl_px, tr_px, br_px, bl_px)):
        return None, "page edge intersections failed"

    points = np.array([tl_px, tr_px, br_px, bl_px], dtype=np.float32)
    ok, reason = validate_a4_img_points(points, frame.shape, markers, corner_ids)
    if not ok:
        return None, f"page edge scan rejected: {reason}"
    counts = ",".join(f"{name}:{count}" for name, count in hit_counts.items())
    return points, f"page_edge_scan hits {counts}"


def _outward_normal_for_marker_pair(p1: np.ndarray,
                                    p2: np.ndarray,
                                    page_center: np.ndarray) -> Optional[np.ndarray]:
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    axis = p2 - p1
    length = float(np.linalg.norm(axis))
    if length <= 1e-6:
        return None
    normal = np.array([-axis[1], axis[0]], dtype=np.float32) / length
    midpoint = (p1 + p2) * 0.5
    if float(np.dot(normal, midpoint - page_center)) < 0.0:
        normal = -normal
    return normal.astype(np.float32)


def _marker_side_for_outward_normal(marker_corners: Any,
                                    marker_center: np.ndarray,
                                    outward_normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    pts = np.array(marker_corners, dtype=np.float32).reshape(4, 2)
    center = np.array(marker_center, dtype=np.float32).reshape(2)
    normal = np.array(outward_normal, dtype=np.float32).reshape(2)
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None

    for idx in range(4):
        p1 = pts[idx]
        p2 = pts[(idx + 1) % 4]
        midpoint = (p1 + p2) * 0.5
        score = float(np.dot(midpoint - center, normal))
        if best is None or score > best[2]:
            best = (p1.astype(np.float32), p2.astype(np.float32), score)

    if best is None:
        raise ValueError("marker has no sides")
    return best


def compute_a4_points_from_marker_outer_edges(markers: Dict[int, Dict[str, Any]],
                                              corner_ids: Dict[str, int],
                                              frame_shape: Optional[Tuple[int, ...]] = None) -> Tuple[Optional[np.ndarray], str]:
    """
    A4 border == the outer sides of the four requested ArUco markers.

    The marker IDs define physical A4 positions TL,TR,BL,BR. For each A4 side,
    choose the side of each marker whose midpoint points outward from the page
    center, then fit one line through those marker-side endpoints.
    """
    centers = {
        "tl": markers[corner_ids["tl"]]["center"],
        "tr": markers[corner_ids["tr"]]["center"],
        "bl": markers[corner_ids["bl"]]["center"],
        "br": markers[corner_ids["br"]]["center"],
    }
    page_center = np.mean(np.array(list(centers.values()), dtype=np.float32), axis=0)
    side_defs = {
        "top": ("tl", "tr"),
        "right": ("tr", "br"),
        "bottom": ("bl", "br"),
        "left": ("tl", "bl"),
    }

    lines: Dict[str, Tuple[float, float, float]] = {}
    side_scores: Dict[str, float] = {}
    for side_name, (a, b) in side_defs.items():
        normal = _outward_normal_for_marker_pair(centers[a], centers[b], page_center)
        if normal is None:
            return None, f"marker edge model failed on {side_name}: duplicate marker centers"

        fit_points: List[np.ndarray] = []
        scores: List[float] = []
        for corner_name in (a, b):
            marker = markers[corner_ids[corner_name]]
            p1, p2, score = _marker_side_for_outward_normal(
                marker["corners"],
                marker["center"],
                normal,
            )
            fit_points.extend([p1, p2])
            scores.append(score)

        line = _line_from_points(fit_points)
        if line is None:
            return None, f"marker edge model failed on {side_name}: cannot fit line"
        lines[side_name] = line
        side_scores[side_name] = float(min(scores)) if scores else 0.0

    tl_px = _line_intersection(lines["top"], lines["left"])
    tr_px = _line_intersection(lines["top"], lines["right"])
    br_px = _line_intersection(lines["bottom"], lines["right"])
    bl_px = _line_intersection(lines["bottom"], lines["left"])
    if any(point is None for point in (tl_px, tr_px, br_px, bl_px)):
        return None, "marker edge model failed: edge intersections failed"

    points = np.array([tl_px, tr_px, br_px, bl_px], dtype=np.float32)
    ok, reason = validate_a4_img_points(points, frame_shape, markers, corner_ids)
    if not ok:
        return None, f"marker edge model rejected: {reason}"

    score_text = ",".join(
        f"{name}:{score:.1f}px" for name, score in side_scores.items()
    )
    return points, f"marker_outer_edges scores {score_text}"


def compute_a4_points_from_marker_center_model(markers: Dict[int, Dict[str, Any]],
                                               corner_ids: Dict[str, int],
                                               frame_shape: Optional[Tuple[int, ...]] = None) -> Tuple[Optional[np.ndarray], str]:
    width_mm = A4_WIDTH_CM * 10.0
    height_mm = A4_HEIGHT_CM * 10.0
    inset_x = min(max(1.0, ARUCO_MARKER_CENTER_INSET_X_MM), width_mm / 2.0 - 1.0)
    inset_y = min(max(1.0, ARUCO_MARKER_CENTER_INSET_Y_MM), height_mm / 2.0 - 1.0)
    image_centers = np.array([
        markers[corner_ids["tl"]]["center"],
        markers[corner_ids["tr"]]["center"],
        markers[corner_ids["br"]]["center"],
        markers[corner_ids["bl"]]["center"],
    ], dtype=np.float32)
    a4_marker_centers_mm = np.array([
        [inset_x, inset_y],
        [width_mm - inset_x, inset_y],
        [width_mm - inset_x, height_mm - inset_y],
        [inset_x, height_mm - inset_y],
    ], dtype=np.float32)
    try:
        H_img_to_a4 = cv2.getPerspectiveTransform(image_centers, a4_marker_centers_mm)
        points = project_a4_to_image(ARUCO_A4_POINTS_MM, H_img_to_a4)
    except Exception as e:
        return None, f"marker center model failed: {e}"

    ok, reason = validate_a4_img_points(points, frame_shape, markers, corner_ids)
    if not ok:
        return None, f"marker center model rejected: {reason}"
    return points.astype(np.float32), f"marker_center_model inset {inset_x:.1f},{inset_y:.1f}mm"


def compute_image_a4_points(markers: Dict[int, Dict[str, Any]],
                            corner_ids: Dict[str, int],
                            frame: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], str, str]:
    """
    Return image A4 points in canonical order TL,TR,BR,BL.

    Input IDs are configured as TL,TR,BL,BR, but homography order is TL,TR,BR,BL.
    Marker-only geometry: A4 border is the outer side of each requested marker.
    """
    required_ids = _required_aruco_ids(corner_ids)
    missing = [mid for mid in required_ids if mid not in markers]
    if missing:
        return None, f"NOT READY: missing IDs {missing}", "missing"

    too_small = [
        f"{mid}:{markers[mid]['side_px']:.1f}px"
        for mid in required_ids
        if float(markers[mid]["side_px"]) < ARUCO_MIN_MARKER_SIDE_PX
    ]
    if too_small:
        return None, f"BAD: marker too small {', '.join(too_small)}", "too_small"

    points, note = compute_a4_points_from_marker_outer_edges(
        markers, corner_ids, frame.shape if frame is not None else None
    )
    if points is not None:
        return points, "", note
    return None, f"BAD: A4 marker-edge geometry failed ({note})", "geometry_failed"


def aruco_homography_from_img_points(img_points: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(
        img_points.astype(np.float32),
        ARUCO_A4_POINTS_MM.astype(np.float32)
    )


def project_a4_to_image(points_mm: Any, H_img_to_a4: np.ndarray) -> np.ndarray:
    H_a4_to_img = np.linalg.inv(H_img_to_a4)
    pts = np.array(points_mm, dtype=np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(pts, H_a4_to_img)
    return projected.reshape(-1, 2)


def aruco_jitter_px(history: deque, min_samples: Optional[int] = None) -> float:
    required = max(1, int(min_samples if min_samples is not None else ARUCO_STABLE_FRAMES))
    if len(history) < required:
        return 999.0
    if len(history) == 1:
        return 0.0
    arr = np.array(history, dtype=np.float32)
    return float(arr.std(axis=0).max())


def median_img_points(history: deque) -> np.ndarray:
    arr = np.array(history, dtype=np.float32)
    return np.median(arr, axis=0).astype(np.float32)


def _points_to_int_list(points: Any) -> List[List[int]]:
    arr = np.array(points, dtype=np.float32).reshape(4, 2)
    return [[int(round(float(x))), int(round(float(y)))] for x, y in arr]


def aruco_points_to_runtime_calibration_points(points: Any) -> List[List[int]]:
    """Convert ArUco/save order TL,TR,BR,BL to runtime VisionSystem order TL,TR,BL,BR."""
    pts = _points_to_int_list(points)
    if len(pts) != 4:
        raise ValueError("ArUco points must contain exactly 4 points")
    tl, tr, br, bl = pts
    return [tl, tr, bl, br]


def save_aruco_calibration(path: str, H_img_to_a4: np.ndarray,
                           corner_ids: Dict[str, int],
                           img_points: np.ndarray,
                           method_note: str = "") -> None:
    data = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dictionary": ARUCO_DICTIONARY,
        "method": ARUCO_METHOD,
        "note": method_note,
        "geometry": "marker_outer_edges",
        "edge_outset_ratio": ARUCO_A4_EDGE_OUTSET_RATIO,
        "page_edge_scan": ARUCO_PAGE_EDGE_SCAN,
        "marker_center_inset_mm": {
            "x": ARUCO_MARKER_CENTER_INSET_X_MM,
            "y": ARUCO_MARKER_CENTER_INSET_Y_MM,
        },
        "a4_size_mm": {
            "width": A4_WIDTH_CM * 10.0,
            "height": A4_HEIGHT_CM * 10.0,
        },
        "corner_ids_TL_TR_BL_BR": [
            corner_ids["tl"],
            corner_ids["tr"],
            corner_ids["bl"],
            corner_ids["br"],
        ],
        "image_points_order": ARUCO_IMAGE_POINTS_ORDER,
        "image_points_px": np.array(img_points, dtype=np.float32).reshape(4, 2).tolist(),
        "a4_points_order": ARUCO_IMAGE_POINTS_ORDER,
        "a4_points_mm": ARUCO_A4_POINTS_MM.tolist(),
        "H_img_to_a4": H_img_to_a4.tolist(),
        "H_a4_to_img": np.linalg.inv(H_img_to_a4).tolist(),
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_aruco_calibration(path: str,
                           corner_ids: Dict[str, int]) -> Optional[List[List[int]]]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        expected_ids = [
            corner_ids["tl"],
            corner_ids["tr"],
            corner_ids["bl"],
            corner_ids["br"],
        ]
        if data.get("method") != ARUCO_METHOD:
            raise ValueError("method mismatch")
        if data.get("dictionary") != ARUCO_DICTIONARY:
            raise ValueError("dictionary mismatch")
        if data.get("corner_ids_TL_TR_BL_BR") != expected_ids:
            raise ValueError("corner IDs mismatch")
        if data.get("image_points_order") != ARUCO_IMAGE_POINTS_ORDER:
            raise ValueError("image point order mismatch")
        size = data.get("a4_size_mm") or {}
        if abs(float(size.get("width", 0.0)) - A4_WIDTH_CM * 10.0) > 0.01:
            raise ValueError("A4 width mismatch")
        if abs(float(size.get("height", 0.0)) - A4_HEIGHT_CM * 10.0) > 0.01:
            raise ValueError("A4 height mismatch")
        points = np.array(data.get("image_points_px"), dtype=np.float32).reshape(4, 2)
        ok, reason = validate_a4_img_points(points)
        if not ok:
            raise ValueError(f"saved A4 points invalid: {reason}")
        return _points_to_int_list(points)
    except Exception as e:
        agent_log(f"⚠️ ArUco calibration file invalid, ignoring: {e}")
        return None


def _draw_overlay_text(frame: np.ndarray, text: str,
                       xy: Tuple[int, int],
                       color: Tuple[int, int, int],
                       scale: float = 0.65,
                       thickness: int = 2) -> None:
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(
        frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
        (255, 255, 255), thickness + 2, cv2.LINE_AA
    )
    cv2.putText(
        frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
        color, thickness, cv2.LINE_AA
    )


def draw_aruco_calibration_overlay(frame: np.ndarray,
                                   H_img_to_a4: np.ndarray,
                                   img_points: np.ndarray,
                                   *,
                                   show_center: bool = False) -> None:
    outline_px = project_a4_to_image(ARUCO_A4_POINTS_MM, H_img_to_a4)
    outline_int = np.round(outline_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [outline_int], True, (0, 255, 0), 4)

    for name, point in zip(ARUCO_IMAGE_POINTS_ORDER, img_points):
        p = tuple(np.round(point).astype(int))
        cv2.circle(frame, p, 8, (0, 0, 255), -1)
        label_xy = tuple(np.round(point + np.array([10, -10], dtype=np.float32)).astype(int))
        _draw_overlay_text(frame, name, label_xy, (0, 0, 255), scale=0.6)

    if show_center:
        center_px = project_a4_to_image(
            [(A4_WIDTH_CM * 5.0, A4_HEIGHT_CM * 5.0)],
            H_img_to_a4
        )[0]
        cv2.circle(frame, tuple(np.round(center_px).astype(int)), 7, (255, 0, 255), -1)
        center_xy = tuple(np.round(center_px + np.array([12, -12], dtype=np.float32)).astype(int))
        _draw_overlay_text(frame, "A4 center", center_xy, (255, 0, 255), scale=0.5)


def self_check_calibration(vision: VisionSystem,
                           sample_img: Optional[np.ndarray] = None) -> Tuple[bool, str]:
    if len(vision.calibration_points) != 4:
        return False, "calibration_points must contain exactly 4 points"
    try:
        pts_source = np.float32(vision.calibration_points)
        pts_dest = np.float32([
            [0, 0],
            [vision.cols_warp, 0],
            [0, vision.rows_warp],
            [vision.cols_warp, vision.rows_warp],
        ])
        H = cv2.getPerspectiveTransform(pts_source, pts_dest)
        if not np.isfinite(H).all():
            return False, "homography contains non-finite values"
        if sample_img is not None:
            warped = crop_a4_from_image(sample_img, vision.calibration_points)
            if warped is None or warped.size == 0:
                return False, "crop_a4_from_image returned empty image"
        return True, "OK"
    except Exception as e:
        return False, str(e)


def encode_image_to_jpeg_bytes(image: np.ndarray) -> bytes:
    """Encodes an OpenCV image to JPEG bytes for passing between pipeline steps."""
    _, buffer = cv2.imencode(
        '.jpg', image,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    return buffer.tobytes()


def _json_pretty(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def planner_action_manifest() -> Dict[str, Any]:
    """
    Description of local action tools the planner can choose.
    The API receives a JSON schema/prompt, not OpenAI function tools.
    """
    return {
        "transport": "chat.completions JSON response; no OpenAI tools parameter",
        "action_types": list(PLANNER_ACTION_TYPE_NAMES),
        "max_path_points": ACTION_PATH_MAX_POINTS,
        "object_motion_fields": ["object_id", "start", "end", "target", "path", "waypoints"],
        "actions": [
            {
                "action_type": "PUSH_OBJECT",
                "fields": ["object_id", "start/end OR path", "optional waypoints"],
                "local_profile": "fixed z_push/grip/speed; push/nudge; multi-segment PUSH_SLIDE",
            },
            {
                "action_type": "DRAG_OBJECT",
                "fields": ["object_id", "start/end OR path", "optional waypoints"],
                "local_profile": "fixed z_push/grip/speed like PUSH; route object around obstacles; multi-segment DRAG_SLIDE",
            },
            {
                "action_type": "PICK_AND_PLACE",
                "fields": ["object_id", "start/end OR path", "optional waypoints"],
                "local_profile": "fixed z_pick/z_place/grip/speed; flies over waypoints",
            },
            {
                "action_type": "POINT_AT_OBJECT",
                "fields": ["object_id", "point OR target"],
                "local_profile": "fixed high z_point/grip/speed; hover/down/retract, no touch and no object movement",
            },
            {
                "action_type": "MOVE_ARM_RELATIVE",
                "fields": ["delta_mm"],
                "local_profile": f"delta clamped to +/-{MOVE_RELATIVE_MAX_DELTA_MM}mm",
            },
            {
                "action_type": "MOVE_ARM_ABSOLUTE",
                "fields": ["target_mm"],
                "local_profile": "target clamped to robot safety bounds",
            },
            {
                "action_type": "SET_GRIPPER",
                "fields": ["state OR gripper_angle"],
                "local_profile": "servo only, no XYZ movement",
            },
            {
                "action_type": "GO_HOME",
                "fields": [],
                "local_profile": "safe lift -> HOME_XY -> HOME_Z",
            },
            {
                "action_type": "OBSERVE_AGAIN",
                "fields": [],
                "local_profile": "no physical command",
            },
        ],
    }


def _parse_json_object(raw: str) -> Dict[str, Any]:
    raw = (raw or '').strip()
    fence_match = re.match(
        r'^```(?:json)?\s*(.*?)\s*```$',
        raw,
        flags=re.IGNORECASE | re.DOTALL
    )
    if fence_match:
        raw = fence_match.group(1).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("AI returned JSON, but it is not an object")
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, char in enumerate(raw):
            if char != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(raw[idx:])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        raise ValueError(f"AI returned invalid JSON: {raw[:300]}")


def _model_to_clean_dict(model: BaseModel) -> Dict[str, Any]:
    return model.model_dump(mode="json", exclude_none=True)


def _schema_prompt(response_model: Type[BaseModel]) -> str:
    if not AI_INCLUDE_JSON_SCHEMA_IN_PROMPT:
        return ""
    schema = response_model.model_json_schema()
    if response_model in (ActionPlanModel, AgentStepModel):
        payload_schema = schema.get("$defs", {}).get("ActionPayloadModel", {})
        properties = payload_schema.get("properties", {})
        for field_name in ("z_push", "z_pick", "z_place", "gripper_close_angle"):
            properties.pop(field_name, None)
    return (
        "\n\nREQUIRED JSON SCHEMA:\n"
        f"{_json_pretty(schema)}\n"
        "Return exactly one JSON object that validates against this schema."
    )


async def _call_ai_json_once(system_prompt: str, user_text: str,
                             img_bytes: Optional[bytes],
                             use_response_format: bool) -> str:
    client = _get_async_client()
    content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
    if img_bytes is not None:
        b64 = base64.b64encode(img_bytes).decode('utf-8')
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })

    request: Dict[str, Any] = {
        "model": AI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ],
        "temperature": 0.1,
    }
    if use_response_format:
        request["response_format"] = {"type": "json_object"}

    response = await client.chat.completions.create(**request)
    return response.choices[0].message.content or ""


async def _ask_ai_json(system_prompt: str, user_text: str,
                       response_model: Type[BaseModel],
                       img_bytes: Optional[bytes] = None) -> Dict[str, Any]:
    max_attempts = max(1, AI_JSON_MAX_RETRIES)
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        retry_note = ""
        if last_error:
            retry_note = (
                "\n\nPREVIOUS RESPONSE WAS INVALID.\n"
                f"Validation/parsing error: {last_error[:1200]}\n"
                "Fix the JSON only. Do not explain."
            )
        prompt = f"{user_text}{_schema_prompt(response_model)}{retry_note}"

        try:
            try:
                raw = await _call_ai_json_once(
                    system_prompt, prompt, img_bytes,
                    use_response_format=AI_USE_RESPONSE_FORMAT
                )
            except Exception as e:
                if not AI_USE_RESPONSE_FORMAT:
                    raise
                log.warning(
                    "AI request with response_format failed; retrying without it: %s",
                    e
                )
                raw = await _call_ai_json_once(
                    system_prompt, prompt, img_bytes,
                    use_response_format=False
                )

            parsed = _parse_json_object(raw)
            validated = response_model.model_validate(parsed)
            return _model_to_clean_dict(validated)
        except (ValueError, ValidationError) as e:
            last_error = str(e)
            agent_log(
                f"⚠️ AI JSON validation failed "
                f"({attempt}/{max_attempts}): {last_error[:240]}"
            )
        except Exception as e:
            last_error = f"API error: {e}"
            agent_log(
                f"⚠️ AI API call failed "
                f"({attempt}/{max_attempts}): {last_error[:240]}"
            )

    raise ValueError(
        f"AI did not return valid {response_model.__name__} "
        f"after {max_attempts} attempts: {last_error}"
    )


def normalize_scene(scene: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantees a minimal Scene JSON shape even if the model missed something."""
    scene.setdefault("scene_id", f"frame_{int(time.time() * 1000)}")
    scene.setdefault("summary", "")
    scene.setdefault("objects", [])
    scene.setdefault("robot", {
        "gripper_visible": False,
        "gripper_center": None,
        "gripper_state": "unknown",
        "confidence": 0.0,
    })
    scene.setdefault("workspace", {"clear_regions": []})
    scene.setdefault("uncertainties", [])
    robot = scene.get("robot") if isinstance(scene.get("robot"), dict) else {}
    robot.setdefault("gripper_visible", False)
    robot.setdefault("gripper_center", None)
    robot.setdefault("gripper_state", "unknown")
    robot.setdefault("confidence", 0.0)
    scene["robot"] = robot
    workspace = scene.get("workspace") if isinstance(scene.get("workspace"), dict) else {}
    workspace.setdefault("clear_regions", [])
    scene["workspace"] = workspace
    for idx, obj in enumerate(scene.get("objects", []), start=1):
        obj.setdefault("id", f"obj_{idx}")
        obj.setdefault("type", "unknown")
        obj.setdefault("label", None)
        obj.setdefault("color", None)
        obj.setdefault("center", None)
        obj.setdefault("bbox", None)
        obj.setdefault("height_estimate_mm", 20)
        obj.setdefault("stack_level", 0)
        obj.setdefault("confidence", 0.0)
    return scene


_TASK_INSTRUCTIONS = f"""PLANNER STRATEGY:
- The user goal may be object manipulation or movement of the arm itself.
- First build observed_scene from the real photo, then plan using objects from that same observed_scene.
- Do not force labels to fit the goal: if you see W, write W, even when the goal expects E.
- At the start of this step, the robot is not holding an object in the gripper. Do not continue an action as "the arm already holds the item"; plan only from the current observed_scene.
- A closed gripper or gripper above an object does NOT mean the object is in the gripper.
- For a word, arrange the needed letters left to right, Y approximately 450, within A4 crop coordinates.
- Default strategy for moving a cube: table motion via PUSH_OBJECT or DRAG_OBJECT. This has priority over PICK_AND_PLACE.
- Do not use PICK_AND_PLACE merely as a "convenient carry"; first look for a normal PUSH_OBJECT or DRAG_OBJECT path.
- Use PUSH_OBJECT only when the object specifically needs to be pushed/nudged/moved aside: a short push or several push segments up to {ACTION_PATH_MAX_POINTS} points.
- Use DRAG_OBJECT when the object must be dragged/moved to a new place along a route, especially to avoid other objects and not touch them. The gripper is the same as in PUSH_OBJECT: closed, without GRAB/RELEASE.
- For PUSH_OBJECT/DRAG_OBJECT, the first path/start point must be the object's own center from observed_scene, not a bbox edge. If unsure, use object.center as start.
- If a direct PUSH_OBJECT would hit another cube, first look for a DRAG_OBJECT path through free space with 3-{ACTION_PATH_MAX_POINTS} points.
- Waypoints must pass through free space, not through other objects' bbox; it is better to go around cubes than move cubes that are not needed for the goal.
- Use PICK_AND_PLACE when the item must be lifted, placed exactly at a target, inside/on a plate/container, or when PUSH_OBJECT/DRAG_OBJECT on the table is clearly worse or impossible.
- If the target is near a plate/container/object, this is NOT an automatic ban on PICK_AND_PLACE. If the goal is specifically about that area, PICK_AND_PLACE is allowed.
- For clustered/adjacent items, you may use PUSH_OBJECT to separate/move aside, or DRAG_OBJECT to guide the needed object around others; but do not reject PICK_AND_PLACE only because objects are close.
- If a PUSH_OBJECT/DRAG_OBJECT path solves the task well, use it; if exact placement or a container/plate is needed, PICK_AND_PLACE is OK.
- For object actions, return only object_id/start/end/target/path/waypoints; heights, gripper, and speed are fixed by local code.
- For PICK_AND_PLACE, local code smoothly moves the gripper on GRAB/RELEASE so cubes are not knocked over; do not add gripper/speed parameters to object action.
- For obstacle avoidance, you may and preferably should return a DRAG_OBJECT path up to {ACTION_PATH_MAX_POINTS} points: start -> waypoint(s) around obstacles -> target.
- One plan returns only one action for one object, but the path inside that action may contain up to {ACTION_PATH_MAX_POINTS} points. This allows several movement segments in one execution without asking the LLM after each small push.
- If a straight move is enough, use 2 points. If 2-4 small moves of the same object are needed, use one PUSH_OBJECT or DRAG_OBJECT path with 3-{ACTION_PATH_MAX_POINTS} points.
- If the object is already within tolerance of the target, do not move it 2-3 cm back and forth: finish the mission or choose the next needed object.
- If previous feedback says the object is already close to expected, do not repeat the same or nearly the same move; change strategy or return COMPLETED.
- Use POINT_AT_OBJECT for "point/show"; the arm should point from above, not touch, and not expect object position to change.
- Use MOVE_ARM_RELATIVE for phrases like "move the arm 2 cm forward".
- For MOVE_ARM_RELATIVE, 2 cm = 20 mm.
- Never propose movement below Z {MIN_Z_MM}.
- Always include action_type and nested action.type.
- expected_result is needed for local verification after execution.
- ACTION HISTORY / FEEDBACK is mandatory: if it contains REJECTED, FAILED, PARTIAL_SUCCESS, or "already at target", do not repeat the same object_id + target/path.
- If feedback says "already at target", consider this object/letter already done and plan the next needed letter or COMPLETED.
- If feedback says "PENDING_NEXT_OBSERVATION", it means the previous move has already executed and the current photo is the first after-image. Compare the current observed_scene with planned_target/expected and do not repeat the same move if the object is already there or nearly there.
- If feedback says PARTIAL_SUCCESS, use the actual/current position from the new observed_scene and change target/path/strategy; do not start the same move over.
- If local validation rejected the action, do not argue with it: choose another object, another target/path, OBSERVE_AGAIN, or COMPLETED.
"""

def build_agent_step_user_text(current_goal: str, robot_state: RobotState,
                               context: str = "") -> str:
    """Builds the prompt for the single multimodal Scene+Plan call."""
    user_text = (
        f"{_TASK_INSTRUCTIONS}\n\n"
        f"AVAILABLE LOCAL ACTION TOOLS:\n{_json_pretty(planner_action_manifest())}\n\n"
        f"CURRENT GOAL:\n{current_goal}\n\n"
        "CURRENT IMAGE:\n"
        "Attached image is the current perspective-corrected A4 workspace. "
        "Use it directly for both observed_scene and plan.\n\n"
        "OBJECT-IN-GRIPPER STATE:\n"
        "The robot starts this agent step empty-handed. It is not carrying any object. "
        "Never plan as if an object is already in the gripper.\n\n"
        f"CURRENT ROBOT STATE:\n{_json_pretty(robot_state.as_dict())}\n"
    )
    if context:
        user_text += (
            "\n===== ACTION HISTORY / FEEDBACK =====\n"
            "Treat this history as hard constraints from local robot validation/verification.\n"
            "Do not repeat any rejected/failed/already-at-target object+target/path.\n"
            "Use actual/current positions from the new observed_scene, then choose a changed next step.\n"
            f"{context}\n"
            "===== END HISTORY =====\n"
        )
    return user_text


def build_planner_user_text(current_goal: str, scene: Dict[str, Any],
                            robot_state: RobotState,
                            context: str = "") -> str:
    """
    Compatibility wrapper for older tests/tools.
    Main runtime uses build_agent_step_user_text() with the image attached.
    """
    user_text = build_agent_step_user_text(current_goal, robot_state, context)
    return user_text + f"\nLEGACY CURRENT SCENE JSON:\n{_json_pretty(scene)}\n"


async def ask_ai_scene_and_next_action(current_goal: str, img_bytes: bytes,
                                       robot_state: RobotState,
                                       context: str = "") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Single API call: image + goal + robot state -> observed_scene JSON + Action JSON."""
    user_text = build_agent_step_user_text(current_goal, robot_state, context)
    if context:
        agent_log(f"  🧾 HISTORY SENT TO AI:\n{context}")
    agent_log("🧠👁️  API 1/1: image+goal → observed_scene + Action JSON")
    step = await _ask_ai_json(
        AI_ONE_STEP_SYSTEM_PROMPT,
        user_text,
        AgentStepModel,
        img_bytes=img_bytes
    )
    scene = normalize_scene(step.get("observed_scene") or {})
    plan = step.get("plan") or {}
    return scene, plan


def _as_ai_point(value: Any) -> Optional[List[int]]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return [int(value[0]), int(value[1])]
        except (TypeError, ValueError):
            return None
    return None


def _distance_px(a: Optional[List[int]], b: Optional[List[int]]) -> Optional[float]:
    if not a or not b:
        return None
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _clamp_int(value: Any, default: int, min_value: int, max_value: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(min_value, min(max_value, parsed))


def _action_payload(plan: Dict[str, Any]) -> Dict[str, Any]:
    action_raw = plan.get("action")
    action = dict(action_raw) if isinstance(action_raw, dict) else {}
    if "action_type" in plan and "type" not in action:
        action["type"] = plan["action_type"]
    for key in (
        "point", "start", "end", "target", "path", "waypoints", "z_push", "z_pick", "z_place",
        "gripper_close_angle", "gripper_angle", "delta_mm", "target_mm",
        "object_id"
    ):
        if key in plan and key not in action:
            action[key] = plan[key]
    return action


def _normalize_action_type(action_type: Any) -> str:
    value = str(action_type or "OBSERVE_AGAIN").upper()
    aliases = {
        "PUSH": "PUSH_OBJECT",
        "PUSH_OBJECT": "PUSH_OBJECT",
        "NUDGE": "PUSH_OBJECT",
        "DRAG": "DRAG_OBJECT",
        "DRAG_OBJECT": "DRAG_OBJECT",
        "SLIDE_OBJECT": "DRAG_OBJECT",
        "REPOSITION_OBJECT": "DRAG_OBJECT",
        "MOVE_OBJECT": "DRAG_OBJECT",
        "DRAG": "DRAG_OBJECT",
        "MOVE": "DRAG_OBJECT",
        "PICK": "PICK_AND_PLACE",
        "PICK_AND_PLACE": "PICK_AND_PLACE",
        "POINT": "POINT_AT_OBJECT",
        "POINT_AT": "POINT_AT_OBJECT",
        "POINT_AT_OBJECT": "POINT_AT_OBJECT",
        "INDICATE": "POINT_AT_OBJECT",
        "SHOW": "POINT_AT_OBJECT",
        "POINT": "POINT_AT_OBJECT",
        "SHOW": "POINT_AT_OBJECT",
        "POINT": "POINT_AT_OBJECT",
        "MOVE_RELATIVE": "MOVE_ARM_RELATIVE",
        "MOVE_ARM_RELATIVE": "MOVE_ARM_RELATIVE",
        "MOVE_ABSOLUTE": "MOVE_ARM_ABSOLUTE",
        "MOVE_ARM_ABSOLUTE": "MOVE_ARM_ABSOLUTE",
        "GRIPPER": "SET_GRIPPER",
        "SET_GRIPPER": "SET_GRIPPER",
        "HOME": "GO_HOME",
        "GO_HOME": "GO_HOME",
        "NO_OP": "OBSERVE_AGAIN",
        "OBSERVE": "OBSERVE_AGAIN",
        "OBSERVE_AGAIN": "OBSERVE_AGAIN",
    }
    return aliases.get(value, value)


def _cube_id_from_object_id(object_id: Any) -> int:
    match = re.search(r'\d+', str(object_id or "1"))
    return int(match.group()) if match else 1


def _ai_point_to_screen(vision: VisionSystem, point: List[int]) -> Tuple[int, int]:
    return vision.get_screen_pixel_from_ai(point[0], point[1])


def _robot_xy_path_from_commands(commands: List[Dict[str, Any]],
                                 action_names: Tuple[str, ...]) -> List[List[int]]:
    path = []
    for cmd in commands:
        if cmd.get("action") not in action_names:
            continue
        coords = cmd.get("coords") or {}
        if "x" in coords and "y" in coords:
            path.append([int(coords["x"]), int(coords["y"])])
    return path


def _validate_ai_point_in_zone(point: Optional[List[int]], label: str,
                               errors: List[str], *,
                               x_min: int, x_max: int,
                               y_min: int, y_max: int,
                               zone_name: str) -> None:
    if point is None:
        errors.append(f"{label}: missing coordinates [x, y]")
        return
    x, y = point
    if not (
        AI_COORD_MIN <= x <= AI_COORD_MAX and
        AI_COORD_MIN <= y <= AI_COORD_MAX
    ):
        errors.append(
            f"{label}: AI coordinates outside "
            f"{AI_COORD_MIN}-{AI_COORD_MAX}: {point}"
        )
    if not (x_min <= x <= x_max and y_min <= y <= y_max):
        errors.append(
            f"{label}: outside {zone_name} X {x_min}-{x_max}, "
            f"Y {y_min}-{y_max}: {point}"
        )


def _validate_ai_point(point: Optional[List[int]], label: str,
                       errors: List[str]) -> None:
    _validate_ai_point_in_zone(
        point,
        label,
        errors,
        x_min=AI_X_MIN,
        x_max=AI_X_MAX,
        y_min=AI_Y_MIN,
        y_max=AI_Y_MAX,
        zone_name="AI A4 bounds",
    )


def _as_ai_path(value: Any) -> Optional[List[List[int]]]:
    if not isinstance(value, (list, tuple)):
        return None
    points: List[List[int]] = []
    for item in value:
        point = _as_ai_point(item)
        if point is None:
            return None
        points.append(point)
    return points


def _validate_action_path_length(path: List[List[int]]) -> List[str]:
    errors: List[str] = []
    if len(path) < 2:
        errors.append("path: requires at least 2 AI points")
    if len(path) > ACTION_PATH_MAX_POINTS:
        errors.append(f"path: at most {ACTION_PATH_MAX_POINTS} AI points")
    return errors


def _action_path_points(action: Dict[str, Any]) -> Tuple[List[List[int]], List[str]]:
    raw_path = _as_ai_path(action.get("path"))
    if raw_path is not None:
        path = raw_path
    else:
        start = _as_ai_point(action.get("start"))
        end = _as_ai_point(action.get("end") or action.get("target"))
        waypoints = _as_ai_path(action.get("waypoints")) or []
        path = []
        if start is not None:
            path.append(start)
        path.extend(waypoints)
        if end is not None:
            path.append(end)

    return path, _validate_action_path_length(path)


def _surface_path_starting_at_object_center(action_type: str,
                                            action: Dict[str, Any],
                                            scene: Optional[Dict[str, Any]],
                                            path: List[List[int]],
                                            messages: List[str]) -> List[List[int]]:
    """For surface-move actions, force the path to start at object center, not a bbox edge."""
    if action_type not in ("PUSH_OBJECT", "DRAG_OBJECT"):
        return path

    obj = _find_object(scene or {}, action.get("object_id"))
    center = _as_ai_point(obj.get("center")) if obj else None
    if center is None:
        return path

    if not path:
        messages.append(f"{action_type}: start inferred from observed object.center={center}")
        return [center]

    if len(path) == 1:
        if path[0] != center:
            messages.append(
                f"{action_type}: inserted observed object.center={center} before target={path[0]}"
            )
            return [center, path[0]]
        return path

    if path[0] != center:
        messages.append(
            f"{action_type}: start overridden from {path[0]} to observed object.center={center}"
        )
    return [center] + path[1:]


def _action_point(action: Dict[str, Any]) -> Optional[List[int]]:
    """Returns one AI point for point/indicate actions."""
    return _as_ai_point(
        action.get("point") or
        action.get("target") or
        action.get("start")
    )


def _object_already_at_target(scene: Optional[Dict[str, Any]],
                              object_id: Any,
                              target: Optional[List[int]],
                              tolerance_px: int) -> Optional[str]:
    if target is None:
        return None
    obj = _find_object(scene or {}, object_id)
    center = _as_ai_point(obj.get("center")) if obj else None
    dist = _distance_px(center, target)
    if dist is not None and dist <= tolerance_px:
        return (
            f"Object {object_id} already at target "
            f"({dist:.0f}px <= {tolerance_px}px); choose another object or COMPLETED."
        )
    return None


def compile_action_to_commands(plan: Dict[str, Any], vision: VisionSystem,
                               robot: RobotController,
                               scene: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Converts Action JSON into programmed robot commands and a safety report.
    The LLM has no authority here: unsafe or incomplete actions are rejected locally.
    """
    action = _action_payload(plan)
    action_type = _normalize_action_type(action.get("type", plan.get("action_type")))
    messages: List[str] = []
    errors: List[str] = []
    commands: List[Dict[str, Any]] = []
    screen_path: List[List[int]] = []
    robot_path: List[List[int]] = []
    return_home = True

    def reject(reason: str) -> Dict[str, Any]:
        return {
            "status": "REJECTED",
            "approved": False,
            "action_type": action_type,
            "messages": messages,
            "errors": errors + [reason],
            "commands": [],
            "return_home": False,
            "screen_path": screen_path,
            "robot_path": robot_path,
        }

    def no_op(reason: str) -> Dict[str, Any]:
        return {
            "status": "NO_OP",
            "approved": True,
            "action_type": action_type,
            "messages": [reason, "No physical action needed; replan next useful step."],
            "errors": [],
            "commands": [],
            "return_home": False,
            "screen_path": screen_path,
            "robot_path": robot_path,
        }

    if plan.get("status") == "COMPLETED":
        return {
            "status": "NO_OP",
            "approved": True,
            "action_type": "COMPLETED",
            "messages": ["Planner says mission completed"],
            "errors": [],
            "commands": [],
            "return_home": False,
            "screen_path": [],
            "robot_path": [],
        }

    if action_type == "OBSERVE_AGAIN":
        return {
            "status": "NO_OP",
            "approved": True,
            "action_type": action_type,
            "messages": ["Planner requested another observation"],
            "errors": [],
            "commands": [],
            "return_home": False,
            "screen_path": [],
            "robot_path": [],
        }

    if action_type == "POINT_AT_OBJECT":
        if vision.matrix is None:
            return reject("Camera calibration matrix is missing")

        point = _action_point(action)
        _validate_ai_point(point, "point", errors)
        if errors:
            return reject("AI point validation failed")

        screen_point = list(_ai_point_to_screen(vision, point))
        screen_path = [screen_point]
        cube_id = _cube_id_from_object_id(action.get("object_id"))
        commands, _ = vision.generate_point_path(
            screen_point, cube_id, 0, z_point=Z_POINT
        )
        robot_path = _robot_xy_path_from_commands(
            commands, ("POINT_DOWN",)
        )
        messages.append(f"POINT_AT_OBJECT fixed high profile: z_point={Z_POINT}, grip={ANGLE_CLOSE}")

    elif action_type in ("PUSH_OBJECT", "DRAG_OBJECT", "PICK_AND_PLACE"):
        if vision.matrix is None:
            return reject("Camera calibration matrix is missing")

        ai_path, path_errors = _action_path_points(action)
        ai_path = _surface_path_starting_at_object_center(
            action_type, action, scene, ai_path, messages
        )
        path_errors = _validate_action_path_length(ai_path)
        errors.extend(path_errors)
        for idx, point in enumerate(ai_path):
            _validate_ai_point(point, f"path[{idx}]", errors)
        expected = plan.get("expected_result") or {}
        target_point = (
            _as_ai_point(expected.get("target_center")) or
            (ai_path[-1] if ai_path else None)
        )
        if errors:
            return reject("AI point validation failed")

        tolerance = _clamp_int(
            expected.get("tolerance_px"),
            VERIFY_TOLERANCE_PX,
            VERIFY_TOLERANCE_MIN_PX,
            VERIFY_TOLERANCE_MAX_PX
        )
        already_at_target = _object_already_at_target(
            scene,
            expected.get("object_id") or action.get("object_id"),
            _as_ai_point(expected.get("target_center")) or ai_path[-1],
            tolerance
        )
        if already_at_target is not None:
            return no_op(already_at_target)

        screen_path = [
            list(_ai_point_to_screen(vision, point))
            for point in ai_path
        ]
        cube_id = _cube_id_from_object_id(action.get("object_id"))

        if action_type in ("PUSH_OBJECT", "DRAG_OBJECT"):
            z_push = Z_PUSH
            prefix = "DRAG" if action_type == "DRAG_OBJECT" else "PUSH"
            commands, _ = vision.generate_push_path(
                screen_path, cube_id, 0, z_push=z_push, action_prefix=prefix
            )
            robot_path = _robot_xy_path_from_commands(
                commands, (f"{prefix}_DOWN", f"{prefix}_SLIDE")
            )
            messages.append(
                f"{action_type} fixed surface profile: z_push={z_push}, "
                f"grip={ANGLE_CLOSE}, local_steps={prefix}_*"
            )
        else:
            z_pick = Z_PICK
            z_place = Z_PLACE
            grip = ANGLE_CLOSE
            commands, _ = vision.generate_path(
                screen_path, cube_id, 0,
                z_pick=z_pick,
                z_place=z_place,
                gripper_close_angle=grip
            )
            robot_path = _robot_xy_path_from_commands(
                commands, ("PICK_DOWN", "PLACE_DOWN")
            )
            messages.append(
                f"PICK_AND_PLACE fixed profile: z_pick={z_pick} z_place={z_place} grip={grip}"
            )

    elif action_type == "MOVE_ARM_RELATIVE":
        delta = action.get("delta_mm") or {}
        dx = _clamp_int(
            delta.get("x"), 0,
            -MOVE_RELATIVE_MAX_DELTA_MM,
            MOVE_RELATIVE_MAX_DELTA_MM
        )
        dy = _clamp_int(
            delta.get("y"), 0,
            -MOVE_RELATIVE_MAX_DELTA_MM,
            MOVE_RELATIVE_MAX_DELTA_MM
        )
        dz = _clamp_int(
            delta.get("z"), 0,
            -MOVE_RELATIVE_MAX_DELTA_MM,
            MOVE_RELATIVE_MAX_DELTA_MM
        )
        target_x = robot.state.commanded_x + dx
        target_y = robot.state.commanded_y + dy
        target_z = _clamp_int(
            robot.state.commanded_z + dz,
            robot.state.commanded_z,
            MIN_Z_MM,
            ROBOT_Z_MAX_MM
        )
        target_z = min(
            target_z,
            safe_high_z_for_xy(target_x, target_y, target_z, min_z=MIN_Z_MM)
        )
        commands = [create_move_command(
            0, 0, "MOVE_ARM_RELATIVE",
            target_x, target_y, target_z,
            robot.state.gripper_angle
        )]
        robot_path = [[target_x, target_y]]
        messages.append(
            f"MOVE_ARM_RELATIVE delta=({dx},{dy},{dz}) target=({target_x},{target_y},{target_z})"
        )

    elif action_type == "MOVE_ARM_ABSOLUTE":
        target = action.get("target_mm") or {}
        target_x = _clamp_int(target.get("x"), robot.state.commanded_x, -MAX_RADIUS_MM, MAX_RADIUS_MM)
        target_y = _clamp_int(target.get("y"), robot.state.commanded_y, 0, MAX_RADIUS_MM)
        target_z = _clamp_int(target.get("z"), robot.state.commanded_z, MIN_Z_MM, ROBOT_Z_MAX_MM)
        target_z = min(
            target_z,
            safe_high_z_for_xy(target_x, target_y, target_z, min_z=MIN_Z_MM)
        )
        commands = [create_move_command(
            0, 0, "MOVE_ARM_ABSOLUTE",
            target_x, target_y, target_z,
            robot.state.gripper_angle
        )]
        robot_path = [[target_x, target_y]]
        messages.append(f"MOVE_ARM_ABSOLUTE target=({target_x},{target_y},{target_z})")

    elif action_type == "SET_GRIPPER":
        gripper_state = str(action.get("state", "")).lower()
        if gripper_state == "open":
            angle = ANGLE_OPEN
        elif gripper_state in ("closed", "close"):
            angle = ANGLE_CLOSE
        else:
            angle = _clamp_int(
                action.get("gripper_angle"),
                robot.state.gripper_angle,
                GRIPPER_ANGLE_MIN,
                GRIPPER_ANGLE_MAX
            )
        commands = [create_move_command(
            0, 0, "SET_GRIPPER",
            robot.state.commanded_x,
            robot.state.commanded_y,
            robot.state.commanded_z,
            angle
        )]
        messages.append(f"SET_GRIPPER angle={angle}")

    elif action_type == "GO_HOME":
        commands = create_home_commands(
            0,
            robot.state.gripper_angle,
            robot.state.commanded_x,
            robot.state.commanded_y,
            robot.state.commanded_z,
        )
        return_home = False
        messages.append(f"GO_HOME target=({HOME_X},{HOME_Y},{HOME_Z})")

    else:
        return reject(f"Unknown action_type: {action_type}")

    if not commands:
        return reject("No executable commands generated")

    is_safe, safety_errors = safety_validator.check_path(commands)
    if not is_safe:
        return {
            "status": "REJECTED",
            "approved": False,
            "action_type": action_type,
            "messages": messages,
            "errors": safety_errors,
            "commands": [],
            "return_home": False,
            "screen_path": screen_path,
            "robot_path": robot_path,
        }

    return {
        "status": "APPROVED",
        "approved": True,
        "action_type": action_type,
        "messages": messages + [f"Safety OK, commands={len(commands)}"],
        "errors": [],
        "commands": commands,
        "return_home": return_home,
        "screen_path": screen_path,
        "robot_path": robot_path,
    }


def execute_compiled_action(robot: RobotController,
                            compiled: Dict[str, Any]) -> Dict[str, Any]:
    if compiled["status"] == "NO_OP":
        return {
            "status": "SKIPPED",
            "success": True,
            "message": "No physical action requested",
            "robot_state": robot.state.as_dict(),
        }
    if not compiled.get("approved"):
        return {
            "status": "SAFETY_REJECTED",
            "success": False,
            "message": "; ".join(compiled.get("errors", [])),
            "robot_state": robot.state.as_dict(),
        }

    if not robot.execution_lock.acquire(blocking=False):
        log.error("🛑 Execution already in progress; duplicate action rejected.")
        return {
            "status": "EXECUTION_BUSY",
            "success": False,
            "message": "Execution already in progress",
            "robot_state": robot.state.as_dict(),
        }
    try:
        ok = robot.execute_json(
            compiled["commands"],
            validate_safety=True,
            return_home=compiled.get("return_home", True)
        )
        if ok and compiled.get("action_type") == "GO_HOME":
            robot.wait_after_home_arrival()
            robot.mark_home(homed=True)
        return {
            "status": "SUCCESS" if ok else "EXECUTION_ERROR",
            "success": ok,
            "message": "Executed" if ok else "Robot command failed",
            "robot_state": robot.state.as_dict(),
        }
    finally:
        robot.execution_lock.release()


def _find_object(scene: Dict[str, Any], object_id: Any) -> Optional[Dict[str, Any]]:
    for obj in scene.get("objects", []):
        if str(obj.get("id")) == str(object_id):
            return obj
    return None


def _candidate_score(before_obj: Optional[Dict[str, Any]],
                     candidate: Dict[str, Any],
                     expected_center: Optional[List[int]]) -> float:
    score = 0.0
    if before_obj:
        if candidate.get("label") and candidate.get("label") == before_obj.get("label"):
            score -= 100.0
        if candidate.get("color") and candidate.get("color") == before_obj.get("color"):
            score -= 30.0
        if candidate.get("type") and candidate.get("type") == before_obj.get("type"):
            score -= 20.0
    dist = _distance_px(_as_ai_point(candidate.get("center")), expected_center)
    if dist is not None:
        score += dist
    return score


def _match_after_object(before_obj: Optional[Dict[str, Any]],
                        after_scene: Dict[str, Any],
                        expected_center: Optional[List[int]]) -> Optional[Dict[str, Any]]:
    if before_obj:
        same_id = _find_object(after_scene, before_obj.get("id"))
        if same_id:
            return same_id
    candidates = [
        obj for obj in after_scene.get("objects", [])
        if _as_ai_point(obj.get("center")) is not None
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda obj: _candidate_score(before_obj, obj, expected_center))


def verify_action_result(before_scene: Dict[str, Any],
                         after_scene: Dict[str, Any],
                         plan: Dict[str, Any],
                         execution: Dict[str, Any]) -> Dict[str, Any]:
    if not execution.get("success"):
        return {
            "status": execution.get("status", "EXECUTION_ERROR"),
            "success": False,
            "reason": execution.get("message", "Execution failed"),
        }

    action = _action_payload(plan)
    action_type = _normalize_action_type(action.get("type", plan.get("action_type")))
    if action_type in (
        "POINT_AT_OBJECT",
        "MOVE_ARM_RELATIVE",
        "MOVE_ARM_ABSOLUTE",
        "SET_GRIPPER",
        "GO_HOME",
        "OBSERVE_AGAIN",
    ):
        return {
            "status": "SUCCESS",
            "success": True,
            "reason": "Non-object action verified by commanded robot state",
            "robot_state": execution.get("robot_state"),
        }

    expected = plan.get("expected_result") or {}
    object_id = expected.get("object_id") or action.get("object_id")
    action_path, _ = _action_path_points(action)
    expected_center = _as_ai_point(
        expected.get("target_center") or
        action.get("target") or
        action.get("end")
    )
    if expected_center is None and action_path:
        expected_center = action_path[-1]
    tolerance = _clamp_int(
        expected.get("tolerance_px"),
        VERIFY_TOLERANCE_PX,
        VERIFY_TOLERANCE_MIN_PX,
        VERIFY_TOLERANCE_MAX_PX
    )
    before_obj = _find_object(before_scene, object_id)
    after_obj = _match_after_object(before_obj, after_scene, expected_center)

    if not before_obj or not after_obj or not expected_center:
        return {
            "status": "AMBIGUOUS",
            "success": False,
            "reason": "Cannot match object or expected target in Scene JSON",
            "object_id": object_id,
        }

    before_center = _as_ai_point(before_obj.get("center"))
    after_center = _as_ai_point(after_obj.get("center"))
    error_px = _distance_px(after_center, expected_center)
    moved_px = _distance_px(before_center, after_center)

    if error_px is not None and error_px <= tolerance:
        status = "SUCCESS"
        success = True
        reason = f"Object reached target within {error_px:.0f}px <= {tolerance}px"
    elif moved_px is not None and moved_px >= MIN_OBJECT_MOVE_PX:
        status = "PARTIAL_SUCCESS"
        success = True
        reason = f"Object moved {moved_px:.0f}px but target error is {error_px:.0f}px"
    else:
        status = "FAILED"
        success = False
        reason = f"Object did not move enough ({moved_px:.0f}px)"

    return {
        "status": status,
        "success": success,
        "reason": reason,
        "object_id": object_id,
        "expected_center": expected_center,
        "actual_center": after_center,
        "error_px": error_px,
        "moved_px": moved_px,
        "tolerance_px": tolerance,
    }


def history_entry(step_num: int, plan: Dict[str, Any],
                  validation: Dict[str, Any],
                  execution: Dict[str, Any],
                  verification: Dict[str, Any]) -> str:
    action = _action_payload(plan)
    object_id = (
        verification.get("object_id") or
        (plan.get("expected_result") or {}).get("object_id") or
        action.get("object_id")
    )
    expected = verification.get("expected_center")
    actual = verification.get("actual_center")
    action_path, _ = _action_path_points(action)
    planned_target = (
        _as_ai_point((plan.get("expected_result") or {}).get("target_center")) or
        _as_ai_point(action.get("target")) or
        _as_ai_point(action.get("end")) or
        (action_path[-1] if action_path else None)
    )
    planned_start = _as_ai_point(action.get("start")) or (action_path[0] if action_path else None)
    feedback = str(verification.get("reason", execution.get("message", "")))
    if len(feedback) > 220:
        feedback = feedback[:217] + "..."
    return (
        f"[STEP {step_num}] "
        f"action={validation.get('action_type')} "
        f"planned_type={_normalize_action_type(plan.get('action_type'))} "
        f"validation={validation.get('status')} "
        f"execution={execution.get('status')} "
        f"verification={verification.get('status')} "
        f"object={object_id} "
        f"planned_start={planned_start} planned_target={planned_target} "
        f"expected={expected} actual={actual} "
        f"feedback={feedback}"
    )


def should_remember_for_planner(validation: Dict[str, Any],
                                execution: Dict[str, Any],
                                verification: Dict[str, Any]) -> bool:
    if not validation.get("approved"):
        return True
    if not execution.get("success"):
        return True
    if verification.get("object_id") and verification.get("status") == "SUCCESS":
        return True
    return verification.get("status") not in ("SUCCESS",)


# ==========================================
# 9. CAMERA / CALIBRATION UI
# ==========================================
class MissionPlanner:
    """
    OpenCV window for agent mode.

    Active role:
    - show the camera frame;
    - accept 4 clicks on the A4 corners for calibration;
    - show scene, proposed action, safety, and verification.
    """
    
    def __init__(self, vision_system: VisionSystem):
        """
        Initializes the camera/calibration UI for the agent loop.
        
        Args:
            vision_system: Vision system for calibration and coordinates
        """
        self.vision = vision_system
        
        # Camera initialization
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            log.error("❌ Camera did not open (CAMERA_INDEX=%s)", CAMERA_INDEX)
        
        # Robot reference (set externally after connection)
        self.robot: Optional[Any] = None
        self.mouse_x = 0
        self.mouse_y = 0
        self._mouse_press_added_point = False
        self._last_calibration_click_at = 0.0
        self._last_calibration_click_xy: Optional[Tuple[int, int]] = None

        self.goal: str = ""
        self.stage: str = "IDLE"
        self.scene: Optional[Dict[str, Any]] = None
        self.proposed_plan: Optional[Dict[str, Any]] = None
        self.validation_report: Optional[Dict[str, Any]] = None
        self.execution_report: Optional[Dict[str, Any]] = None
        self.verification_report: Optional[Dict[str, Any]] = None
        
        # Creating a larger resizable window with a mouse callback
        cv2.namedWindow("CONTROL PANEL", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("CONTROL PANEL", CONTROL_PANEL_WINDOW_WIDTH, CONTROL_PANEL_WINDOW_HEIGHT)
        cv2.setMouseCallback("CONTROL PANEL", self._mouse_callback)

    def reset_mouse_click_tracking(self) -> None:
        """Resets debounce state for manual calibration."""
        self._mouse_press_added_point = False
        self._last_calibration_click_at = 0.0
        self._last_calibration_click_xy = None

    def _add_calibration_point_from_click(self, x: int, y: int) -> bool:
        """Adds a calibration point while guarding against macOS/OpenCV double-click duplicates."""
        if len(self.vision.calibration_points) >= 4:
            return False

        now = time.monotonic()
        last_xy = self._last_calibration_click_xy
        if last_xy is not None:
            dist = math.hypot(x - last_xy[0], y - last_xy[1])
            if (
                now - self._last_calibration_click_at <= CALIBRATION_CLICK_DEBOUNCE_SECONDS
                and dist <= CALIBRATION_CLICK_DEBOUNCE_PX
            ):
                log.debug(
                    "Ignoring duplicate calibration click at (%s, %s), dist=%.1f",
                    x, y, dist
                )
                return False

        before = len(self.vision.calibration_points)
        after = self.vision.add_point(x, y)
        added = after > before
        if added:
            self._last_calibration_click_at = now
            self._last_calibration_click_xy = (x, y)
        return added
    
    def _mouse_callback(self, event: int, x: int, y: int, 
                        flags: int, param: Any) -> None:
        """
        Mouse event handler.
        
        Logic:
        - If there are <4 calibration points -> add a calibration point.
        - After calibration, clicks only update HUD coordinates.
        """
        self.mouse_x, self.mouse_y = x, y

        if len(self.vision.calibration_points) >= 4:
            self._mouse_press_added_point = False
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_press_added_point = self._add_calibration_point_from_click(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if not self._mouse_press_added_point:
                self._add_calibration_point_from_click(x, y)
            self._mouse_press_added_point = False
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            self._add_calibration_point_from_click(x, y)

    def update_agent_state(self, *,
                           goal: Optional[str] = None,
                           stage: Optional[str] = None,
                           scene: Optional[Dict[str, Any]] = None,
                           plan: Optional[Dict[str, Any]] = None,
                           validation: Optional[Dict[str, Any]] = None,
                           execution: Optional[Dict[str, Any]] = None,
                           verification: Optional[Dict[str, Any]] = None) -> None:
        if goal is not None:
            self.goal = goal
        if stage is not None:
            self.stage = stage
        if scene is not None:
            self.scene = scene
        if plan is not None:
            self.proposed_plan = plan
        if validation is not None:
            self.validation_report = validation
        if execution is not None:
            self.execution_report = execution
        if verification is not None:
            self.verification_report = verification

    def clear_agent_state(self, *,
                          scene: bool = False,
                          plan: bool = False,
                          validation: bool = False,
                          execution: bool = False,
                          verification: bool = False) -> None:
        """Clears old overlays/reports so the UI does not show the previous step."""
        if scene:
            self.scene = None
        if plan:
            self.proposed_plan = None
        if validation:
            self.validation_report = None
        if execution:
            self.execution_report = None
        if verification:
            self.verification_report = None

    def close(self) -> None:
        """Releases the camera resource."""
        if self.cap.isOpened():
            self.cap.release()

    def _draw_text_lines(self, img: np.ndarray, lines: List[str],
                         x: int, y: int, color: Tuple[int, int, int],
                         scale: float = 0.45, line_h: int = 18) -> None:
        for idx, line in enumerate(lines):
            cv2.putText(
                img, line[:58], (x, y + idx * line_h),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1
            )

    def _draw_scene_overlay(self, img: np.ndarray) -> None:
        if not self.scene or self.vision.matrix is None:
            return
        for obj in self.scene.get("objects", []):
            bbox = obj.get("bbox")
            center = _as_ai_point(obj.get("center"))
            color = (0, 0, 255)
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                p1 = self.vision.get_screen_pixel_from_ai(int(bbox[0]), int(bbox[1]))
                p2 = self.vision.get_screen_pixel_from_ai(int(bbox[2]), int(bbox[3]))
                cv2.rectangle(img, p1, p2, color, 2)
                label = obj.get("label") or obj.get("type") or "obj"
                confidence = float(obj.get("confidence", 0.0) or 0.0)
                text = f"{obj.get('id', '?')} {label} {confidence:.2f}"
                cv2.putText(img, text, (p1[0], max(15, p1[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            if center:
                px = self.vision.get_screen_pixel_from_ai(center[0], center[1])
                cv2.circle(img, px, 4, color, -1)

    def _draw_action_overlay(self, img: np.ndarray) -> None:
        path = []
        if self.validation_report:
            path = self.validation_report.get("screen_path") or []
        if not path and self.proposed_plan and self.vision.matrix is not None:
            action = _action_payload(self.proposed_plan)
            action_type = _normalize_action_type(
                action.get("type", self.proposed_plan.get("action_type"))
            )
            point = _action_point(action) if action_type == "POINT_AT_OBJECT" else None
            if point:
                path = [list(self.vision.get_screen_pixel_from_ai(point[0], point[1]))]
            else:
                ai_path, _ = _action_path_points(action)
                if len(ai_path) >= 2:
                    path = [
                        list(self.vision.get_screen_pixel_from_ai(point[0], point[1]))
                        for point in ai_path
                    ]
        color = (255, 160, 0)
        if self.validation_report:
            color = (0, 220, 0) if self.validation_report.get("approved") else (0, 0, 255)
        if len(path) == 1:
            point = (int(path[0][0]), int(path[0][1]))
            cv2.circle(img, point, 8, color, 2)
            cv2.drawMarker(img, point, color, cv2.MARKER_CROSS, 18, 2)
        elif len(path) >= 2:
            for idx, (start, end) in enumerate(zip(path, path[1:])):
                p1 = (int(start[0]), int(start[1]))
                p2 = (int(end[0]), int(end[1]))
                if idx == len(path) - 2:
                    cv2.arrowedLine(img, p1, p2, color, 4)
                else:
                    cv2.line(img, p1, p2, color, 3)
                cv2.circle(img, p1, 4, color, -1)
            cv2.circle(img, (int(path[-1][0]), int(path[-1][1])), 4, color, -1)

    def _draw_agent_panel(self, img: np.ndarray) -> None:
        panel_w = max(160, AGENT_PANEL_WIDTH)
        panel_h = max(80, AGENT_PANEL_HEIGHT)
        x0 = max(10, img.shape[1] - panel_w)
        y0 = 10
        cv2.rectangle(
            img,
            (x0 - 6, y0 - 4),
            (img.shape[1] - 8, y0 + panel_h),
            (25, 25, 25),
            -1
        )
        cv2.rectangle(
            img,
            (x0 - 6, y0 - 4),
            (img.shape[1] - 8, y0 + panel_h),
            (90, 90, 90),
            1
        )

        lines = [
            f"Goal: {self.goal[:20] if self.goal else '-'}",
            f"Stage: {self.stage}",
        ]
        if self.scene:
            lines.append(f"Scene: {len(self.scene.get('objects', []))} objects")
        if self.proposed_plan:
            lines.append(f"Plan: {_normalize_action_type(self.proposed_plan.get('action_type'))}")
        if self.validation_report:
            lines.append(f"Safety: {self.validation_report.get('status')}")
        if self.execution_report:
            lines.append(f"Execution: {self.execution_report.get('status')}")
        if self.verification_report:
            lines.append(f"Verify: {self.verification_report.get('status')}")
        if self.robot is not None:
            state = self.robot.state
            lines.append(
                f"Commanded: X{state.commanded_x} Y{state.commanded_y} Z{state.commanded_z}"
            )
            lines.append(f"Gripper: {state.gripper_angle} deg | homed={state.homed}")

        max_lines = max(1, (panel_h - 10) // 12)
        self._draw_text_lines(
            img, lines[:max_lines], x0, y0 + 12, (230, 230, 230),
            scale=0.32, line_h=12
        )

    def _draw_interface(self, img: np.ndarray) -> None:
        """
        Draws the whole interface on the image.
        
        Elements:
        1. Red points: calibration.
        2. HUD: coordinates near the cursor.
        3. Agent/calibration mode hint.
        4. Calibration and robot status.
        """
        # 1. Calibration points (red)
        for point in self.vision.calibration_points:
            cv2.circle(img, (point[0], point[1]), 5, (0, 0, 255), -1)
        if len(self.vision.calibration_points) == 4:
            # Runtime order is TL,TR,BL,BR; draw as TL,TR,BR,BL to avoid a crossed polygon.
            tl, tr, bl, br = self.vision.calibration_points
            outline = np.array([tl, tr, br, bl], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [outline], True, (0, 255, 0), 2)

        # 2. HUD (robot coordinates near cursor)
        if self.vision.matrix is not None:
            rx, ry = self.vision.get_mouse_real_coords(self.mouse_x, self.mouse_y)
            
            # Text coordinates
            cv2.putText(img, f"X:{rx} Y:{ry}", 
                       (self.mouse_x + 15, self.mouse_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Crosshair
            cv2.line(img, (self.mouse_x - 10, self.mouse_y),
                    (self.mouse_x + 10, self.mouse_y), (0, 255, 0), 1)
            cv2.line(img, (self.mouse_x, self.mouse_y - 10),
                    (self.mouse_x, self.mouse_y + 10), (0, 255, 0), 1)
        
        # 3. Agent/calibration HUD (top-left corner)
        cv2.putText(img, f"OFFSET: X={OFFSET_X} Y={OFFSET_Y}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        if len(self.vision.calibration_points) < 4:
            mode_hint = "AGENT MODE | Click 4 A4 corners"
        else:
            mode_hint = "AGENT MODE | Autonomous mission control in terminal"
        cv2.putText(img, mode_hint,
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Camera calibration status
        cal_status = f"Calibration: {len(self.vision.calibration_points)}/4"
        color = (0, 255, 0) if len(self.vision.calibration_points) == 4 else (0, 165, 255)
        cv2.putText(img, cal_status, (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Robot connection status
        if self.robot is not None:
            if self.robot.sock:
                robot_status, robot_color = "ROBOT: ONLINE", (0, 255, 0)
            else:
                robot_status, robot_color = "ROBOT: SIMULATION", (0, 165, 255)
            cv2.putText(img, robot_status, (10, 115),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, robot_color, 1)

        self._draw_scene_overlay(img)
        self._draw_action_overlay(img)
        self._draw_agent_panel(img)


# ==========================================
# 10. MAIN LOGIC
# ==========================================
async def wait_for_manual_calibration(ui: MissionPlanner,
                                      vision: VisionSystem) -> bool:
    """Old manual mode: 4 clicks in TL, TR, BL, BR order."""
    agent_log("📷 Manual A4 calibration: click 4 corners in TL, TR, BL, BR order.")
    agent_log("   When 4/4, press [Enter] in the camera window. [R] reset, [Q] exit.")

    read_failures = 0
    while True:
        success, img = ui.cap.read()
        if not success:
            read_failures += 1
            if read_failures >= max(1, CAMERA_READ_RETRIES):
                agent_log(f"❌ Camera did not provide a frame after {read_failures} attempts.")
                return False
            await asyncio.sleep(CAMERA_READ_RETRY_DELAY_SECONDS)
            continue
        read_failures = 0

        ui._draw_interface(img)

        pts = len(vision.calibration_points)
        status_text = f"Manual calibration TL,TR,BL,BR: {pts}/4"
        if pts == 4:
            status_text += " OK! Press Enter."
        cv2.putText(img, status_text, (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("CONTROL PANEL", img)
        key = cv2.waitKey(30) & 0xFF

        if key in (27, ord('q')):
            return False

        if key == ord('r'):
            vision.reset()
            ui.reset_mouse_click_tracking()
            agent_log("🔄 Calibration reset")

        if key == 13 and pts == 4:
            ok, reason = self_check_calibration(vision, img)
            if not ok:
                agent_log(f"❌ Manual calibration self-check failed: {reason}")
                return False
            return True


async def wait_for_aruco_calibration(ui: MissionPlanner,
                                     vision: VisionSystem) -> bool:
    """A4 auto-calibration: each run live-detects markers again."""
    try:
        corner_ids = parse_aruco_corner_ids(ARUCO_CORNER_IDS)
    except Exception as e:
        agent_log(f"❌ ARUCO_CORNER_IDS invalid: {e}")
        return False

    try:
        detect = make_aruco_detector(ARUCO_DICTIONARY)
    except Exception as e:
        agent_log(f"❌ ArUco detector unavailable: {e}")
        return False

    required_ids = [
        corner_ids["tl"],
        corner_ids["tr"],
        corner_ids["bl"],
        corner_ids["br"],
    ]
    agent_log(
        "📷 ArUco A4 calibration: IDs TL,TR,BL,BR = "
        f"{required_ids}; output points TL,TR,BR,BL."
    )
    agent_log(
        f"   stable={ARUCO_STABLE_FRAMES}, jitter<={ARUCO_MAX_JITTER_PX}px, "
        f"min_side>={ARUCO_MIN_MARKER_SIDE_PX}px, "
        "geometry=marker_outer_edges, "
        f"timeout={ARUCO_TIMEOUT_SECONDS}s."
    )

    history: deque = deque(maxlen=max(ARUCO_STABLE_FRAMES, 30))
    stable_ok_count = 0
    last_status = ""
    last_status_log_at = 0.0
    last_H: Optional[np.ndarray] = None
    last_img_points: Optional[np.ndarray] = None
    saved_once = False
    last_point_source = ""
    started = time.monotonic()

    while time.monotonic() - started <= max(1.0, ARUCO_TIMEOUT_SECONDS):
        success, frame = ui.cap.read()
        if not success:
            await asyncio.sleep(CAMERA_READ_RETRY_DELAY_SECONDS)
            continue

        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _rejected = detect(gray)

        if ids is not None and hasattr(cv2, "aruco"):
            cv2.aruco.drawDetectedMarkers(display, corners, ids)

        markers = get_markers_by_id(corners, ids)
        img_points, problem, point_source = compute_image_a4_points(markers, corner_ids, frame)

        if problem:
            stable_ok_count = 0
            history.clear()
            status = problem
            _draw_overlay_text(display, status, (25, 45), (0, 0, 255), scale=0.8)
            _draw_overlay_text(
                display,
                f"Required TL,TR,BL,BR = {required_ids}",
                (25, 80),
                (0, 0, 255),
                scale=0.65,
            )
        else:
            if history:
                jump = _max_points_delta(history[-1], img_points)
                if jump > ARUCO_HISTORY_RESET_JUMP_PX:
                    history.clear()
                    stable_ok_count = 0
            history.append(img_points)
            median_points = median_img_points(history)
            H_img_to_a4 = aruco_homography_from_img_points(median_points)
            last_H = H_img_to_a4
            last_img_points = median_points
            last_point_source = point_source

            draw_aruco_calibration_overlay(
                display, H_img_to_a4, median_points, show_center=True
            )

            jit = aruco_jitter_px(history, min_samples=ARUCO_STABLE_FRAMES)
            min_side = min(markers[mid]["side_px"] for mid in required_ids)

            if min_side < ARUCO_MIN_MARKER_SIDE_PX:
                stable_ok_count = 0
                status = f"BAD: marker too small {min_side:.1f}px"
                _draw_overlay_text(display, status, (25, 45), (0, 0, 255), scale=0.8)
            elif jit > ARUCO_MAX_JITTER_PX:
                stable_ok_count = 0
                status = f"WAIT: jitter {jit:.2f}px"
                _draw_overlay_text(display, status, (25, 45), (0, 180, 255), scale=0.8)
            else:
                stable_ok_count += 1
                status = (
                    f"OK: green line = A4 stable "
                    f"{stable_ok_count}/{ARUCO_STABLE_FRAMES}, jitter {jit:.2f}px"
                )
                _draw_overlay_text(display, status, (25, 45), (0, 180, 0), scale=0.75)

            _draw_overlay_text(
                display,
                f"min marker side: {min_side:.1f}px | {point_source[:52]}",
                (25, 80),
                (0, 180, 0),
                scale=0.6,
            )
            _draw_overlay_text(
                display,
                "[S] save current stable frame | [Q] cancel",
                (25, 112),
                (255, 255, 0),
                scale=0.6,
            )

        now = time.monotonic()
        if status != last_status or now - last_status_log_at >= 1.5:
            agent_log(f"  ArUco: {status}")
            last_status = status
            last_status_log_at = now

        ui._draw_interface(display)
        cv2.imshow("CONTROL PANEL", display)
        key = cv2.waitKey(1) & 0xFF

        manual_save = key == ord("s") and last_H is not None and last_img_points is not None
        stable_ready = (
            last_H is not None and
            last_img_points is not None and
            stable_ok_count >= ARUCO_STABLE_FRAMES
        )
        if manual_save or stable_ready:
            final_points = median_img_points(history) if len(history) else last_img_points
            final_H = aruco_homography_from_img_points(final_points)
            try:
                vision.set_calibration_points(
                    aruco_points_to_runtime_calibration_points(final_points)
                )
            except Exception as e:
                agent_log(f"❌ ArUco calibration apply failed: {e}")
                return False

            ok, reason = self_check_calibration(vision, frame)
            if not ok:
                agent_log(f"❌ ArUco calibration self-check failed: {reason}")
                return False

            if ARUCO_AUTO_SAVE or manual_save:
                save_aruco_calibration(
                    ARUCO_CALIBRATION_FILE,
                    final_H,
                    corner_ids,
                    final_points,
                    method_note=(
                        "Manually saved by pressing S." if manual_save else
                        f"Auto-saved after {ARUCO_STABLE_FRAMES} stable frames. "
                        f"source={last_point_source}"
                    ),
                )
                saved_once = True
                agent_log(f"💾 SAVED calibration to {ARUCO_CALIBRATION_FILE}")

            final_display = frame.copy()
            ui._draw_interface(final_display)
            draw_aruco_calibration_overlay(
                final_display, final_H, final_points, show_center=False
            )
            saved_text = (
                f"SAVED calibration to {ARUCO_CALIBRATION_FILE}" if saved_once else
                "ArUco calibration ready"
            )
            _draw_overlay_text(final_display, saved_text, (25, 45), (0, 255, 255), scale=0.75)
            cv2.imshow("CONTROL PANEL", final_display)
            cv2.waitKey(1)
            agent_log("✅ ArUco calibration ready: fixed A4 frame stored in vision.calibration_points.")
            return True

        if key in (27, ord("q")):
            agent_log("⏹️ ArUco calibration cancelled.")
            return False

        await asyncio.sleep(0.01)

    agent_log(f"🛑 ArUco calibration timeout after {ARUCO_TIMEOUT_SECONDS:.1f}s.")
    return False


async def input_with_live_preview(ui: MissionPlanner, prompt: str) -> str:
    """
    Terminal input without freezing the OpenCV window.

    While the user thinks/types in the terminal, the camera preview continues
    reading live frames and drawing the saved calibration frame.
    """
    input_task = asyncio.create_task(asyncio.to_thread(input, prompt))
    try:
        return await wait_with_live_camera(
            ui,
            input_task,
            None,
            camera_enabled=True,
            camera_poll_seconds=LIVE_CAMERA_POLL_SECONDS,
        )
    finally:
        if not input_task.done():
            input_task.cancel()


async def choose_calibration_mode(ui: MissionPlanner,
                                  default_mode: str = CALIBRATION_MODE) -> str:
    """Ask user how to calibrate this run."""
    default_mode = normalize_calibration_mode(default_mode)
    while True:
        agent_log("\nChoose camera calibration:")
        agent_log("[M] Manual clicks TL, TR, BL, BR")
        agent_log("[A] ArUco markers")
        agent_log("[C] Auto: ArUco, then manual fallback")
        choice = await input_with_live_preview(
            ui, f"\nCalibration mode [{default_mode[0].upper()}]: "
        )
        mode = parse_calibration_mode_choice(choice, default_mode)
        if mode:
            return mode
        agent_log("⚠️ Unknown mode. Enter M, A, or C.")


async def wait_for_calibration(ui: MissionPlanner, vision: VisionSystem,
                               robot: RobotController) -> bool:
    """
    Calibrates the robot (terminal) and camera.
    CALIBRATION_MODE: m/manual, a/aruco, c/auto.
    """
    # --- Motor calibration in the terminal ---
    if robot.sock:
        ans = await asyncio.to_thread(
            input, "Calibrate robot motors? (y/n): "
        )
        if ans.strip().lower() == 'y':
            agent_log("🔧 Robot calibration...")
            await asyncio.to_thread(robot.startup_routine)
        await asyncio.to_thread(robot.open_gripper)
    else:
        agent_log("👻 Simulation: motor calibration skipped.")
        robot.mark_home(homed=True)
        await asyncio.to_thread(robot.open_gripper)

    if not ui.cap.isOpened():
        agent_log(f"❌ Camera did not open (CAMERA_INDEX={CAMERA_INDEX}).")
        return False

    vision.reset()
    ui.reset_mouse_click_tracking()
    agent_log("📐 Camera calibration starts fresh; saved JSON is not reused.")

    mode = await choose_calibration_mode(ui, CALIBRATION_MODE)
    agent_log(f"📐 Camera calibration mode: {mode}")

    if mode == "manual":
        return await wait_for_manual_calibration(ui, vision)

    if mode == "aruco":
        return await wait_for_aruco_calibration(ui, vision)

    if mode == "auto":
        aruco_ok = await wait_for_aruco_calibration(ui, vision)
        if aruco_ok:
            return True
        agent_log("↩️ ArUco calibration failed/timeout; falling back to manual calibration.")
        vision.reset()
        ui.reset_mouse_click_tracking()
        return await wait_for_manual_calibration(ui, vision)

    agent_log(f"⚠️ Unknown CALIBRATION_MODE={mode}; using manual.")
    return await wait_for_manual_calibration(ui, vision)


def render_ui_frame(ui: MissionPlanner, img: np.ndarray) -> None:
    display_img = img.copy()
    ui._draw_interface(display_img)
    cv2.imshow("CONTROL PANEL", display_img)
    cv2.waitKey(1)


async def wait_with_live_camera(ui: MissionPlanner,
                                task: "asyncio.Task[Any]",
                                latest_img: Optional[np.ndarray],
                                *,
                                camera_enabled: bool,
                                camera_poll_seconds: float,
                                stage: Optional[str] = None) -> Any:
    """Waits for an async task without freezing the OpenCV preview."""
    camera_task: Optional[asyncio.Task] = None
    last_camera_poll = 0.0
    poll_seconds = max(0.01, camera_poll_seconds)

    try:
        while not task.done():
            if stage is not None:
                ui.update_agent_state(stage=stage)

            now = time.monotonic()
            if (
                camera_enabled
                and camera_task is None
                and ui.cap.isOpened()
                and now - last_camera_poll >= poll_seconds
            ):
                camera_task = asyncio.create_task(asyncio.to_thread(ui.cap.read))
                last_camera_poll = now

            if camera_task is not None and camera_task.done():
                try:
                    success, live_img = camera_task.result()
                    if success:
                        latest_img = live_img
                except Exception as e:
                    log.warning("Camera read during live preview failed: %s", e)
                finally:
                    camera_task = None

            if latest_img is not None:
                render_ui_frame(ui, latest_img)
            await asyncio.sleep(UI_REFRESH_SECONDS)
    finally:
        if camera_task is not None and not camera_task.done():
            camera_task.cancel()

    return await task


def append_history(history: List[str], entry: str) -> None:
    history.append(entry)
    if len(history) > HISTORY_MAX_ENTRIES:
        del history[:-HISTORY_MAX_ENTRIES]


def append_planner_feedback(history: List[str], entry: str,
                            verification: Dict[str, Any]) -> None:
    object_id = verification.get("object_id")
    if object_id and verification.get("status") == "SUCCESS":
        marker = f"object={object_id} "
        history[:] = [old for old in history if marker not in old]
    append_history(history, entry)


def build_planner_context(history: List[str]) -> str:
    if not history:
        return ""
    context = "\n".join(history[-AI_CONTEXT_MAX_ENTRIES:])
    if len(context) > AI_CONTEXT_MAX_CHARS:
        context = context[-AI_CONTEXT_MAX_CHARS:]
    return context


async def ask_human_checkpoint(label: str,
                               auto_approve: bool,
                               ui: Optional[MissionPlanner] = None) -> Tuple[str, bool]:
    """
    Terminal checkpoint between agent phases.

    Returns:
        (action, auto_approve), where action:
        - continue: go to the next phase
        - skip: skip the rest of the current step
        - stop: stop the mission
    """
    if auto_approve:
        agent_log(f"  ⏩ {label}: auto-approve enabled")
        return "continue", True

    agent_log(
        f"\n⏸️  {label}: [Enter/Y] continue | [A] auto-approve continue | "
        "[S] skip this step | [C] stop mission"
    )
    if ui is not None:
        choice = await input_with_live_preview(ui, "> ")
    else:
        choice = await asyncio.to_thread(input, "> ")
    choice = choice.strip().lower()

    if choice in ("", "y", "yes", "y", "continue"):
        return "continue", False
    if choice in ("a", "auto", "autoapprove", "auto-approve"):
        agent_log("  ✅ Auto-approve enabled until the end of this mission.")
        return "continue", True
    if choice in ("s", "skip", "skip"):
        return "skip", False
    if choice in ("c", "q", "stop", "cancel", "stop"):
        return "stop", False

    agent_log("  ⚠️ Unknown choice, continuing by default.")
    return "continue", False


async def ask_before_next_agent_step(ui: MissionPlanner, step_num: int) -> bool:
    """Manual-approve checkpoint before the photo+LLM+execution cycle."""
    agent_log(
        f"\n⏸️  Manual approve: ready to run agent step #{step_num}? "
        "[Enter/Y] yes | [N/C] stop"
    )
    choice = await input_with_live_preview(ui, "> ")
    choice = choice.strip().lower()
    if choice in ("", "y", "yes", "y", "yes", "go", "continue"):
        return True
    return False


def _read_multiline_from_char_reader(read_char: Any) -> str:
    """Core reader for long pasted text. Ends on a line containing END or Ctrl-D."""
    lines: List[str] = []
    current: List[str] = []

    while True:
        ch = read_char(1)
        if ch == "" or ch == "\x04":
            break
        if ch == "\r":
            ch = "\n"
        if ch == "\n":
            line = "".join(current)
            if line.strip() == "END":
                break
            lines.append(line)
            current = []
            continue
        if ch in ("\b", "\x7f"):
            if current:
                current.pop()
            continue
        current.append(ch)

    if current:
        line = "".join(current)
        if line.strip() != "END":
            lines.append(line)
    return "\n".join(lines).strip()


def _read_multiline_terminal_raw() -> str:
    """
    Reads directly from the terminal without canonical line buffering.

    macOS/Linux canonical input can reject very long pasted single lines with
    a bell. Disabling ICANON here lets large prompts paste as one blob.
    """
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    new_attrs = termios.tcgetattr(fd)
    new_attrs[3] = new_attrs[3] & ~termios.ICANON
    new_attrs[6][termios.VMIN] = 1
    new_attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSADRAIN, new_attrs)
    try:
        return _read_multiline_from_char_reader(sys.stdin.read)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def _read_multiline_with_input() -> str:
    lines: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def read_multiline_terminal_text(prompt: str) -> str:
    """
    Reads long manual text from the terminal.

    Finish with a separate END line or Ctrl-D. In TTY, reads characters directly,
    so macOS terminal does not cut very long pasted single-line text.
    """
    print(prompt)
    print(
        "Paste any long text as one chunk or many lines. "
        "Finish: separate END line or Ctrl-D."
    )
    if sys.stdin.isatty():
        return _read_multiline_terminal_raw()
    return _read_multiline_with_input()


async def read_fresh_camera_frame(ui: MissionPlanner) -> np.ndarray:
    if not ui.cap.isOpened():
        raise CameraFrameError(f"Camera is not open (CAMERA_INDEX={CAMERA_INDEX})")

    await asyncio.sleep(CAMERA_SETTLE_SECONDS)
    for _ in range(max(0, CAMERA_FLUSH_FRAMES)):
        ui.cap.grab()

    for _ in range(max(1, CAMERA_READ_RETRIES)):
        success, img = ui.cap.read()
        if success:
            return img
        await asyncio.sleep(CAMERA_READ_RETRY_DELAY_SECONDS)

    raise CameraFrameError("Camera did not provide a fresh frame")


async def execute_compiled_action_with_ui(ui: MissionPlanner,
                                          img: np.ndarray,
                                          robot: RobotController,
                                          compiled: Dict[str, Any]) -> Dict[str, Any]:
    task = asyncio.create_task(
        asyncio.to_thread(execute_compiled_action, robot, compiled)
    )
    return await wait_with_live_camera(
        ui,
        task,
        img,
        camera_enabled=EXECUTION_LIVE_CAMERA,
        camera_poll_seconds=EXECUTION_CAMERA_POLL_SECONDS,
        stage="EXECUTION",
    )


def _stability_gray(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)


async def wait_for_post_execution_stability(ui: MissionPlanner) -> bool:
    """
    Local barrier between robot execution and any next AI request.
    It does not send a photo to the LLM: it only waits until the live camera stops
    changing, meaning the arm/scene has physically stabilized.
    """
    if not POST_EXECUTION_STABILITY_CHECK:
        return True
    if not ui.cap.isOpened():
        return False

    required = max(1, POST_EXECUTION_STABLE_FRAMES)
    threshold = max(0.0, POST_EXECUTION_STABILITY_THRESHOLD)
    timeout = max(1.0, POST_EXECUTION_STABILITY_TIMEOUT_SECONDS)
    poll = max(0.05, POST_EXECUTION_STABILITY_POLL_SECONDS)

    agent_log(
        "  ⏳ WAIT_HOME/STABLE: waiting for a stable frame before the next AI "
        f"({required} frames, threshold={threshold})."
    )

    started = time.monotonic()
    previous: Optional[np.ndarray] = None
    stable_count = 0
    last_diff: Optional[float] = None

    while time.monotonic() - started <= timeout:
        success, img = await asyncio.to_thread(ui.cap.read)
        if not success:
            await asyncio.sleep(poll)
            continue

        current = _stability_gray(img)
        if previous is not None:
            last_diff = float(np.mean(cv2.absdiff(current, previous)))
            if last_diff <= threshold:
                stable_count += 1
            else:
                stable_count = 0
        previous = current

        ui.update_agent_state(
            stage=f"WAIT_HOME/STABLE {stable_count}/{required}"
        )
        render_ui_frame(ui, img)

        if stable_count >= required:
            elapsed = time.monotonic() - started
            agent_log(
                f"  ✅ WAIT_HOME/STABLE: frame stable "
                f"({elapsed:.1f}s, diff={last_diff:.2f})."
            )
            return True

        await asyncio.sleep(poll)

    if POST_EXECUTION_STABILITY_STRICT:
        agent_log(
            "  🛑 WAIT_HOME/STABLE: timeout, NOT sending the next frame to AI "
            f"({timeout:.1f}s, last diff={last_diff})."
        )
        return False

    agent_log(
        "  ⚠️ WAIT_HOME/STABLE: timeout, continuing; the next AI will take a fresh frame "
        f"({timeout:.1f}s, last diff={last_diff})."
    )
    return True


def log_scene_summary(scene: Dict[str, Any]) -> None:
    agent_log(f"  Scene: {scene.get('summary', '')}")
    for obj in scene.get("objects", [])[:8]:
        agent_log(
            "   - "
            f"{obj.get('id')} type={obj.get('type')} "
            f"label={obj.get('label')} center={obj.get('center')} "
            f"conf={obj.get('confidence')}"
        )


async def ask_agent_step_for_frame(img: np.ndarray, vision: VisionSystem,
                                   robot: RobotController, goal: str,
                                   context: str = "") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if robot.execution_lock.locked():
        raise RuntimeError("AI call blocked: robot execution is still in progress")
    warped = crop_a4_from_image(img, vision.calibration_points)
    img_bytes = encode_image_to_jpeg_bytes(warped)
    return await ask_ai_scene_and_next_action(
        goal, img_bytes, robot.state, context
    )


async def capture_current_agent_step(ui: MissionPlanner, vision: VisionSystem,
                                     robot: RobotController, goal: str,
                                     stage: str,
                                     context: str = "") -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    ui.clear_agent_state(scene=True, plan=True, validation=True)
    ui.update_agent_state(goal=goal, stage=f"{stage}: CAPTURE")

    img = await read_fresh_camera_frame(ui)

    render_ui_frame(ui, img)

    ai_task = asyncio.create_task(
        ask_agent_step_for_frame(img, vision, robot, goal, context)
    )
    scene, plan = await wait_with_live_camera(
        ui,
        ai_task,
        img,
        camera_enabled=LLM_LIVE_CAMERA,
        camera_poll_seconds=LLM_CAMERA_POLL_SECONDS,
        stage=f"{stage}: LLM WAIT",
    )

    ui.update_agent_state(stage=f"{stage}: SCENE+PLAN", scene=scene, plan=plan)
    render_ui_frame(ui, img)
    log_scene_summary(scene)
    return img, scene, plan


async def run_agent_mission(ui: MissionPlanner, vision: VisionSystem,
                            robot: RobotController, goal: str,
                            *,
                            pre_step_checkpoint: bool = False,
                            auto_approve_phases: Optional[bool] = None) -> None:
    """
    Runs one agent mission:
    image+goal → observed_scene+plan → validate → act → wait stable → next image+goal.

    Runtime does not make a separate scene-only LLM request after motion. The current
    motion result enters the next combined Scene+Plan API as a fresh photo
    + history feedback.

    Args:
        ui: UI planner (for camera and visualization)
        vision: Vision system (for coordinates)
        robot: Robot controller
        goal: Text goal from the user
        pre_step_checkpoint: ask before each photo+LLM+execution step
        auto_approve_phases: override for Scene/Safety/Execution checkpoints
    """
    history: List[str] = []
    attempted_steps = 0
    total_steps = 0
    auto_approve = (
        HUMAN_REVIEW_DEFAULT_AUTO_APPROVE
        if auto_approve_phases is None else
        auto_approve_phases
    )

    agent_log(f"\n{'='*60}")
    agent_log(f"🎯 MISSION: {goal}")
    agent_log(f"{'='*60}")
    if auto_approve:
        agent_log("⏩ Human checkpoints: auto-approve enabled through env.")

    await asyncio.to_thread(robot.exercise_gripper_before_mission)

    while True:
        agent_log(f"\n--- Batch: up to {MAX_ACTIONS_PER_BATCH} full agent cycles ---")

        mission_done = False

        for step_num in range(1, MAX_ACTIONS_PER_BATCH + 1):
            next_step_number = attempted_steps + 1
            if pre_step_checkpoint:
                ready = await ask_before_next_agent_step(ui, next_step_number)
                if not ready:
                    agent_log("⏹️  Mission stopped before the next LLM request.")
                    return

            ui.clear_agent_state(
                scene=True,
                plan=True,
                validation=True,
                execution=True,
                verification=True
            )

            attempted_steps += 1
            current_step = attempted_steps
            history_text = build_planner_context(history)
            try:
                before_img, before_scene, plan = await capture_current_agent_step(
                    ui, vision, robot, goal, "BEFORE", history_text
                )
            except CameraFrameError as e:
                agent_log(f"❌ CAMERA error: {e}")
                append_history(history, f"[STEP {current_step}] CAMERA ERROR: {e}")
                continue
            except Exception as e:
                agent_log(f"❌ SCENE+PLAN AI error: {e}")
                append_history(history, f"[STEP {current_step}] SCENE+PLAN AI ERROR: {e}")
                continue

            agent_log(f"\n  Step {step_num}/{MAX_ACTIONS_PER_BATCH} (total: {current_step})")
            agent_log(f"  OBSERVED SCENE JSON:\n{_json_pretty(before_scene)}")

            status = plan.get('status', 'UNKNOWN')
            reasoning = plan.get('reasoning', '')

            ui.update_agent_state(stage="SCENE+PLAN", scene=before_scene, plan=plan)
            render_ui_frame(ui, before_img)

            agent_log(f"  STATUS:  {status}")
            agent_log(f"  ACTION:  {_normalize_action_type(plan.get('action_type'))}")
            agent_log(f"  REASON: {reasoning}")
            agent_log(f"  ACTION JSON:\n{_json_pretty(plan)}")

            if status == 'COMPLETED':
                mission_done = True
                break

            if status == 'BLOCKED':
                agent_log(f"  🛑 BLOCKED: {reasoning}")
                append_history(
                    history,
                    f"[STEP {current_step}] BLOCKED: {reasoning}"
                )
                return

            if status == 'UNCERTAIN':
                agent_log(f"  ⚠️ UNCERTAIN: {reasoning}")
                append_history(
                    history,
                    f"[STEP {current_step}] UNCERTAIN: {reasoning}"
                )
                continue

            if status != 'CONTINUE':
                agent_log(f"  ⚠️ Unknown status: {status}, skipping")
                append_history(
                    history,
                    f"[STEP {current_step}] SKIPPED: unknown status '{status}'."
                )
                continue

            scene_checkpoint_label = (
                "Scene+plan ready. Proceed to safety validation?"
                if HUMAN_REVIEW_EXECUTION_CHECKPOINT else
                "Scene+plan ready. Check safety and execute motion?"
            )
            decision, auto_approve = await ask_human_checkpoint(
                scene_checkpoint_label,
                auto_approve,
                ui
            )
            if decision == "stop":
                agent_log("⏹️  Mission stopped by user after Scene+Plan.")
                return
            if decision == "skip":
                append_history(
                    history,
                    f"[STEP {current_step}] SKIPPED_AFTER_SCENE_PLAN: validation/execution did not run."
                )
                continue

            validation = compile_action_to_commands(plan, vision, robot, before_scene)
            ui.update_agent_state(stage="VALIDATION", validation=validation)
            render_ui_frame(ui, before_img)
            agent_log(f"  VALIDATION JSON:\n{_json_pretty(validation)}")

            if validation.get("approved"):
                agent_log(f"  ✅ VALIDATION: {validation.get('status')}")
                for msg in validation.get("messages", []):
                    agent_log(f"   - {msg}")
            else:
                agent_log(f"  🛑 VALIDATION: {validation.get('status')}")
                for err in validation.get("errors", []):
                    agent_log(f"   - {err}")
                execution = {
                    "status": "SAFETY_REJECTED",
                    "success": False,
                    "message": "; ".join(validation.get("errors", [])),
                    "robot_state": robot.state.as_dict(),
                }
                verification = {
                    "status": "SAFETY_REJECTED",
                    "success": False,
                    "reason": execution.get("message", "Validation rejected action"),
                }
                ui.update_agent_state(
                    stage="REJECTED",
                    execution=execution,
                    verification=verification
                )
                render_ui_frame(ui, before_img)
                append_history(
                    history,
                    history_entry(current_step, plan, validation, execution, verification)
                )
                continue

            if validation.get("status") == "NO_OP" and not validation.get("commands"):
                action = _action_payload(plan)
                expected = plan.get("expected_result") or {}
                object_id = expected.get("object_id") or action.get("object_id")
                target_center = _as_ai_point(expected.get("target_center"))
                obj = _find_object(before_scene, object_id) if object_id else None
                actual_center = _as_ai_point(obj.get("center")) if obj else None
                execution = {
                    "status": "SKIPPED",
                    "success": True,
                    "message": "; ".join(validation.get("messages", [])),
                    "robot_state": robot.state.as_dict(),
                }
                verification = {
                    "status": "SUCCESS",
                    "success": True,
                    "reason": execution["message"],
                    "object_id": object_id,
                    "expected_center": target_center,
                    "actual_center": actual_center,
                }
                ui.update_agent_state(
                    stage="NO_OP_REPLAN",
                    execution=execution,
                    verification=verification
                )
                render_ui_frame(ui, before_img)
                append_planner_feedback(
                    history,
                    history_entry(current_step, plan, validation, execution, verification),
                    verification
                )
                agent_log("  ↪️  NO_OP: physical motion is not needed; moving to replan.")
                continue

            if HUMAN_REVIEW_EXECUTION_CHECKPOINT:
                decision, auto_approve = await ask_human_checkpoint(
                    "Plan + safety ready. Execute the action with the robot?",
                    auto_approve,
                    ui
                )
                if decision == "stop":
                    agent_log("⏹️  Mission stopped by user before execution.")
                    return
                if decision == "skip":
                    execution = {
                        "status": "USER_SKIPPED",
                        "success": False,
                        "message": "User skipped execution after validation",
                        "robot_state": robot.state.as_dict(),
                    }
                    verification = {
                        "status": "USER_SKIPPED",
                        "success": False,
                        "reason": "Execution skipped by user",
                    }
                    ui.update_agent_state(
                        stage="USER_SKIPPED",
                        execution=execution,
                        verification=verification
                    )
                    render_ui_frame(ui, before_img)
                    append_history(
                        history,
                        history_entry(current_step, plan, validation, execution, verification)
                    )
                    continue

            ui.update_agent_state(stage="EXECUTION")
            render_ui_frame(ui, before_img)
            execution = await execute_compiled_action_with_ui(
                ui, before_img, robot, validation
            )
            ui.update_agent_state(stage="EXECUTION_DONE", execution=execution)
            render_ui_frame(ui, before_img)
            agent_log(f"  🤖 EXECUTION: {execution.get('status')} | {execution.get('message')}")

            if not execution.get("success"):
                verification = {
                    "status": execution.get("status", "EXECUTION_ERROR"),
                    "success": False,
                    "reason": execution.get("message", "Execution failed"),
                }
                ui.update_agent_state(stage="VERIFY", verification=verification)
                render_ui_frame(ui, before_img)
                total_steps += 1
                append_history(
                    history,
                    history_entry(current_step, plan, validation, execution, verification)
                )
                continue

            stable = await wait_for_post_execution_stability(ui)
            if not stable:
                verification = {
                    "status": "WAIT_HOME_TIMEOUT",
                    "success": False,
                    "reason": "Frame did not stabilize after execution; AI request blocked.",
                }
                ui.update_agent_state(stage="WAIT_HOME_TIMEOUT", verification=verification)
                render_ui_frame(ui, before_img)
                total_steps += 1
                append_history(
                    history,
                    history_entry(current_step, plan, validation, execution, verification)
                )
                return

            action = _action_payload(plan)
            expected = plan.get("expected_result") or {}
            action_path, _ = _action_path_points(action)
            expected_center = (
                _as_ai_point(expected.get("target_center")) or
                _as_ai_point(action.get("target")) or
                _as_ai_point(action.get("end")) or
                (action_path[-1] if action_path else None)
            )
            verification = {
                "status": "PENDING_NEXT_OBSERVATION",
                "success": True,
                "reason": (
                    "Execution finished and robot returned HOME; skipped separate "
                    "scene-only AI. Next API 1/1 will observe the result and plan. "
                    "Robot is empty-handed after this step; do not continue as if "
                    "it is still holding an object."
                ),
                "object_id": expected.get("object_id") or action.get("object_id"),
                "expected_center": expected_center,
                "actual_center": None,
            }
            ui.update_agent_state(stage="VERIFY_DEFERRED", verification=verification)
            render_ui_frame(ui, before_img)
            agent_log(
                "  🔎 VERIFY: PENDING_NEXT_OBSERVATION | "
                "scene-only API skipped; the next image+goal API will create observed_scene+plan"
            )

            total_steps += 1
            if should_remember_for_planner(validation, execution, verification):
                append_planner_feedback(
                    history,
                    history_entry(current_step, plan, validation, execution, verification),
                    verification
                )
            agent_log(f"  ✅ Cycle complete ({total_steps} physical/logical actions)")

        # === CHECKPOINT ===
        if mission_done:
            agent_log(f"\n{'='*60}")
            agent_log(f"🏁 MISSION COMPLETED in {total_steps} steps!")
            agent_log(f"{'='*60}")
            return

        if pre_step_checkpoint:
            continue

        # Ask the user
        agent_log(f"\n⏸️  CHECKPOINT — completed {total_steps} steps.")
        user = await input_with_live_preview(ui, "Continue? (y=yes / n=stop): ")
        if user.strip().lower() != 'y':
            agent_log("⏹️  Mission stopped by user.")
            return


async def choose_next_work_item(ui: MissionPlanner) -> Tuple[str, str]:
    while True:
        agent_log("\nChoose mission:")
        agent_log("[D] Default demo")
        agent_log("[M] Manual / natural-language instruction")
        agent_log("[A] Manual approve / ask before every LLM step")
        agent_log("[T] Test robot movement (no LLM)")
        agent_log("[C] Cancel / Exit")
        choice = await input_with_live_preview(ui, "\n> ")
        choice = choice.strip().lower()

        if choice in ("d", "default"):
            return "mission", DEFAULT_GOAL
        if choice in ("m", "manual"):
            text = await asyncio.to_thread(
                read_multiline_terminal_text,
                "Enter manual instruction:"
            )
            return "mission", text.strip()
        if choice in ("a", "approve", "manual-approve", "manual_approve"):
            text = await asyncio.to_thread(
                read_multiline_terminal_text,
                "Enter manual-approve instruction:"
            )
            return "mission_manual_approve", text.strip()
        if choice in ("t", "test"):
            return "test", ""
        if choice in ("c", "q", "cancel", "exit"):
            return "exit", ""
        agent_log("⚠️ Unknown choice. Enter D, M, A, T, or C.")


async def run_robot_test_menu(vision: VisionSystem, robot: RobotController) -> None:
    agent_log("\nRobot test (without LLM):")
    agent_log(f"[1] Move forward {TEST_MOVE_DELTA_MM} mm")
    agent_log(f"[2] Move backward {TEST_MOVE_DELTA_MM} mm")
    agent_log(f"[3] Move left {TEST_MOVE_DELTA_MM} mm")
    agent_log(f"[4] Move right {TEST_MOVE_DELTA_MM} mm")
    agent_log(f"[5] Move up {TEST_MOVE_DELTA_MM} mm")
    agent_log(f"[6] Move down {TEST_MOVE_DELTA_MM} mm")
    agent_log("[7] Go home")
    agent_log("[8] Open gripper")
    agent_log("[9] Close gripper")
    agent_log("[C] Cancel")

    choice = await asyncio.to_thread(input, "> ")
    choice = choice.strip().lower()
    plans = {
        "1": {
            "action_type": "MOVE_ARM_RELATIVE",
            "action": {"type": "MOVE_ARM_RELATIVE", "delta_mm": {"x": 0, "y": TEST_MOVE_DELTA_MM, "z": 0}},
            "reasoning": f"Deterministic test: move forward {TEST_MOVE_DELTA_MM} mm",
        },
        "2": {
            "action_type": "MOVE_ARM_RELATIVE",
            "action": {"type": "MOVE_ARM_RELATIVE", "delta_mm": {"x": 0, "y": -TEST_MOVE_DELTA_MM, "z": 0}},
            "reasoning": f"Deterministic test: move backward {TEST_MOVE_DELTA_MM} mm",
        },
        "3": {
            "action_type": "MOVE_ARM_RELATIVE",
            "action": {"type": "MOVE_ARM_RELATIVE", "delta_mm": {"x": TEST_MOVE_DELTA_MM, "y": 0, "z": 0}},
            "reasoning": f"Deterministic test: move left {TEST_MOVE_DELTA_MM} mm",
        },
        "4": {
            "action_type": "MOVE_ARM_RELATIVE",
            "action": {"type": "MOVE_ARM_RELATIVE", "delta_mm": {"x": -TEST_MOVE_DELTA_MM, "y": 0, "z": 0}},
            "reasoning": f"Deterministic test: move right {TEST_MOVE_DELTA_MM} mm",
        },
        "5": {
            "action_type": "MOVE_ARM_RELATIVE",
            "action": {"type": "MOVE_ARM_RELATIVE", "delta_mm": {"x": 0, "y": 0, "z": TEST_MOVE_DELTA_MM}},
            "reasoning": f"Deterministic test: move up {TEST_MOVE_DELTA_MM} mm",
        },
        "6": {
            "action_type": "MOVE_ARM_RELATIVE",
            "action": {"type": "MOVE_ARM_RELATIVE", "delta_mm": {"x": 0, "y": 0, "z": -TEST_MOVE_DELTA_MM}},
            "reasoning": f"Deterministic test: move down {TEST_MOVE_DELTA_MM} mm",
        },
        "7": {
            "action_type": "GO_HOME",
            "action": {"type": "GO_HOME"},
            "reasoning": "Deterministic test: go home",
        },
        "8": {
            "action_type": "SET_GRIPPER",
            "action": {"type": "SET_GRIPPER", "gripper_angle": ANGLE_OPEN},
            "reasoning": "Deterministic test: open gripper",
        },
        "9": {
            "action_type": "SET_GRIPPER",
            "action": {"type": "SET_GRIPPER", "gripper_angle": ANGLE_CLOSE},
            "reasoning": "Deterministic test: close gripper",
        },
    }
    if choice in ("c", "q", "cancel"):
        agent_log("↩️  Test canceled.")
        return
    plan = plans.get(choice)
    if not plan:
        agent_log("⚠️ Unknown test option.")
        return
    plan["status"] = "CONTINUE"
    plan["expected_result"] = {}

    validation = compile_action_to_commands(plan, vision, robot)
    agent_log(f"Validation: {validation.get('status')}")
    for msg in validation.get("messages", []):
        agent_log(f" - {msg}")
    for err in validation.get("errors", []):
        agent_log(f" - {err}")
    execution = await asyncio.to_thread(execute_compiled_action, robot, validation)
    agent_log(f"Execution: {execution.get('status')} | {execution.get('message')}")
    agent_log(f"Robot state: {_json_pretty(robot.state.as_dict())}")


async def agentic_main() -> None:
    """
    The only active launch mode: agent loop.

    Flow:
    1. Connect to the robot
    2. Motor calibration (terminal) + camera (4 A4 clicks)
    3. Terminal shows the mission/test menu
    4. The agent autonomously runs batches of 6 closed-loop cycles
    5. At checkpoints it asks: continue?
    6. After a mission: new goal or exit
    """
    agent_log("\n" + "=" * 60)
    agent_log("🤖 AGENT MODE")
    agent_log("=" * 60)
    agent_log(f"🧠 AI model: {AI_MODEL}")

    robot = RobotController()
    vision = VisionSystem()
    ui = MissionPlanner(vision)

    try:
        if robot.connect():
            agent_log("✅ Robot connected.")
        else:
            agent_log("👻 SIMULATION mode.")
        ui.robot = robot

        # --- Step 1: Calibration ---
        ok = await wait_for_calibration(ui, vision, robot)
        if not ok:
            return

        agent_log("✅ Calibration ready!\n")

        # --- Step 2: Mission/test loop ---
        while True:
            mode, payload = await choose_next_work_item(ui)

            if mode == "exit":
                break
            if mode == "test":
                await run_robot_test_menu(vision, robot)
                agent_log("\n" + "-" * 60)
                continue

            goal = payload if payload else DEFAULT_GOAL
            if mode == "mission_manual_approve":
                await run_agent_mission(
                    ui, vision, robot, goal,
                    pre_step_checkpoint=True,
                    auto_approve_phases=True
                )
            else:
                await run_agent_mission(ui, vision, robot, goal)

            agent_log("\n" + "-" * 60)
    finally:
        # --- Shutdown ---
        robot.close()
        ui.close()
        cv2.destroyAllWindows()
        agent_log("👋 Agent finished.")


# ==========================================
# 11. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    asyncio.run(agentic_main())
