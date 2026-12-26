"""Data directories only. Always import the scripts shipped with this checkout."""
import os
from pathlib import Path

ROOT = Path(os.environ.get('PILIVR_DA2_ROOT', Path(__file__).resolve().parents[3] / 'PiliVR_DA2_Opt')).resolve()
R4_DIR = ROOT / 'r4_depth_1225'
R5_DIR = ROOT / 'r5_depth_1225'
R6_DIR = ROOT / 'r6_depth_1225'
RC_DIR = ROOT / 'next_depth_1224/replay_cache'
CALIB_DIR = R5_DIR / 'r5_calib_clips'
