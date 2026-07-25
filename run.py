import cv2
import tempfile
import numpy as np
import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.title("object detection by basmala galal")
st.set_page_config(
    page_title="yolo basmala galal",
    page_icon="🧊"
)

st.header(" yolo object detection")
st.sidebar.header(" model details")


task = st.sidebar.radio("task", ["detection","segmentation","pose estimation"])
confidance_value = float(st.sidebar.slider("confidence value", 25, 100, 40))/100

if task == "detection":
    model = YOLO("weights/yolov8n.pt")
elif task == "segmentation":
    model = YOLO("weights/yolov8n-seg.pt")
elif task == "pose estimation":
    model = YOLO("weights/yolov8n-pose.pt") 
    
source = st.sidebar