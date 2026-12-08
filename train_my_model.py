import os
from ultralytics import YOLO

# 1. Path jahan tumne abhi data.yaml rakhi hai
data_yaml_path = r'D:\college document\program-practice\Python projects\AI_Surveillance_system\dataset\archive\data\data.yaml'

print("--- Step 1: Checking File Location ---")
if os.path.exists(data_yaml_path):
    print(" Bhai, file mil gayi! Location ekdum sahi hai.")
    
    print("--- Step 2: Loading YOLOv8 Model ---")
    # Nano model use kar rahe hain taaki i7 par load na pade
    model = YOLO('yolov8n.pt') 

    print("--- Step 3: Training Starting (Sabr rakho...) ---")
    # Training command
    model.train(
        data=data_yaml_path,
        epochs=30,           # 30 baar scan karega pure data ko
        imgsz=416,           # Image size chota rakha hai speed ke liye
        batch=4,             # 16GB RAM ke liye perfect hai
        device='cpu',        # Intel i7 (Iris Xe) ke liye CPU best hai
        name='security_run'  # Is naam se results save honge
    )
    print("--- Training Khatam! ---")

else:
    print(" Error: Bhai, abhi bhi 'data.yaml' us folder mein nahi dikh rahi!")
    print(f"Check karo is raste par: {os.path.dirname(data_yaml_path)}")