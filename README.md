[index.html.txt](https://github.com/user-attachments/files/29337677/index.html.txt)
[script.js..t[webcamera.py](https://github.com/user-attachments/files/29337695/webcamera.py)xt](https://github.com/user-attachments/files/29337679/script.js.txt)[style.css.txt](https://github.com/user-attachments/files/29337680/style.css.txt)[skin_acne.py](https://github.com/user-attachments/files/29337688/skin_acne.py)import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time
from datetime import datetime
import os

class WebcamDetector:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        
        # Video capture object
        self.video = None
        self.is_running = False
        
        # Detection flags
        self.detect_faces = True
        self.detect_eyes = False
        self.detect_smile = False
        
        # Initialize classifiers
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )
        
        # Create GUI elements
        self.create_widgets()
        
        # Bind window close event
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        self.window.geometry("800x600")
        
    def create_widgets(self):
        # Main frame
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Video panel
        self.video_panel = ttk.Label(main_frame)
        self.video_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Control panel
        control_frame = ttk.Frame(main_frame, width=200)
        control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        control_frame.pack_propagate(False)
        
        # Title
        title_label = ttk.Label(control_frame, text="Webcam Detection", 
                                font=('Arial', 14, 'bold'))
        title_label.pack(pady=(0, 10))
        
        # Camera selection
        cam_frame = ttk.LabelFrame(control_frame, text="Camera Settings", padding=10)
        cam_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(cam_frame, text="Camera ID:").pack(anchor=tk.W)
        self.cam_id = tk.StringVar(value="0")
        cam_entry = ttk.Entry(cam_frame, textvariable=self.cam_id, width=10)
        cam_entry.pack(anchor=tk.W, pady=(0, 5))
        
        self.start_btn = ttk.Button(cam_frame, text="Start Camera", 
                                    command=self.start_camera)
        self.start_btn.pack(fill=tk.X)
        
        # Detection options
        detect_frame = ttk.LabelFrame(control_frame, text="Detection Options", padding=10)
        detect_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.face_var = tk.BooleanVar(value=True)
        face_check = ttk.Checkbutton(detect_frame, text="Face Detection", 
                                     variable=self.face_var, command=self.toggle_face)
        face_check.pack(anchor=tk.W)
        
        self.eye_var = tk.BooleanVar(value=False)
        eye_check = ttk.Checkbutton(detect_frame, text="Eye Detection", 
                                    variable=self.eye_var, command=self.toggle_eye)
        eye_check.pack(anchor=tk.W)
        
        self.smile_var = tk.BooleanVar(value=False)
        smile_check = ttk.Checkbutton(detect_frame, text="Smile Detection", 
                                      variable=self.smile_var, command=self.toggle_smile)
        smile_check.pack(anchor=tk.W)
        
        # Control buttons
        control_btns = ttk.LabelFrame(control_frame, text="Controls", padding=10)
        control_btns.pack(fill=tk.X, pady=(0, 10))
        
        self.capture_btn = ttk.Button(control_btns, text="Capture Photo", 
                                      command=self.capture_photo, state=tk.DISABLED)
        self.capture_btn.pack(fill=tk.X, pady=(0, 5))
        
        self.record_btn = ttk.Button(control_btns, text="Start Recording", 
                                     command=self.toggle_recording, state=tk.DISABLED)
        self.record_btn.pack(fill=tk.X)
        
        # Status display
        status_frame = ttk.LabelFrame(control_frame, text="Status", padding=10)
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.status_label = ttk.Label(status_frame, text="Camera: Stopped")
        self.status_label.pack()
        
        self.fps_label = ttk.Label(status_frame, text="FPS: 0")
        self.fps_label.pack()
        
        self.detection_label = ttk.Label(status_frame, text="Detections: 0")
        self.detection_label.pack()
        
        # Recording indicator
        self.recording_indicator = ttk.Label(control_frame, text="🔴 RECORDING", 
                                             foreground="red", font=('Arial', 10, 'bold'))
        
    def toggle_face(self):
        self.detect_faces = self.face_var.get()
        
    def toggle_eye(self):
        self.detect_eyes = self.eye_var.get()
        
    def toggle_smile(self):
        self.detect_smile = self.smile_var.get()
        
    def start_camera(self):
        if self.video is not None and self.is_running:
            self.stop_camera()
        
        try:
            cam_id = int(self.cam_id.get())
            self.video = cv2.VideoCapture(cam_id)
            
            if not self.video.isOpened():
                messagebox.showerror("Error", f"Cannot open camera ID {cam_id}")
                return
            
            self.is_running = True
            self.start_btn.config(text="Stop Camera")
            self.capture_btn.config(state=tk.NORMAL)
            self.record_btn.config(state=tk.NORMAL)
            self.status_label.config(text=f"Camera: Running (ID: {cam_id})")
            
            # Start video thread
            self.video_thread = threading.Thread(target=self.update_frame)
            self.video_thread.daemon = True
            self.video_thread.start()
            
        except ValueError:
            messagebox.showerror("Error", "Camera ID must be a number")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
    
    def stop_camera(self):
        self.is_running = False
        if self.video:
            self.video.release()
            self.video = None
        
        self.start_btn.config(text="Start Camera")
        self.capture_btn.config(state=tk.DISABLED)
        self.record_btn.config(state=tk.DISABLED)
        self.status_label.config(text="Camera: Stopped")
        
        # Clear video panel
        self.video_panel.config(image='')
        
        # Stop recording if active
        if hasattr(self, 'recording') and self.recording:
            self.toggle_recording()
    
    def update_frame(self):
        fps_counter = 0
        last_time = time.time()
        detection_count = 0
        
        while self.is_running and self.video and self.video.isOpened():
            ret, frame = self.video.read()
            
            if not ret:
                break
            
            # Convert to RGB for display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Apply detections
            detection_count = self.apply_detections(frame)
            
            # Update detection label
            self.detection_label.config(text=f"Detections: {detection_count}")
            
            # Convert to PIL Image
            img = Image.fromarray(frame_rgb)
            img_tk = ImageTk.PhotoImage(image=img)
            
            self.video_panel.config(image=img_tk)
            self.video_panel.image = img_tk
            
            # Update FPS counter
            fps_counter += 1
            if time.time() - last_time >= 1:
                self.fps_label.config(text=f"FPS: {fps_counter}")
                fps_counter = 0
                last_time = time.time()
            
            # Save frame if recording
            if hasattr(self, 'recording') and self.recording and hasattr(self, 'video_writer'):
                self.video_writer.write(frame)
            
            time.sleep(0.03)  # ~30 FPS
    
    def apply_detections(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection_count = 0
        
        # Face detection
        if self.detect_faces:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                detection_count += 1
                
                # Label face
                cv2.putText(frame, "Face", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                
                # Region of Interest for eyes and smile
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                
                # Eye detection
                if self.detect_eyes:
                    eyes = self.eye_cascade.detectMultiScale(roi_gray)
                    for (ex, ey, ew, eh) in eyes:
                        cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
                        detection_count += 1
                
                # Smile detection
                if self.detect_smile:
                    smiles = self.smile_cascade.detectMultiScale(
                        roi_gray, scaleFactor=1.7, minNeighbors=22, minSize=(25, 25)
                    )
                    for (sx, sy, sw, sh) in smiles:
                        cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (0, 0, 255), 2)
                        cv2.putText(roi_color, "Smile", (sx, sy-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                        detection_count += 1
        
        return detection_count
    
    def capture_photo(self):
        if self.video and self.video.isOpened():
            ret, frame = self.video.read()
            if ret:
                # Create captures directory if it doesn't exist
                if not os.path.exists("captures"):
                    os.makedirs("captures")
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"captures/photo_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                messagebox.showinfo("Success", f"Photo saved as {filename}")
    
    def toggle_recording(self):
        if not hasattr(self, 'recording') or not self.recording:
            # Start recording
            if not os.path.exists("recordings"):
                os.makedirs("recordings")
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"recordings/video_{timestamp}.avi"
            
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            fps = 20.0
            frame_size = (int(self.video.get(3)), int(self.video.get(4)))
            
            self.video_writer = cv2.VideoWriter(filename, fourcc, fps, frame_size)
            self.recording = True
            self.record_btn.config(text="Stop Recording")
            self.recording_indicator.pack(pady=(0, 5))
            self.status_label.config(text=f"Recording: {filename}")
        else:
            # Stop recording
            self.recording = False
            if hasattr(self, 'video_writer'):
                self.video_writer.release()
            self.record_btn.config(text="Start Recording")
            self.recording_indicator.pack_forget()
            self.status_label.config(text="Camera: Running")
            messagebox.showinfo("Success", "Recording saved")
    
    def on_closing(self):
        self.is_running = False
        if self.video:
            self.video.release()
        if hasattr(self, 'video_writer'):
            self.video_writer.release()
        self.window.destroy()

def main():
    root = tk.Tk()
    app = WebcamDetector(root, "Webcam Detection System")
    
    # Center window on screen
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    main()
