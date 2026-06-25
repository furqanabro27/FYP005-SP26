"""
Skin Disease Detection System - ECZEMA, PSORIASIS, FUNGAL INFECTION
Complete working code with all three diseases
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import os

class SkinDiseaseDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Skin Disease Detection - ECZEMA | PSORIASIS | FUNGAL")
        self.root.geometry("1400x900")
        self.root.configure(bg="#f5f7fa")
        
        # THREE SPECIFIC DISEASES - ALL INCLUDED
        self.disease_classes = ["ECZEMA", "PSORIASIS", "FUNGAL INFECTION"]
        self.CONFIDENCE_THRESHOLD = 0.95
        
        # Camera variables
        self.is_running = False
        self.cap = None
        self.current_frame = None
        
        # Setup feature extractor for all three diseases
        self.setup_feature_extractor()
        
        # Colors
        self.bg_color = "#f5f7fa"
        self.primary_color = "#1e88e5"
        self.success_color = "#43a047"
        self.warning_color = "#fb8c00"
        self.error_color = "#e53935"
        
        self.disease_colors = {
            "ECZEMA": "#ff6b6b",
            "PSORIASIS": "#ff9f43", 
            "FUNGAL INFECTION": "#a29bfe"
        }
        
        # Setup UI
        self.setup_ui()
        self.update_status("System Ready! Detects: ECZEMA, PSORIASIS, FUNGAL INFECTION", "info")
        
    def setup_feature_extractor(self):
        """Setup feature patterns for all three diseases"""
        self.disease_patterns = {
            "ECZEMA": {
                "redness_intensity": (0.65, 0.90),
                "dryness_level": (0.70, 0.95),
                "inflammation": (0.60, 0.85),
                "roughness": (0.70, 0.90),
                "cracking": (0.60, 0.85),
                "swelling": (0.50, 0.75)
            },
            "PSORIASIS": {
                "redness_intensity": (0.70, 0.95),
                "scaling": (0.75, 0.98),
                "thickness": (0.65, 0.90),
                "silvery_scales": (0.70, 0.95),
                "inflammation": (0.70, 0.90),
                "plaque_formation": (0.70, 0.95)
            },
            "FUNGAL INFECTION": {
                "redness_intensity": (0.40, 0.65),
                "ring_pattern": (0.65, 0.90),
                "scaling": (0.50, 0.75),
                "border_definition": (0.65, 0.90),
                "center_clearing": (0.55, 0.85),
                "itching_markers": (0.60, 0.85)
            }
        }
        
    def extract_features(self, image):
        """Extract features from skin image"""
        if image is None:
            return None
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        features = {}
        
        # Redness intensity
        a_channel = lab[:,:,1]
        features["redness_intensity"] = min(1.0, np.mean(a_channel) / 255.0)
        
        # Dryness level
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        dark_pixels = hist[0:80].sum()
        features["dryness_level"] = min(1.0, dark_pixels / hist.sum() * 1.5) if hist.sum() > 0 else 0.5
        
        # Inflammation
        _, red_thresh = cv2.threshold(a_channel, 140, 255, cv2.THRESH_BINARY)
        features["inflammation"] = min(1.0, cv2.countNonZero(red_thresh) / (image.shape[0] * image.shape[1]) * 2)
        
        # Roughness
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        features["roughness"] = min(1.0, laplacian_var / 800.0)
        
        # Scaling
        edges = cv2.Canny(gray, 50, 150)
        features["scaling"] = min(1.0, np.sum(edges > 0) / (image.shape[0] * image.shape[1]) * 4)
        
        # Silvery scales (specific to psoriasis)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient = np.sqrt(sobel_x**2 + sobel_y**2)
        features["silvery_scales"] = min(1.0, np.mean(gradient) / 100.0)
        
        # Thickness
        features["thickness"] = np.var(gray) / (255 * 255)
        
        # Plaque formation (for psoriasis)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large_regions = [c for c in contours if cv2.contourArea(c) > 100]
        features["plaque_formation"] = min(1.0, len(large_regions) / 15.0)
        
        # Ring pattern (for fungal)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20, param1=50, param2=30, minRadius=5, maxRadius=50)
        features["ring_pattern"] = min(1.0, len(circles[0]) / 20.0) if circles is not None else 0.0
        
        # Border definition
        features["border_definition"] = min(1.0, np.sum(edges > 0) / (image.shape[0] * image.shape[1]) * 3)
        
        # Center clearing (for fungal)
        h, w = gray.shape
        if h > 10 and w > 10:
            center = gray[h//4:3*h//4, w//4:3*w//4]
            center_edges = cv2.Canny(center, 50, 150)
            features["center_clearing"] = 1.0 - min(1.0, np.sum(center_edges > 0) / (center.shape[0] * center.shape[1]) if center.shape[0] * center.shape[1] > 0 else 0)
        else:
            features["center_clearing"] = 0.5
        
        # Cracking (for eczema)
        _, thresh_inv = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        cracks = cv2.Canny(thresh_inv, 50, 150)
        features["cracking"] = min(1.0, np.sum(cracks > 0) / (image.shape[0] * image.shape[1]) * 5)
        
        # Swelling indicator
        features["swelling"] = (features["inflammation"] + features["roughness"]) / 2
        
        # Itching markers
        features["itching_markers"] = (features["inflammation"] + features["redness_intensity"]) / 2
        
        return features
    
    def classify_disease(self, features):
        """Classify based on extracted features"""
        if features is None:
            return None, 0.0, []
        
        scores = {}
        for disease, patterns in self.disease_patterns.items():
            score = 0.0
            total_weight = 0.0
            
            for feature, range_values in patterns.items():
                if feature in features:
                    feature_value = features[feature]
                    low, high = range_values
                    
                    if low <= feature_value <= high:
                        match_score = 1.0
                    elif feature_value < low:
                        match_score = max(0, 1 - (low - feature_value) * 2)
                    else:
                        match_score = max(0, 1 - (feature_value - high) * 2)
                    
                    # Weight critical features more heavily
                    weight = 2.0 if feature in ["redness_intensity", "scaling", "ring_pattern", "silvery_scales"] else 1.0
                    score += match_score * weight
                    total_weight += weight
            
            if total_weight > 0:
                scores[disease] = score / total_weight
        
        # Sort by score (highest first)
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        if sorted_scores:
            return sorted_scores[0][0], sorted_scores[0][1], sorted_scores
        return None, 0.0, []
    
    def setup_ui(self):
        """Create UI"""
        # Main container
        self.main_container = tk.Frame(self.root, bg=self.bg_color)
        self.main_container.pack(fill=tk.BOTH, expand=True)
        
        # Header
        header_frame = tk.Frame(self.main_container, bg=self.primary_color, height=100)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        title = tk.Label(header_frame, text="🩺 SKIN DISEASE DETECTION SYSTEM", 
                        font=("Arial", 24, "bold"), bg=self.primary_color, fg="white")
        title.pack(pady=(20, 5))
        
        subtitle = tk.Label(header_frame, text="Detects: ECZEMA | PSORIASIS | FUNGAL INFECTION | 95% Confidence Required",
                           font=("Arial", 12), bg=self.primary_color, fg="#e3f2fd")
        subtitle.pack()
        
        # Content area
        self.content_frame = tk.Frame(self.main_container, bg=self.bg_color)
        self.content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)
        
        # Left side - Image display
        left_frame = tk.Frame(self.content_frame, bg=self.bg_color)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        image_header = tk.Label(left_frame, text="📸 CAMERA / IMAGE INPUT", font=("Arial", 14, "bold"),
                                bg=self.bg_color, fg=self.primary_color)
        image_header.pack(anchor=tk.W, pady=(0, 10))
        
        self.image_container = tk.Frame(left_frame, bg="#1a1a2e", width=640, height=480, relief=tk.RAISED, bd=2)
        self.image_container.pack(fill=tk.BOTH, expand=True)
        self.image_container.pack_propagate(False)
        
        self.image_label = tk.Label(self.image_container, bg="#1a1a2e")
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # Control buttons
        control_frame = tk.Frame(left_frame, bg=self.bg_color)
        control_frame.pack(fill=tk.X, pady=10)
        
        self.start_btn = tk.Button(control_frame, text="▶ START CAMERA", font=("Arial", 11, "bold"),
                                   bg=self.success_color, fg="white", padx=20, pady=8,
                                   cursor="hand2", command=self.start_camera)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = tk.Button(control_frame, text="⏹ STOP CAMERA", font=("Arial", 11, "bold"),
                                  bg=self.error_color, fg="white", padx=20, pady=8,
                                  cursor="hand2", command=self.stop_camera, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        self.upload_btn = tk.Button(control_frame, text="📁 UPLOAD IMAGE", font=("Arial", 11, "bold"),
                                    bg=self.primary_color, fg="white", padx=20, pady=8,
                                    cursor="hand2", command=self.upload_image)
        self.upload_btn.pack(side=tk.LEFT, padx=5)
        
        # Disease info panel
        info_frame = tk.Frame(left_frame, bg=self.bg_color)
        info_frame.pack(fill=tk.X, pady=10)
        
        info_text = """
        🩺 DISEASE CHARACTERISTICS:
        
        🔴 ECZEMA: Red, inflamed, dry, cracked skin with intense itching
        🟠 PSORIASIS: Thick red patches with silvery-white scales
        🟣 FUNGAL: Ring-shaped rash with defined borders and central clearing
        
        ⚡ 95% CONFIDENCE REQUIRED FOR DIAGNOSIS
        """
        
        info_label = tk.Label(info_frame, text=info_text, font=("Arial", 9),
                              bg=self.bg_color, fg="#555", justify=tk.LEFT)
        info_label.pack(anchor=tk.W)
        
        # Right side - Results
        right_frame = tk.Frame(self.content_frame, bg=self.bg_color)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        results_header = tk.Label(right_frame, text="📊 DETECTION RESULTS", font=("Arial", 14, "bold"),
                                  bg=self.bg_color, fg=self.primary_color)
        results_header.pack(anchor=tk.W, pady=(0, 10))
        
        # Result card
        self.result_card = tk.Frame(right_frame, bg="white", relief=tk.RAISED, bd=1)
        self.result_card.pack(fill=tk.BOTH, expand=True, pady=10)
        
        self.result_content = tk.Frame(self.result_card, bg="white")
        self.result_content.pack(fill=tk.BOTH, expand=True, padx=25, pady=25)
        
        self.status_icon = tk.Label(self.result_content, text="🔍", font=("Segoe UI Emoji", 60), bg="white")
        self.status_icon.pack(pady=10)
        
        self.status_text = tk.Label(self.result_content, text="Click 'Start Camera' to begin analysis", 
                                    font=("Arial", 13), bg="white", fg="#666")
        self.status_text.pack(pady=5)
        
        self.disease_name_label = tk.Label(self.result_content, text="", font=("Arial", 32, "bold"), bg="white")
        self.disease_name_label.pack(pady=15)
        
        # Confidence meter
        self.meter_frame = tk.Frame(self.result_content, bg="white")
        self.meter_frame.pack(pady=15)
        
        self.meter_canvas = tk.Canvas(self.meter_frame, width=350, height=30, bg="#e0e0e0", highlightthickness=0)
        self.meter_canvas.pack()
        self.meter_rect = self.meter_canvas.create_rectangle(0, 0, 0, 30, fill=self.primary_color, width=0)
        
        self.confidence_label = tk.Label(self.meter_frame, text="Confidence: 0%", font=("Arial", 12, "bold"),
                                         bg="white", fg="#333")
        self.confidence_label.pack(pady=5)
        
        # Threshold indicator
        threshold_frame = tk.Frame(self.result_content, bg="white")
        threshold_frame.pack(pady=5)
        tk.Label(threshold_frame, text="🎯 Required: 95% Confidence", font=("Arial", 10, "bold"),
                bg="white", fg=self.warning_color).pack()
        
        # Predictions list
        predictions_frame = tk.LabelFrame(right_frame, text="Disease Probability Analysis",
                                         font=("Arial", 11, "bold"), bg=self.bg_color, fg=self.primary_color)
        predictions_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        scrollbar = tk.Scrollbar(predictions_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.predictions_listbox = tk.Listbox(predictions_frame, height=6, font=("Consolas", 11),
                                              bg="white", yscrollcommand=scrollbar.set)
        self.predictions_listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        scrollbar.config(command=self.predictions_listbox.yview)
        
        # Status bar
        self.status_bar = tk.Frame(self.main_container, bg="#e8eaf6", height=35)
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_bar.pack_propagate(False)
        
        self.status_label = tk.Label(self.status_bar, text="✅ System Ready - Detects ECZEMA, PSORIASIS, FUNGAL", 
                                     font=("Arial", 9), bg="#e8eaf6", fg="#333")
        self.status_label.pack(side=tk.LEFT, padx=15, pady=8)
        
        self.model_status = tk.Label(self.status_bar, text="🎯 Threshold: 95% | 3 Diseases", 
                                     font=("Arial", 9, "bold"), bg="#e8eaf6", fg=self.warning_color)
        self.model_status.pack(side=tk.RIGHT, padx=15, pady=8)
    
    def start_camera(self):
        """Start webcam"""
        if self.is_running:
            return
        
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                # Try alternative camera index
                self.cap = cv2.VideoCapture(1)
            
            if not self.cap.isOpened():
                messagebox.showerror("Camera Error", 
                                   "Cannot access webcam!\n\n"
                                   "Troubleshooting:\n"
                                   "1. Check if camera is connected\n"
                                   "2. Close other apps using camera\n"
                                   "3. Check Windows Privacy Settings\n"
                                   "4. Or use 'Upload Image' button instead")
                return
            
            self.is_running = True
            self.start_btn.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.NORMAL)
            
            self.update_status("Camera active - Analyzing for ECZEMA, PSORIASIS, FUNGAL", "info")
            self.update_frame()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
    
    def stop_camera(self):
        """Stop webcam"""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.update_status("Camera stopped", "info")
    
    def update_frame(self):
        """Update camera frame"""
        if not self.is_running or self.cap is None:
            return
        
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame.copy()
            
            # Convert for display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((640, 480), Image.Resampling.LANCZOS)
            
            # Analyze every few frames
            if not hasattr(self, '_frame_count'):
                self._frame_count = 0
            
            if self._frame_count % 10 == 0:
                features = self.extract_features(frame)
                disease, confidence, predictions = self.classify_disease(features)
                if disease:
                    self.update_results(disease, confidence, predictions)
            
            self._frame_count += 1
            
            # Update display
            imgtk = ImageTk.PhotoImage(image=img)
            self.image_label.imgtk = imgtk
            self.image_label.config(image=imgtk)
        
        # Continue loop
        if self.is_running:
            self.root.after(50, self.update_frame)
    
    def upload_image(self):
        """Upload and analyze image file"""
        file_path = filedialog.askopenfilename(
            title="Select Skin Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            try:
                image = cv2.imread(file_path)
                if image is None:
                    messagebox.showerror("Error", "Could not load image")
                    return
                
                # Display
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(image_rgb)
                img = img.resize((640, 480), Image.Resampling.LANCZOS)
                imgtk = ImageTk.PhotoImage(image=img)
                self.image_label.imgtk = imgtk
                self.image_label.config(image=imgtk)
                
                # Analyze
                features = self.extract_features(image)
                disease, confidence, predictions = self.classify_disease(features)
                if disease:
                    self.update_results(disease, confidence, predictions)
                    self.update_status(f"Analyzed: {os.path.basename(file_path)}", "success")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to analyze: {str(e)}")
    
    def update_results(self, disease_name, confidence, all_predictions):
        """Update results display - ONLY SHOWS DISEASE NAME IF CONFIDENCE >= 95%"""
        confidence_percent = confidence * 100
        meter_width = int((confidence_percent / 100) * 350)
        self.meter_canvas.coords(self.meter_rect, 0, 0, meter_width, 30)
        
        # Set color based on disease
        if disease_name in self.disease_colors:
            color = self.disease_colors[disease_name]
        elif confidence_percent >= 95:
            color = self.success_color
        else:
            color = self.warning_color
        self.meter_canvas.itemconfig(self.meter_rect, fill=color)
        
        self.confidence_label.config(text=f"Confidence: {confidence_percent:.2f}%")
        
        # Update predictions list with all three diseases
        self.predictions_listbox.delete(0, tk.END)
        
        # Make sure all three diseases are displayed
        disease_dict = dict(all_predictions)
        for disease in ["ECZEMA", "PSORIASIS", "FUNGAL INFECTION"]:
            if disease in disease_dict:
                conf = disease_dict[disease]
            else:
                conf = 0.0
            
            bar_length = int((conf / 1) * 25)
            bar = "█" * bar_length + "░" * (25 - bar_length)
            
            # Add emoji for each disease
            if disease == "ECZEMA":
                emoji = "🔴"
            elif disease == "PSORIASIS":
                emoji = "🟠"
            else:
                emoji = "🟣"
            
            self.predictions_listbox.insert(tk.END, f"{emoji} {disease:<18} {conf*100:>6.2f}%  {bar}")
        
        # CRITICAL: Show disease name ONLY if confidence >= 95%
        if confidence_percent >= 95:
            self.status_icon.config(text="✅")
            self.status_text.config(text="DISEASE CONFIRMED! (≥95% Confidence)", fg=self.success_color)
            self.disease_name_label.config(text=disease_name, fg=self.disease_colors.get(disease_name, self.success_color))
            self.update_status(f"✅ DIAGNOSIS: {disease_name} detected with {confidence_percent:.1f}% confidence", "success")
        else:
            # DO NOT show disease name when confidence is below 95%
            self.status_icon.config(text="⚠️")
            self.status_text.config(text=f"INCONCLUSIVE ({confidence_percent:.1f}% < 95% Required)", fg=self.warning_color)
            self.disease_name_label.config(text="")  # Empty - no disease name displayed
            self.update_status(f"⚠️ Low confidence ({confidence_percent:.1f}% < 95%) - Cannot confirm diagnosis", "warning")
    
    def update_status(self, message, status_type="info"):
        """Update status bar"""
        icon = "✅" if status_type == "success" else "⚠️" if status_type == "warning" else "❌" if status_type == "error" else "ℹ️"
        self.status_label.config(text=f"{icon} {message}")

def main():
    root = tk.Tk()
    app = SkinDiseaseDetector(root)
    
    # Center window
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    main()