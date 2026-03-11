import tkinter as tk
import customtkinter as ctk
import cv2
import torch
from PIL import Image, ImageTk
from model import SimpleCNN
from torchvision import transforms

# --- SET THEME ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class MaskDetectorApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI Face Mask Detector Pro")
        self.geometry("900x600")

        # --- LOAD MODEL ---
        self.model = SimpleCNN()
        state_dict = torch.load(r'E:\Work\Programs\Python\AI\Deep Learning\Projects\Face mask detection\model\face_mask.pth', map_location='cpu')
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.preprocess = transforms.Compose([
                  transforms.Grayscale(),
                  transforms.Resize((128,128)),
                  transforms.RandomHorizontalFlip(),
                  transforms.RandomRotation(10),
                  transforms.ColorJitter(brightness=0.2, contrast=0.2),
                  transforms.ToTensor(),
])

        # --- UI LAYOUT ---
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        self.logo_label = ctk.CTkLabel(self.sidebar, text="MASK DETECTOR", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.btn_webcam = ctk.CTkButton(self.sidebar, text="Start Webcam", command=self.toggle_webcam)
        self.btn_webcam.grid(row=1, column=0, padx=20, pady=10)

        self.status_label = ctk.CTkLabel(self.sidebar, text="Status: IDLE", text_color="gray")
        self.status_label.grid(row=5, column=0, padx=20, pady=20)

        # Main View (Video/Image Display)
        self.display_frame = ctk.CTkFrame(self)
        self.display_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        self.video_label = ctk.CTkLabel(self.display_frame, text="") # This holds the frames
        self.video_label.pack(expand=True, fill="both")

        self.result_label = ctk.CTkLabel(self, text="Detection Result: ---", font=ctk.CTkFont(size=24))
        self.result_label.grid(row=1, column=1, pady=10)

        # Webcam vars
        self.cap = None
        self.is_running = False

    def toggle_webcam(self):
        if not self.is_running:
            self.cap = cv2.VideoCapture(0)
            self.is_running = True
            self.btn_webcam.configure(text="Stop Webcam", fg_color="red")
            self.update_frame()
        else:
            self.is_running = False
            self.cap.release()
            self.btn_webcam.configure(text="Start Webcam", fg_color="#1f538d")
            self.video_label.configure(image="")

    def update_frame(self):
        if self.is_running:
            ret, frame = self.cap.read()
            if ret:
                # 1. Convert BGR to RGB
                cv2_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(cv2_img)
                
                # 2. Predict
                label = self.run_inference(pil_img)
                self.result_label.configure(
                    text=f"Result: {label}",
                    text_color="green" if label == "Mask" else "red"
                )

                # 3. Update UI Image
                # Resize for display
                display_img = pil_img.resize((640, 480))
                ctk_img = ctk.CTkImage(light_image=display_img, dark_image=display_img, size=(640, 480))
                self.video_label.configure(image=ctk_img)
                self.video_label.image = ctk_img

            self.after(10, self.update_frame) # Loop every 10ms

    def run_inference(self, pil_img):
        img_tensor = self.preprocess(pil_img).unsqueeze(0)
        with torch.no_grad():
            outputs = self.model(img_tensor)
            _, predicted = torch.max(outputs, 1)
        return "No Mask" if predicted.item() == 0 else "Mask"

if __name__ == "__main__":
    app = MaskDetectorApp()
    app.mainloop()