import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model

# ------------------ App Settings -------------------
ctk.set_appearance_mode("light")       # "light" or "dark"
ctk.set_default_color_theme("blue")    # "blue", "green", "dark-blue"

# ------------------ Load Model ----------------------
model = load_model("traffic_classifier.h5")

# ------------------ Class Labels ---------------------
classes = {
    1: 'Speed limit (20km/h)', 2: 'Speed limit (30km/h)', 3: 'Speed limit (50km/h)',
    4: 'Speed limit (60km/h)', 5: 'Speed limit (70km/h)', 6: 'Speed limit (80km/h)',
    7: 'End of speed limit (80km/h)', 8: 'Speed limit (100km/h)',
    9: 'Speed limit (120km/h)', 10: 'No passing',
    11: 'No passing veh > 3.5 tons', 12: 'Right of way at intersection',
    13: 'Priority road', 14: 'Yield', 15: 'Stop', 16: 'No vehicles',
    17: 'Veh > 3.5 tons prohibited', 18: 'No entry', 19: 'General caution',
    20: 'Dangerous curve left', 21: 'Dangerous curve right', 22: 'Double curve',
    23: 'Bumpy road', 24: 'Slippery road', 25: 'Road narrows on the right',
    26: 'Road work', 27: 'Traffic signals', 28: 'Pedestrians',
    29: 'Children crossing', 30: 'Bicycles crossing', 31: 'Beware of ice/snow',
    32: 'Wild animals crossing', 33: 'End speed + passing limits',
    34: 'Turn right ahead', 35: 'Turn left ahead', 36: 'Ahead only',
    37: 'Go straight or right', 38: 'Go straight or left', 39: 'Keep right',
    40: 'Keep left', 41: 'Roundabout mandatory', 42: 'End no passing',
    43: 'End no passing veh > 3.5 tons'
}

# ------------------ Main Window ----------------------
app = ctk.CTk()
app.title("Traffic Sign Classification")
app.geometry("900x650")

title_label = ctk.CTkLabel(
    app,
    text="Know Your Traffic Sign",
    font=("Arial", 28, "bold")
)
title_label.pack(pady=20)

result_label = ctk.CTkLabel(
    app,
    text="Upload an image to begin",
    font=("Arial", 18)
)
result_label.pack(pady=10)

image_label = ctk.CTkLabel(app, text="")
image_label.pack(pady=20)


# ------------------ Classify Function -----------------
def classify_image(path):
    try:
        img = Image.open(path)
        img = img.resize((30, 30))
        img = np.expand_dims(img, axis=0)
        img = np.array(img)

        pred = model.predict(img)
        pred_class = np.argmax(pred) + 1
        sign = classes[pred_class]

        result_label.configure(text=sign)

    except Exception as e:
        result_label.configure(text=f"Error: {e}")


# ------------------ Upload Function -------------------
def upload():
    file_path = filedialog.askopenfilename()

    if file_path:
        img = Image.open(file_path)
        img = img.resize((350, 350))
        img = ImageTk.PhotoImage(img)

        image_label.configure(image=img)
        image_label.image = img

        classify_btn = ctk.CTkButton(
            app,
            text="Classify Image",
            command=lambda: classify_image(file_path),
            width=200,
            height=45,
            font=("Arial", 16, "bold")
        )
        classify_btn.pack(pady=15)


# ------------------ Upload Button ---------------------
upload_btn = ctk.CTkButton(
    app,
    text="Upload an Image",
    command=upload,
    width=220,
    height=50,
    font=("Arial", 16, "bold")
)
upload_btn.pack(pady=20)

app.mainloop()
