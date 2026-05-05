import tkinter as tk

# --- دالة التفاعل ---
def update_brain(msg, status):
    ai_box.config(text=f"AI: {msg}")
    status_bar.config(text=f"System: {status} | Mode: Manual")

root = tk.Tk()
root.title("SARAS Control Center")
root.geometry("800x600")
root.configure(bg="red")

# 1. العنوان (SARAS BRAIN)
tk.Label(root, text="SARAS BRAIN", font=("Courier", 30, "bold"), fg="#00ff00", bg="#1a1a1a").pack(pady=10)

# 2. إطار الكاميرا (المربع الأسود)
tk.Label(root, text="[ CAMERA FEED ]", font=("Arial", 14), bg="black", fg="white", width=70, height=12, relief="sunken", borderwidth=2).pack(pady=10)

# 3. إطار الدردشة
ai_box = tk.Label(root, text="AI: Waiting for commands...", font=("Arial", 12), fg="#00ff00", bg="#333333", width=60, height=3)
ai_box.pack(pady=10)

# 4. الأزرار
btn_frame = tk.Frame(root, bg="#1a1a1a")
btn_frame.pack(pady=20)

tk.Button(btn_frame, text="FORWARD", width=15, height=2, command=lambda: update_brain("Moving Forward...", "MOVING")).grid(row=0, column=1, padx=5)
tk.Button(btn_frame, text="STOP", width=15, height=2, command=lambda: update_brain("System Stopped.", "READY")).grid(row=0, column=2, padx=5)

# 5. شريط الحالة (يجب أن يكون هنا ليظهر)
status_bar = tk.Label(root, text="System: Ready | Mode: Manual", bd=1, relief="sunken", anchor="w", bg="#333333", fg="white")
status_bar.pack(side="bottom", fill="x")

root.mainloop()