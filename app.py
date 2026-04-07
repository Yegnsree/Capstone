from flask import Flask, render_template, request, redirect, url_for, session
import cv2
import os
import pandas as pd
from recognize import recognize_faces
from datetime import datetime

app = Flask(__name__)
app.secret_key = "supersecretkey"

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

students_df = pd.read_csv("dataset/studentsinfo.csv")

phone_map = dict(zip(students_df["student_name"], students_df["ph_no"]))

history = []


# ================= LOGIN =================
@app.route("/")
def login():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def do_login():
    if request.form["username"] == "admin" and request.form["password"] == "admin":
        session["user"] = "admin"
        return redirect(url_for("dashboard"))
    return render_template("login.html", error="Invalid Credentials")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


# ================= DASHBOARD =================
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", history=history)


@app.route("/reset")
def reset():
    return redirect(url_for("dashboard"))


# ================= HISTORY PAGE =================
@app.route("/history")
def view_history():
    return render_template("history.html", history=history)


# 🔥 DELETE HISTORY ITEM
@app.route("/delete_history/<int:index>")
def delete_history(index):
    if 0 <= index < len(history):
        history.pop(index)
    return redirect(url_for("view_history"))


# ================= WHATSAPP =================
@app.route("/send_whatsapp/<name>/<msg>")
def send_whatsapp(name, msg):
    phone = phone_map.get(name)

    if not phone:
        return "Phone not found"

    url = f"https://wa.me/91{phone}?text={msg}"
    return redirect(url)


# ================= IMAGE =================
@app.route("/upload_image", methods=["POST"])
def upload_image():
    file = request.files["file"]

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    image = cv2.imread(filepath)
    results = recognize_faces(image)

    detected = []

    for name, score in results:
        detected.append({"name": name})

        history.insert(0, {
            "name": name,
            "time": datetime.now().strftime("%H:%M:%S"),
            "status": "Known" if name != "Unknown" else "Unknown"
        })

    return render_template("dashboard.html",
                           results=detected,
                           active_tab="image",
                           history=history)


# ================= VIDEO (IMPROVED) =================
@app.route("/upload_video", methods=["POST"])
def upload_video():
    file = request.files["file"]

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    cap = cv2.VideoCapture(filepath)

    name_scores = {}
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # 🔥 process every 5th frame
        if frame_count % 5 != 0:
            continue

        # 🔥 resize for speed
        frame = cv2.resize(frame, (480, 360))

        results = recognize_faces(frame)

        for name, score in results:

            if name == "Unknown":
                continue

            if name not in name_scores:
                name_scores[name] = score
            else:
                name_scores[name] = max(name_scores[name], score)

        # 🔥 stop early if confident detection found
        if len(name_scores) > 0 and frame_count > 20:
            break

        # 🔥 safety stop
        if frame_count > 60:
            break

    cap.release()

    if name_scores:
        best_name = max(name_scores, key=name_scores.get)
    else:
        best_name = "Unknown"

    detected = [{"name": best_name}]

    history.insert(0, {
        "name": best_name,
        "time": datetime.now().strftime("%H:%M:%S"),
        "status": "Known" if best_name != "Unknown" else "Unknown"
    })

    return render_template("dashboard.html",
                           results=detected,
                           active_tab="video",
                           history=history)


# ================= DETAILS =================
@app.route("/details/<name>")
def details(name):
    student = students_df[students_df["student_name"] == name]

    if student.empty:
        return "No details found"

    student_data = student.iloc[0].to_dict()

    return render_template("details.html", student=student_data)


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)