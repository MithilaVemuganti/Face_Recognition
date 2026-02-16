import cv2
import numpy as np
import os
import smtplib
from email.message import EmailMessage
import time
from dotenv import load_dotenv

# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv()

sender_email = os.getenv("EMAIL_USER")
sender_password = os.getenv("EMAIL_PASS")
receiver_email = os.getenv("RECEIVER_EMAIL")

# =========================
# EMAIL FUNCTION
# =========================
def send_email(image_path):

    msg = EmailMessage()
    msg["Subject"] = "🚨 Unknown Person Detected!"
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg.set_content(
        "An unknown face was detected by the security system.\n\n"
        f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    with open(image_path, "rb") as f:
        file_data = f.read()
        file_name = os.path.basename(image_path)

    msg.add_attachment(file_data,
                       maintype="image",
                       subtype="jpeg",
                       filename=file_name)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender_email, sender_password)
        smtp.send_message(msg)

    print("✅ Email Sent Successfully")


# =========================
# LOAD TRAINED MODEL
# =========================
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Load label mapping
dataset_path = "dataset"
label_ids = {}
current_id = 0

for root, dirs, files in os.walk(dataset_path):
    for dir_name in dirs:
        label_ids[current_id] = dir_name
        current_id += 1


# =========================
# START CAMERA
# =========================
cap = cv2.VideoCapture(0)

last_email_time = 0
email_interval = 20   # seconds between alerts
confidence_threshold = 50   # adjust if needed

print("🎥 Security System Started... Press Q to Exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.imshow("Security Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    for (x, y, w, h) in faces:

        # Ignore very small detections (reduce false alerts)
        if w < 120 or h < 120:
            continue

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)


        if confidence < confidence_threshold:
            name = label_ids[label]
        else:
            name = "Unknown"

            current_time = time.time()

            if current_time - last_email_time > email_interval:

                timestamp = time.strftime("%Y%m%d_%H%M%S")
                image_path = f"unknown_{timestamp}.jpg"

                cv2.imwrite(image_path, frame)

                send_email(image_path)

                last_email_time = current_time

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Security Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()



