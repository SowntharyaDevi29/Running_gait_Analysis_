import cv2
import mediapipe as mp
import numpy as np
import os
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, Response
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

video_path = ""

# GLOBAL VARIABLES
frame_count = 0
step_count = 0
last_stride = 0
knee_angles = []
step_history = []

running_score_global = 0
performance_global = ""

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils


# ---------------- VIDEO FRAME GENERATOR ---------------- #

def generate_frames():

    global frame_count, step_count, last_stride
    global knee_angles, step_history

    cap = cv2.VideoCapture(video_path)

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_count += 1

        frame = cv2.resize(frame, (640,480))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = pose.process(rgb)

        if result.pose_landmarks:

            mp_draw.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            landmarks = result.pose_landmarks.landmark

            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
            right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]

            left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]

            # STEP DETECTION
            stride = abs(left_ankle.x - right_ankle.x)

            if stride > 0.15 and last_stride <= 0.15:
                step_count += 1

            last_stride = stride
            step_history.append(step_count)

            # KNEE ANGLE
            hip = np.array([left_hip.x,left_hip.y])
            knee = np.array([left_knee.x,left_knee.y])
            ankle = np.array([left_ankle.x,left_ankle.y])

            v1 = hip - knee
            v2 = ankle - knee

            norm = np.linalg.norm(v1)*np.linalg.norm(v2)

            if norm != 0:

                cos_angle = np.dot(v1,v2)/norm
                cos_angle = np.clip(cos_angle,-1,1)

                angle = np.degrees(np.arccos(cos_angle))
                knee_angles.append(angle)

                cv2.putText(frame,
                            f"Knee Angle: {angle:.2f}",
                            (20,40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0,255,0),2)

        # STEP COUNTER DISPLAY
        cv2.putText(frame,
                    f"Steps: {step_count}",
                    (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255,0,0),2)

        ret,buffer = cv2.imencode('.jpg',frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()



# ---------------- HOME PAGE ---------------- #

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- VIDEO UPLOAD ---------------- #

@app.route("/analyze", methods=["POST"])
def analyze():

    global video_path
    global frame_count, step_count, last_stride
    global knee_angles, step_history

    frame_count = 0
    step_count = 0
    last_stride = 0
    knee_angles = []
    step_history = []

    file = request.files["video"]

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    video_path = path

    return render_template("video.html")


# ---------------- VIDEO STREAM ---------------- #

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- RESULT PAGE ---------------- #

@app.route("/result")
def result():

    global knee_angles, frame_count, step_count
    global running_score_global, performance_global

    if len(knee_angles) == 0:
        return "Pose not detected"

    avg = np.mean(knee_angles)
    min_angle = np.min(knee_angles)
    max_angle = np.max(knee_angles)

    flexion = max_angle - min_angle
    variance = np.var(knee_angles)

    cadence = step_count/frame_count if frame_count!=0 else 0

    # STRIDE LENGTH (simple estimation)
    stride_length = round(flexion/400,2)

    # FOOT STRIKE PATTERN
    if min_angle < 60:
        foot_strike = "Heel Strike"
    elif min_angle < 80:
        foot_strike = "Midfoot Strike"
    else:
        foot_strike = "Forefoot Strike"

    # CNN CLASSIFICATION (Demo)
    if flexion >= 90:
        cnn_result = "Normal Running"
    else:
        cnn_result = "Abnormal Running"

    # FINAL RUNNING TYPE
    if flexion >= 90:
        running_type = "Normal Running"
    else:
        running_type = "Abnormal Running"

    # RUNNING SCORE
    running_score = int((flexion + (cadence*100)) / 2)

    if running_score > 85:
        performance = "Excellent Runner"
    elif running_score > 70:
        performance = "Good Running Form"
    else:
        performance = "Needs Improvement"

    running_score_global = running_score
    performance_global = performance


# -------- GRAPH GENERATION -------- #

    os.makedirs("static",exist_ok=True)

    # Knee graph
    plt.figure()
    plt.plot(knee_angles)
    plt.title("Knee Angle Graph")
    plt.xlabel("Frame")
    plt.ylabel("Angle")
    plt.grid(True)
    plt.savefig("static/knee_graph.png")
    plt.close()

    # Step graph
    plt.figure()
    plt.plot(step_history)
    plt.title("Step Counter Graph")
    plt.xlabel("Frame")
    plt.ylabel("Steps")
    plt.grid(True)
    plt.savefig("static/step_graph.png")
    plt.close()

    # Linear Regression
    X = np.arange(len(knee_angles)).reshape(-1,1)
    y = np.array(knee_angles)

    model = LinearRegression()
    model.fit(X,y)

    predicted = model.predict(X)

    plt.figure()
    plt.plot(y,label="Actual")
    plt.plot(predicted,label="Predicted")
    plt.legend()
    plt.title("Linear Regression Prediction")
    plt.savefig("static/regression_graph.png")
    plt.close()

    # Clustering
    data = np.array(knee_angles).reshape(-1,1)

    kmeans = KMeans(n_clusters=3)
    kmeans.fit(data)

    labels = kmeans.labels_

    plt.figure()
    plt.scatter(range(len(knee_angles)),knee_angles,c=labels)
    plt.title("Running Pattern Clustering")
    plt.savefig("static/cluster_graph.png")
    plt.close()


    return render_template(
        "result.html",
        avg=round(avg,2),
        min=round(min_angle,2),
        max=round(max_angle,2),
        flexion=round(flexion,2),
        cadence=round(cadence,2),
        steps=step_count,
        stride=stride_length,
        foot_strike=foot_strike,
        cnn_result=cnn_result,
        running_type=running_type
    )


# ---------------- SCORE PAGE ---------------- #

@app.route("/score")
def score():

    return render_template("score.html",
                           score=running_score_global,
                           performance=performance_global)


# ---------------- GRAPH PAGE ---------------- #

@app.route("/analysis")
def analysis():
    return render_template("analysis.html")


# ---------------- RUN APP ---------------- #

if __name__ == "__main__":
    app.run(debug=True)