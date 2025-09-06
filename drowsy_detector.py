import cv2
import mediapipe as mp
import math
import os
import numpy as np
import telegram
import asyncio
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import pyttsx3
import collections
import time
from telegram.constants import ParseMode
from telegram.request import HTTPXRequest

# Configuration
TELEGRAM_TOKEN =  "xxxx"
CHAT_ID = 'xxxx' # chat bot id
VIDEO_SAVE_PATH = '/home/pi/drowsy_video'
os.makedirs(VIDEO_SAVE_PATH, exist_ok=True)

# Video buffer length (changed to 10 seconds total)
FPS = 30
PRE_ALERT_FRAMES = int(5 * FPS)  # 5 seconds before alert
POST_ALERT_FRAMES = int(5 * FPS)  # 5 seconds after alert

# MediaPipe Initialization with GPU
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmark indices
LEFT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]
MOUTH_LANDMARKS = [13, 14, 78, 308]

# Thresholds
EYE_THRESH = 0.28
EYE_FRAMES = 51
MAR_THRESH = 0.6
MAR_FRAMES = 60

class DrowsyDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Drowsiness Detection System")
        
        # GPU Optimization
        self.cuda_available = self.check_cuda()
        
        # Detection Flags
        self.detection_active = False
        self.eye_closed_frames = 0
        self.yawn_frames = 0
        self.video_writer = None
        self.recording = False
        
        # TTS protection - use a lock to prevent multiple concurrent TTS calls
        self.tts_lock = threading.Lock()
        self.tts_engine = None  # Initialize on demand
        
        # Frame buffer for video recording
        self.frame_buffer = collections.deque(maxlen=PRE_ALERT_FRAMES)
        self.remaining_post_frames = 0
        
        # Telegram Bot with custom connection pool settings
        request = HTTPXRequest(connection_pool_size=8, connect_timeout=30.0, read_timeout=30.0)
        self.bot = telegram.Bot(token=TELEGRAM_TOKEN, request=request) if TELEGRAM_TOKEN else None
        
        # Telegram semaphore to limit concurrent requests
        self.telegram_semaphore = asyncio.Semaphore(4)
        
        # GUI Setup
        self.setup_gui()
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Alert cooldown mechanism
        self.last_alert_time = 0
        self.alert_cooldown = 10  # seconds
        
    def check_cuda(self):
        try:
            count = cv2.cuda.getCudaEnabledDeviceCount()
            if count > 0:
                cv2.cuda.setDevice(0)
                return True
            return False
        except:
            return False

    def setup_gui(self):
        # Video Frame
        self.video_frame = ttk.Label(self.root)
        self.video_frame.pack(pady=10)

        # Status Panel
        status_frame = ttk.Frame(self.root)
        status_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.ear_label = ttk.Label(status_frame, text="EAR: -")
        self.ear_label.pack(side=tk.LEFT, padx=5)
        
        self.mar_label = ttk.Label(status_frame, text="MAR: -")
        self.mar_label.pack(side=tk.LEFT, padx=5)
        
        self.status_label = ttk.Label(status_frame, text="Status: Active", foreground="green")
        self.status_label.pack(side=tk.RIGHT)

        # Control Buttons
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(pady=10)
        
        self.start_btn = ttk.Button(btn_frame, text="Start", command=self.start_detection)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(btn_frame, text="Exit", command=self.cleanup).pack(side=tk.RIGHT, padx=5)

    def start_detection(self):
        self.detection_active = True
        self.start_btn.config(text="Stop", command=self.stop_detection)
        threading.Thread(target=self.detect, daemon=True).start()

    def stop_detection(self):
        self.detection_active = False
        self.start_btn.config(text="Start", command=self.start_detection)

    def detect(self):
        while self.detection_active and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            # Store frame in buffer
            self.frame_buffer.append(frame.copy())

            # GPU Processing
            if self.cuda_available:
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)
                resized = cv2.cuda.resize(gpu_frame, (640, 480))
                frame = resized.download()

            # Face Mesh Processing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(frame_rgb)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                self.process_landmarks(frame, landmarks)
            
            # Check if we need to continue recording post-alert
            if self.remaining_post_frames > 0:
                self.video_writer.write(frame)
                self.remaining_post_frames -= 1
                
                # Close the video when post-alert recording is complete
                if self.remaining_post_frames == 0:
                    self.stop_recording()
                
            # Update GUI
            self.update_video_feed(frame)
            
        self.cleanup()

    def process_landmarks(self, frame, landmarks):
        # Eye Detection
        left_eye = [landmarks.landmark[i] for i in LEFT_EYE_LANDMARKS]
        right_eye = [landmarks.landmark[i] for i in RIGHT_EYE_LANDMARKS]
        ear = (self.calculate_ear(left_eye) + self.calculate_ear(right_eye)) / 2
        
        # Mouth Detection
        mouth = [landmarks.landmark[i] for i in MOUTH_LANDMARKS]
        mar = self.calculate_mar(mouth)
        
        # Update Metrics
        self.ear_label.config(text=f"EAR: {ear:.3f}")
        self.mar_label.config(text=f"MAR: {mar:.3f}")
        
        # Check Alerts
        self.check_eye_closure(ear, frame)
        self.check_yawn(mar, frame)

    def calculate_ear(self, eye):
        return (self.distance(eye[1], eye[5]) + self.distance(eye[2], eye[4])) / (2 * self.distance(eye[0], eye[3]))

    def calculate_mar(self, mouth):
        return self.distance(mouth[0], mouth[1]) / self.distance(mouth[2], mouth[3])

    def distance(self, p1, p2):
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def check_eye_closure(self, ear, frame):
        if ear < EYE_THRESH:
            self.eye_closed_frames += 1
            if self.eye_closed_frames >= EYE_FRAMES:
                current_time = time.time()
                if current_time - self.last_alert_time > self.alert_cooldown:
                    self.trigger_alert("DROWSINESS DETECTED!", frame, alert_type="drowsy")
                    self.last_alert_time = current_time
                self.eye_closed_frames = 0  # Reset after alert
        else:
            self.eye_closed_frames = 0

    def check_yawn(self, mar, frame):
        if mar > MAR_THRESH:
            self.yawn_frames += 1
            if self.yawn_frames >= MAR_FRAMES:
                current_time = time.time()
                if current_time - self.last_alert_time > self.alert_cooldown:
                    self.trigger_alert("YAWN DETECTED!", frame, alert_type="yawn")
                    self.last_alert_time = current_time
                self.yawn_frames = 0  # Reset after alert
        else:
            self.yawn_frames = 0

    def trigger_alert(self, message, frame, alert_type="drowsy"):
        self.status_label.config(text=f"Status: {message}", foreground="red")
        
        # Play alert sound using TTS
        threading.Thread(target=self.play_alert_sound, args=(alert_type,), daemon=True).start()
        
        # Start recording with pre-alert frames
        self.start_recording(frame, alert_type)
        
        if self.bot:
            threading.Thread(target=self.send_telegram_alert, args=(message, alert_type), daemon=True).start()

    def play_alert_sound(self, alert_type):
        """Play TTS alert based on alert type"""
        # Use a lock to prevent multiple TTS instances running simultaneously
        if not self.tts_lock.acquire(blocking=False):
            print("TTS already in progress, skipping alert sound")
            return
            
        try:
            # Initialize TTS engine only when needed
            if self.tts_engine is None:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 150)
                
            if alert_type == "drowsy":
                self.tts_engine.say("Alert! Drowsiness detected. Please stay awake.")
            elif alert_type == "yawn":
                self.tts_engine.say("Alert! Yawning detected. You may be getting tired.")
                
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
        finally:
            self.tts_lock.release()

    def start_recording(self, frame, alert_type):
        if not self.recording:
            self.recording = True
            timestamp = int(time.time())
            video_path = os.path.join(VIDEO_SAVE_PATH, f'{alert_type}_alert_{timestamp}.mp4')
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(video_path), exist_ok=True)
            
            # Create video writer with specified FPS
            self.video_writer = cv2.VideoWriter(
                video_path,
                cv2.VideoWriter_fourcc(*'mp4v'), 
                FPS,  # Using defined FPS constant
                (640, 480)
            )
            
            # Write the buffer frames (pre-alert)
            for buffered_frame in self.frame_buffer:
                self.video_writer.write(buffered_frame)
            
            # Set the post-alert recording duration
            self.remaining_post_frames = POST_ALERT_FRAMES
            
            # Write the current frame
            self.video_writer.write(frame)
            self.remaining_post_frames -= 1

    def stop_recording(self):
        self.recording = False
        if self.video_writer:
            self.video_writer.release()
            print("Video recording completed and saved")
            self.video_writer = None

    def send_telegram_alert(self, message, alert_type):
        try:
            # Wait for recording to complete before sending
            max_wait_time = 30  # seconds
            wait_start = time.time()
            
            while self.recording:
                time.sleep(0.5)
                if time.time() - wait_start > max_wait_time:
                    print("Timeout waiting for recording to complete")
                    break
                
            # Create a new event loop for the thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            # Run the async function in the new loop
            loop.run_until_complete(self._async_send_telegram_alert(message, alert_type))
            loop.close()
        except Exception as e:
            print(f"Telegram Error: {e}")

    async def _async_send_telegram_alert(self, message, alert_type):
        """Async method to send Telegram alert with rate limiting"""
        # Use semaphore to limit concurrent requests
        async with self.telegram_semaphore:
            try:
                # Find the most recent video file of the correct type
                video_pattern = f"{alert_type}_alert_"
                video_files = [os.path.join(VIDEO_SAVE_PATH, f) for f in os.listdir(VIDEO_SAVE_PATH) 
                              if f.startswith(video_pattern) and f.endswith('.mp4')]
                
                if not video_files:
                    print(f"No video files found for {alert_type} alert")
                    return
                    
                latest_video = max(video_files, key=os.path.getctime)
                
                # Check if file exists and is accessible
                if not os.path.exists(latest_video) or not os.access(latest_video, os.R_OK):
                    print(f"Cannot access video file: {latest_video}")
                    return
                    
                # Check file size
                file_size = os.path.getsize(latest_video)
                if file_size == 0:
                    print(f"Video file is empty: {latest_video}")
                    return
                
                # Send text message first (more reliable)
                alert_emoji = "😴" if alert_type == "drowsy" else "🥱"
                await self.bot.send_message(
                    chat_id=CHAT_ID,
                    text=f"{alert_emoji} ALERT: {message}\nCapturing 10-second video...",
                    parse_mode=ParseMode.HTML
                )
                
                # Then send video with retry logic
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        with open(latest_video, 'rb') as video_file:
                            # Removed the timeout parameter
                            await self.bot.send_video(
                                chat_id=CHAT_ID,
                                video=video_file,
                                caption=f"{alert_emoji} {message} - 10-second capture"
                            )
                        print(f"Successfully sent {alert_type} alert video")
                        break  # Success, exit retry loop
                    except Exception as e:
                        if attempt < max_retries - 1:
                            print(f"Telegram send attempt {attempt+1} failed: {e}. Retrying...")
                            await asyncio.sleep(2)  # Wait before retry
                        else:
                            print(f"All retries failed for video send: {e}")
                            # Send a message that video couldn't be sent
                            await self.bot.send_message(
                                chat_id=CHAT_ID,
                                text=f"⚠️ Could not send video for {alert_type} alert: {message}. Please check logs.",
                                parse_mode=ParseMode.HTML
                            )
            except Exception as e:
                print(f"Telegram Async Error: {e}")

    def update_video_feed(self, frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_frame.config(image=imgtk)
        self.video_frame.image = imgtk
        self.root.update()

    def cleanup(self):
        self.detection_active = False
        if self.cap.isOpened():
            self.cap.release()
        if self.video_writer:
            self.video_writer.release()
        # Clean up TTS if initialized
        if self.tts_engine is not None:
            try:
                self.tts_engine.stop()
            except:
                pass
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsyDetector(root)
    root.protocol("WM_DELETE_WINDOW", app.cleanup)
    root.mainloop()
