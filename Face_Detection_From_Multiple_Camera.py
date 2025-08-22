import cv2
import os
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import glob
import subprocess

def process_video(video_name, target_embedding, data_folder, output_folder, mtcnn, resnet, device):
    video_path = os.path.join(data_folder, video_name)
    output_path = os.path.join(output_folder, video_name.replace(".mp4", "_processed.mp4"))
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    camera_label = video_name.replace(".mp4", "")
    frame_number = 0
    written_frames = 0
    threshold = 1.0  # Distance threshold

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(rgb_frame)

        boxes, probs = mtcnn.detect(pil_frame)
        match_found = False
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                face_tensor_list = mtcnn.extract(pil_frame, np.array([box]), None)
                if face_tensor_list is None or len(face_tensor_list) == 0:
                    continue
                face_tensor = face_tensor_list[0].to(device)
                if face_tensor.ndim == 3 and face_tensor.shape == 1:
                    face_tensor = face_tensor.repeat(3, 1, 1)
                elif face_tensor.ndim == 2:
                    face_tensor = face_tensor.unsqueeze(0).repeat(3, 1, 1)
                with torch.no_grad():
                    input_tensor = face_tensor.unsqueeze(0)
                    face_embedding = resnet(input_tensor).cpu().numpy()
                dist = np.linalg.norm(face_embedding - target_embedding)
                if dist < threshold:
                    match_found = True
                    break

        if match_found:
            timestamp = frame_number / fps
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"Camera: {camera_label}, Time: {timestamp:.2f}s"
            cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            out.write(frame)
            written_frames += 1

        frame_number += 1

    cap.release()
    out.release()

    if written_frames == 0:
        if os.path.exists(output_path):
            os.remove(output_path)
        print(f"No matching frames found in {video_name}. Output file removed.")
    else:
        print(f"Processed {video_name} → {output_path} ({written_frames} frames written)")

def merge_videos_ffmpeg(output_folder, final_output):
    video_files = sorted(glob.glob(os.path.join(output_folder, "*_processed.mp4")))
    if not video_files:
        print("No processed video files found!")
        return
    file_list_path = os.path.join(output_folder, "file_list.txt")
    with open(file_list_path, "w") as f:
        for video in video_files:
            full_path = os.path.abspath(video)
            f.write(f"file '{full_path}'\n")
    ffmpeg_command = [
        "ffmpeg",
        "-f", "concat",
        "-safe", "0",
        "-i", file_list_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-strict", "experimental",
        final_output
    ]
    print("Merging processed videos with FFmpeg...")
    result = subprocess.run(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print("FFmpeg output:", result.stdout)
    print("FFmpeg errors:", result.stderr)
    if result.returncode == 0:
        print(f"Final summary video saved: {final_output}")
    else:
        print("Error merging videos using FFmpeg.")
    if os.path.exists(file_list_path):
        os.remove(file_list_path)

def main():
    # === Paths ===
    DATA_FOLDER = r"C:\Users\saiku\OneDrive\Desktop\DV Lab\FaceRecognitionProject\data"
    OUTPUT_FOLDER = r"C:\Users\saiku\OneDrive\Desktop\DV Lab\FaceRecognitionProject\output"
    TARGET_IMAGE_PATH = os.path.join(DATA_FOLDER, "target.jpeg")
    FINAL_OUTPUT = os.path.join(OUTPUT_FOLDER, "final_summary.mp4")
    CAM_VIDEOS = [f"cam{i}.mp4" for i in range(1, 8)]  # cam1.mp4 to cam7.mp4

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(image_size=160, margin=20, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    target_img_cv = cv2.imread(TARGET_IMAGE_PATH)
    if target_img_cv is None:
        raise FileNotFoundError(f"Target image not found at: {TARGET_IMAGE_PATH}")

    target_img_rgb = cv2.cvtColor(target_img_cv, cv2.COLOR_BGR2RGB)
    target_pil = Image.fromarray(target_img_rgb)
    target_face = mtcnn(target_pil)
    if target_face is None:
        raise ValueError("No face detected in the target image.")

    if target_face.ndim == 3 and target_face.shape[0] == 1:
        target_face = target_face.repeat(3, 1, 1)

    with torch.no_grad():
        target_embedding = resnet(target_face.unsqueeze(0).to(device)).cpu().numpy()

    print("Processing videos for face recognition...")
    for cam in CAM_VIDEOS:
        process_video(cam, target_embedding, DATA_FOLDER, OUTPUT_FOLDER, mtcnn, resnet, device)

    merge_videos_ffmpeg(OUTPUT_FOLDER, FINAL_OUTPUT)


if __name__ == "__main__":
    main()
