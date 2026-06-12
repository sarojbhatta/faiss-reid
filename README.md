# Person Identification & Recognition Pipeline

A comprehensive deep learning pipeline for real-time person detection, tracking, and identification in video footage. This system uses multi-modal feature extraction (appearance, skeletal, and gait analysis) combined with efficient similarity search to build and query a person identity database.

## Features

- **Person Detection & Tracking**: YOLOv8-based detection with ByteTrack for consistent multi-frame tracking
- **Person Segmentation**: SAM2-based semantic segmentation with GrabCut fallback
- **Pose Estimation**: MediaPipe-based skeletal keypoint detection
- **Appearance Embeddings**: OSNet-based deep appearance features
- **Gait Analysis**: Skeletal feature extraction for gait-based identification
- **Multi-modal Fusion**: Weighted combination of appearance, skeletal, and gait features
- **Fast Retrieval**: FAISS-based vector similarity search for efficient person matching
- **Interactive Enrollment**: Real-time identity labeling during video processing

## Directory Structure

```
program/
├── config.yaml                  # Main configuration file
├── README.md                    # Readme file
├── requirements.txt             # Python dependencies
├── yolov8n.pt                   # YOLOv8 model weights
│
├── pipeline/                    # Core processing modules
│   ├── detector.py              # Person detection & tracking (YOLO + ByteTrack)
│   ├── segmentor.py             # Person segmentation (SAM2 / GrabCut)
│   ├── pose.py                  # Pose/skeletal estimation (MediaPipe)
│   ├── features.py              # Feature extraction from skeletons
│   ├── embedder.py              # Appearance embedding generation (OSNet)
│   ├── gait.py                  # Gait pattern analysis
│   ├── database.py              # Identity database & FAISS index management
│   └── __init__.py
│
├── scripts/                     # User-facing scripts
│   ├── process_video.py         # Main ingestion pipeline: detect → segment → pose → embed → store
│   ├── recognize.py             # Recognition mode: identify & annotate people in video
│   ├── identify.py              # Query database from image or short video clip
│   ├── query_video.py           # Advanced querying & retrieval
│   ├── manage_db.py             # Database maintenance & utilities
│   └── visualize_pipeline.py    # Pipeline visualization & debugging
│
└── data/                        # Data storage
    ├── checkpoints/             # Model weights
    │   ├── pose_landmarker_full.task    # MediaPipe pose model
    │   └── sam2_hiera_small.pt          # SAM2 segmentation model
    ├── db/                      # Identity database
    │   ├── identities.db        # SQLite database
    │   ├── index.faiss          # FAISS similarity index
    │   └── index.faiss.idmap.json       # FAISS ID mapping
    ├── videos/                  # Input video storage
    │   ├── Participant_1/
    │   ├── Participant_2/
    │   └── Participant_3/
    ├── output/                  # Annotated video output
    └── viz/                     # Visualization outputs
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)
- Apple Silicon (MPS) or other compute device support

### Setup

1. **Clone or navigate to the project:**
   ```bash
   cd program
   ```

2. **Install core dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install SAM2** (required for segmentation):
   ```bash
   pip install git+https://github.com/facebookresearch/sam2.git
   ```

4. **Install torchreid** (optional, improves appearance embeddings):
   ```bash
   pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
   ```
   If not installed, the system will automatically fall back to ResNet50 (via torchvision).

## Configuration

Edit `config.yaml` to customize pipeline parameters:

- **Detection**: YOLOv8 model, confidence threshold, device selection (mps/cuda/cpu)
- **Segmentation**: SAM2 checkpoint and complexity settings
- **Pose Estimation**: MediaPipe complexity and confidence thresholds
- **Embedding**: OSNet model, weights, and torchvision fallback
- **Database**: Weights for fusing appearance (0.3), skeletal (0.5), and gait (0.2) features
- **Video Processing**: Frame skipping, max frames, track merging threshold

## Usage

### 1. Process a Video (Registration)
Extract persons from a video and interactively label them:
```bash
python scripts/process_video.py --video data/videos/clip.mp4
```

After processing, you'll be prompted to name each new detected person. Their features are automatically stored in the FAISS index.

### 2. Recognize Persons in a Video
Identify and annotate all persons in a video using the enrolled database:
```bash
python scripts/recognize.py --video data/videos/test_clip.mp4
python scripts/recognize.py --video data/videos/test_clip.mp4 --out data/output/annotated.mp4
```

### 3. Identify from an Image or Short Clip
Query the database with a single image or short video:
```bash
# From image
python scripts/identify.py --image path/to/person.jpg

# From video
python scripts/identify.py --video path/to/clip.mp4

# List all known identities
python scripts/identify.py --list

# Rename an identity
python scripts/identify.py --rename <id> "New Name"
```

### 4. Manage the Database
```bash
python scripts/manage_db.py  # Database utilities and maintenance
```

### 5. Query & Retrieve
```bash
python scripts/query_video.py  # Advanced querying and retrieval
```

### 6. Visualize the Pipeline
```bash
python scripts/visualize_pipeline.py  # Debug and visualize pipeline outputs
```

## Pipeline Architecture

The system operates in two modes:

### Registration/Enrollment Mode (process_video.py)
1. **Detection**: YOLOv8 + ByteTrack detect and track all persons
2. **Segmentation**: SAM2 creates silhouettes for each person
3. **Pose Estimation**: MediaPipe extracts 33 skeleton keypoints per frame
4. **Feature Aggregation**: Skeletal landmarks and silhouettes accumulated over entire track
5. **Embedding**: OSNet generates appearance features
6. **Gait Analysis**: Compute gait-specific descriptors from skeletal motion
7. **Storage**: Multi-modal features indexed in FAISS for fast similarity search

### Recognition Mode (recognize.py)
1. Same detection, segmentation, and pose pipeline
2. **Query**: For each person, extract multi-modal features
3. **Retrieval**: FAISS finds K nearest neighbors in appearance/gait/skeletal space
4. **Fusion**: Weighted combination of similarity scores
5. **Matching**: If similarity > threshold, assign identity; otherwise label as "Unknown"
6. **Visualization**: Draw silhouettes and identity labels on output video

## Key Parameters

- **appearance_weight**: 0.3 (30% for appearance embeddings)
- **skeletal_weight**: 0.5 (50% for pose-based features)
- **gait_weight**: 0.2 (20% for gait patterns)
- **match_threshold**: 0.75 (cosine similarity threshold for identity match)
- **frame_skip**: 5 (process every 5th frame for efficiency)

Adjust these in `config.yaml` based on use case.

## Output

- **Enrolled Identities**: Stored in `data/db/identities.db` and indexed in `data/db/index.faiss`
- **Annotated Videos**: Saved to `data/output/` with person silhouettes and identity labels
- **Visualizations**: Debug outputs saved to `data/viz/`

## Performance Notes

- Default device: MPS (Apple Silicon). Change to "cuda" in config.yaml for NVIDIA GPUs or "cpu" for CPU-only.
- Frame skipping (default: 5) speeds up processing at slight accuracy cost.
- FAISS provides sub-second queries even with large databases.

## Dependencies

See `requirements.txt` for all Python packages. Key libraries:
- **ultralytics**: YOLOv8 for detection
- **mediapipe**: Pose estimation
- **opencv-python**: Video I/O
- **torch + torchvision**: Deep learning framework
- **faiss-cpu**: Vector similarity search
- **torchreid**: (optional) Appearance embeddings
- **SAM2**: (optional) Advanced segmentation

## Troubleshooting

- **Out of memory**: Reduce `frame_skip`, enable `max_frames` in config.yaml
- **Poor recognition**: Increase `match_threshold`, review enrolled samples
- **Slow processing**: Enable frame skipping, use GPU device (mps/cuda)
- **Missing torchreid**: System will automatically fall back to ResNet50

## License & Attribution

This project combines state-of-the-art models:
- YOLOv8 (Ultralytics)
- SAM2 (Meta)
- MediaPipe (Google)
- FAISS (Meta)
- OSNet / torchreid (Kaiyuan Zhou)
