## Yes. PPE is **not** your only option.

I suggested construction PPE because it is easy to define, easy to evaluate, and directly produces business events such as “worker without helmet.” But for **your portfolio**, a project in **sports analytics** or **intelligent surveillance** could be more interesting and more aligned with your interest in video understanding and efficient real-time pipelines.

The important requirement is not the domain. The important requirement is that your project proves:

```text
Custom dataset workflow → YOLO fine-tuning → ONNX deployment → real-time inference
→ tracking/localization → meaningful event logging → latency/accuracy optimization
```

---

# My Recommendation: Build a **Real-Time Football Analytics System**

## Project Title

# **MatchVision AI: Real-Time Football Player, Ball and Referee Tracking with Tactical Event Analytics Using YOLO and ONNX**

This is more unique than PPE detection and still matches the client requirement very strongly.

---

# 1. What the System Would Do

Given a football match video or live camera stream, your system detects and tracks:

| Object     | Purpose                                   |
| ---------- | ----------------------------------------- |
| Player     | Player localization and tracking          |
| Goalkeeper | Separate goalkeeper analysis              |
| Referee    | Avoid including referee in team analytics |
| Ball       | Ball localization and event estimation    |

Then it provides analytics such as:

* Player tracking IDs.
* Team classification based on jersey colour.
* Player movement trails.
* Heatmaps.
* Ball location tracking.
* Approximate possession by nearest player/team.
* Zone entry events, such as final-third entries.
* Possible shot or pass event candidates.
* Real-time FPS and latency monitoring.
* Logged events with timestamps and evidence frames.

SoccerNet Tracking is particularly suitable because its official tracking task contains football video clips with annotated tracklets from the main broadcast camera, and its object set includes players from both teams, goalkeepers, referees, staff, and the ball. Its benchmark also uses tracking metrics such as **HOTA**, decomposed into detection accuracy and association accuracy. ([soccer-net.org][1])

---

# 2. Why Football Analytics Is Better for You Than PPE

| Criterion                              | PPE Monitoring |  Football Analytics |
| -------------------------------------- | -------------: | ------------------: |
| Easy to finish                         |      Excellent |            Moderate |
| Direct YOLO/ONNX fit                   |      Excellent |           Excellent |
| Tracking importance                    |       Moderate |           Very high |
| Visual appeal in portfolio             |           Good |           Excellent |
| Unique compared with typical projects  |        Average |              Strong |
| Opportunity for analytics dashboard    |           Good |           Excellent |
| Difficulty                             |       Moderate | Mid-to-senior level |
| Matches your video/multimodal interest |         Medium |                High |

PPE monitoring is more straightforward. Football analytics is more technically impressive because it forces you to handle:

* Small-object detection, especially the ball.
* Fast camera movement.
* Similar-looking objects, since all players look alike.
* Occlusion.
* Long-term tracking.
* Real-time analytics from temporal trajectories.

Those are exactly the types of problems that make a computer vision project look serious.

---

# 3. Best Dataset for the Football Project

## Primary Dataset: **SoccerNet Tracking**

SoccerNet Tracking provides:

* Football broadcast videos from the main camera.
* Player tracklets and bounding boxes.
* Detection-and-tracking tasks from raw video.
* Football-relevant object categories, including players, goalkeepers, referees and the ball.
* Official evaluation based on HOTA, DetA and AssA. ([soccer-net.org][1])

### Objects You Can Train YOLO On

Use these classes initially:

```yaml
names:
  0: player
  1: goalkeeper
  2: referee
  3: ball
```

You do not need to begin by separating left-team and right-team players in the detector. Instead:

1. YOLO detects `player`.
2. A colour-based team-classification module groups player crops by jersey colour.
3. Tracking maintains identities across frames.

That is cleaner than forcing YOLO to classify team membership directly.

---

## Secondary Dataset: **SportsMOT**

SportsMOT is another excellent public sports dataset. It contains **240 video clips** across football, basketball and volleyball, with player tracking annotations in MOTChallenge-style format. It was designed for difficult scenarios involving fast player motion, camera movement and similar appearances. However, its objective is to track players on the playing surface; it does **not** provide the football-specific ball/referee analytics that SoccerNet supports. ([GitHub][2])

### How You Could Use It

Use SoccerNet for the main football system, and optionally use SportsMOT for an additional generalization experiment:

```text
Train/evaluate player tracker on football clips
→ test whether the detector/tracker handles basketball or volleyball movement
```

However, for one clean portfolio project, **SoccerNet alone is enough**.

---

# 4. Complete Football Analytics Project Scope

## System Name

# **MatchVision AI**

## Input

```text
Recorded football video
Webcam recording of a local game
RTSP/live camera stream
```

## Output

```text
Real-time detection boxes
Player tracking IDs
Team assignment
Ball tracking
Player trails
Pitch zones
Possession estimation
Event log
Latency and FPS dashboard
```

---

# 5. Core Features

## A. Object Detection

Fine-tune YOLOv8 on SoccerNet annotations for:

| Class      | Difficulty                                         |
| ---------- | -------------------------------------------------- |
| Player     | Medium                                             |
| Goalkeeper | Medium                                             |
| Referee    | Medium                                             |
| Ball       | Very difficult because it is small and fast-moving |

The ball is important because it makes the project genuinely challenging. A normal person detector is easy; detecting a tiny football in broadcast footage is not.

---

## B. Real-Time Tracking

Use ByteTrack or BoT-SORT after YOLO detection.

Track:

```text
Player #03
Player #07
Goalkeeper #01
Referee #01
Ball Track
```

### Tracking Metrics

Do not evaluate only bounding-box detection. Since SoccerNet is a tracking dataset, report:

| Metric      | Meaning                                 |
| ----------- | --------------------------------------- |
| HOTA        | Overall tracking quality                |
| DetA        | Detection component of tracking         |
| AssA        | Identity association quality            |
| IDF1        | Identity consistency                    |
| MOTA        | Overall tracking errors                 |
| ID switches | How often identities change incorrectly |

This is much stronger than reporting only YOLO `mAP50`.

---

## C. Team Classification

Once a player bounding box is detected:

1. Crop the upper jersey region.
2. Remove grass/background pixels approximately using colour masking or segmentation.
3. Extract dominant jersey colour.
4. Cluster players into Team A and Team B using K-means.
5. Keep goalkeeper and referee separately.

Example overlay:

```text
ID 08 | Team A
ID 12 | Team B
ID 01 | Referee
```

### Why This Is Good

It shows you understand system decomposition:

```text
YOLO = detect objects
Tracker = maintain identity
Colour classifier = assign teams
Rule engine = produce football analytics
```

Do not make one model responsible for everything.

---

## D. Pitch Localization and Zones

Create approximate pitch zones using a manually selected polygon or simple homography setup.

Example zones:

```text
Defensive third
Middle third
Final third
Penalty area
Left wing
Right wing
```

Then log events such as:

```text
Team A entered final third at 03:21
Player #08 entered penalty area at 04:11
Ball remained in Team B defensive third for 14.3 seconds
```

For your first version, allow the user to configure zones manually by clicking pitch corners. Automatic pitch calibration can be an advanced addition.

---

## E. Ball Possession Estimation

This should be labelled clearly as **approximate possession**, not perfect event recognition.

### Basic Logic

For each frame:

1. Detect the ball.
2. Find the nearest tracked player.
3. Assign short-term possession to that player when distance is below a threshold.
4. Smooth results over a temporal window.
5. Aggregate by team.

Example:

```text
Possession Estimate:
Team A: 54.2%
Team B: 45.8%
```

### Better Temporal Rule

Do not change possession because of a single frame.

```python
Possession is assigned only when:
- ball is detected near the same player/team for N consecutive frames
- confidence exceeds threshold
- the estimated assignment is temporally stable
```

---

## F. Event Logging

Your project should record meaningful analytics rather than simply drawing boxes.

### Events to Store

| Event Type                   | Meaning                                    |
| ---------------------------- | ------------------------------------------ |
| `PLAYER_ENTERED_FINAL_THIRD` | Tracked player crosses into attacking zone |
| `BALL_ENTERED_PENALTY_AREA`  | Ball is localized inside penalty region    |
| `POSSESSION_CHANGE`          | Ball possession changes between teams      |
| `POSSIBLE_SHOT`              | Ball moves rapidly toward goal area        |
| `TRACK_LOST`                 | Important player or ball track disappears  |
| `HIGH_LATENCY_WARNING`       | Pipeline falls below target FPS            |

### Example Stored Event

```json
{
  "timestamp": "00:04:11.280",
  "event_type": "BALL_ENTERED_PENALTY_AREA",
  "team": "Team_A",
  "player_id": 8,
  "ball_confidence": 0.77,
  "frame_path": "evidence/frame_000982.jpg",
  "model_backend": "onnx_fp16",
  "pipeline_latency_ms": 25.4
}
```

---

# 6. Architecture

```text
Football Video / Live Camera
        │
        ▼
Frame Capture and Buffering
        │
        ▼
YOLOv8 Detector
Player | Goalkeeper | Referee | Ball
        │
        ▼
Exported ONNX Runtime Model
        │
        ▼
Bounding Box Postprocessing + NMS
        │
        ▼
ByteTrack / BoT-SORT Tracking
        │
        ├── Player Track IDs
        ├── Ball Trajectory
        └── Referee Filtering
        │
        ▼
Team Colour Assignment
        │
        ▼
Pitch Zone Mapping
        │
        ▼
Analytics Rule Engine
        ├── Possession Estimation
        ├── Final Third Entries
        ├── Ball in Penalty Area
        └── Possible Shot Candidate
        │
        ▼
SQLite Event Database + Evidence Images
        │
        ▼
Dashboard
Live View | Event Timeline | Heatmaps | Runtime Benchmark
```

---

# 7. Evaluation Plan

This is where your project becomes mid-level or senior-style.

## A. Detection Evaluation

Measure separately for every class:

| Class      | Precision | Recall | mAP50 | mAP50-95 |
| ---------- | --------: | -----: | ----: | -------: |
| Player     |           |        |       |          |
| Goalkeeper |           |        |       |          |
| Referee    |           |        |       |          |
| Ball       |           |        |       |          |

You must highlight the **ball detection recall**, because that is likely to be the bottleneck.

---

## B. Tracking Evaluation

| Model Setup              | HOTA | DetA | AssA | IDF1 | ID Switches |
| ------------------------ | ---: | ---: | ---: | ---: | ----------: |
| YOLOv8n + ByteTrack      |      |      |      |      |             |
| YOLOv8s + ByteTrack      |      |      |      |      |             |
| YOLOv8s + BoT-SORT       |      |      |      |      |             |
| ONNX YOLOv8s + ByteTrack |      |      |      |      |             |

This is especially appropriate because SoccerNet's official tracking benchmark evaluates HOTA, DetA and AssA. ([soccer-net.org][1])

---

## C. Real-Time Performance Evaluation

Do not measure only the model forward pass.

| Pipeline Component         | Metric               |
| -------------------------- | -------------------- |
| Video decoding             | milliseconds/frame   |
| Letterbox resizing         | milliseconds/frame   |
| ONNX inference             | milliseconds/frame   |
| NMS and coordinate scaling | milliseconds/frame   |
| Tracking                   | milliseconds/frame   |
| Team classification        | milliseconds/frame   |
| Analytics rules            | milliseconds/frame   |
| Rendering                  | milliseconds/frame   |
| Total latency              | milliseconds/frame   |
| Throughput                 | FPS                  |
| P95 latency                | worst-case stability |

### Backend Comparison Table

| Backend      | Model   | Input Size | mAP50-95 | Ball Recall | HOTA | End-to-End FPS | P95 Latency |
| ------------ | ------- | ---------: | -------: | ----------: | ---: | -------------: | ----------: |
| PyTorch FP32 | YOLOv8n |        640 |          |             |      |                |             |
| ONNX FP32    | YOLOv8n |        640 |          |             |      |                |             |
| ONNX INT8    | YOLOv8n |        640 |          |             |      |                |             |
| PyTorch FP32 | YOLOv8s |        640 |          |             |      |                |             |
| ONNX FP32    | YOLOv8s |        640 |          |             |      |                |             |

---

## D. Calibration and Threshold Evaluation

Because the ball is tiny and frequently missed, a single global confidence threshold may be poor.

Evaluate:

| Detection Threshold | Player Precision | Player Recall | Ball Precision | Ball Recall | FPS |
| ------------------: | ---------------: | ------------: | -------------: | ----------: | --: |
|                0.15 |                  |               |                |             |     |
|                0.25 |                  |               |                |             |     |
|                0.40 |                  |               |                |             |     |
|                0.55 |                  |               |                |             |     |

You may discover that:

```text
player confidence threshold = 0.45
ball confidence threshold = 0.15
```

This is realistic because ball detections will typically be less confident than player detections.

---

# 8. Optimization Experiments

## Experiment 1: Resolution Versus Ball Recall

Small ball detection will be sensitive to image resolution.

| Input Resolution | Player mAP | Ball Recall | ONNX FPS | Decision               |
| ---------------: | ---------: | ----------: | -------: | ---------------------- |
|              416 |            |             |          | Too small?             |
|              512 |            |             |          | Fast deployment        |
|              640 |            |             |          | Baseline               |
|              960 |            |             |          | Better ball visibility |

This is more meaningful than simply comparing YOLO model sizes.

---

## Experiment 2: Full-Frame Versus Region-Based Ball Search

A senior-style addition is a second-stage ball detector.

### Pipeline

```text
Full-frame YOLO detects players and probable ball area
        ↓
Crop expanded region around active play area
        ↓
Small-object ball detector runs at higher local resolution
```

Compare:

| Method                                   | Ball Recall | Latency | FPS |
| ---------------------------------------- | ----------: | ------: | --: |
| Full-frame only                          |             |         |     |
| High-resolution full-frame               |             |         |     |
| Region-based second-stage ball detection |             |         |     |

This gives your project a real engineering research angle: **how to improve tiny-object detection while keeping real-time speed**.

---

## Experiment 3: PyTorch Versus ONNX Versus Quantized ONNX

| Backend                     | Model Size | Accuracy Drop | Mean Latency | FPS |
| --------------------------- | ---------: | ------------: | -----------: | --: |
| PyTorch FP32                |            |      Baseline |              |     |
| ONNX FP32                   |            |               |              |     |
| ONNX FP16, GPU if supported |            |               |              |     |
| ONNX INT8, CPU              |            |               |              |     |

---

# 9. What About a Surveillance Project?

That is also a very good option. In fact, if your main goal is to match a commercial CCTV/object-detection job, surveillance may be the most directly applicable domain.

## Recommended Surveillance Project

# **UrbanWatch AI: Real-Time Aerial/CCTV Traffic and Crowd Monitoring Using YOLO and ONNX**

### Dataset: VisDrone

VisDrone is an official drone-based detection and tracking benchmark containing **288 video clips with 261,908 frames** and **10,209 static images**, covering pedestrians, cars, bicycles, vans, trucks and other urban targets. The dataset includes more than **2.6 million annotated bounding boxes**, as well as object attributes related to visibility and occlusion. It provides both detection and multi-object-tracking subsets. ([GitHub][3])

### What You Build

| Module                        | Function                                          |
| ----------------------------- | ------------------------------------------------- |
| Object detector               | Detect pedestrians and vehicles                   |
| Tracker                       | Track people and vehicles across frames           |
| Virtual line crossing         | Count vehicles entering/exiting a road            |
| Restricted-zone monitoring    | Detect pedestrians entering danger regions        |
| Crowd density estimation      | Count people in predefined areas                  |
| Traffic congestion estimation | Measure vehicle density and motion                |
| ONNX deployment               | Real-time optimized inference                     |
| Event logger                  | Store counts, zone breaches and congestion alerts |

### Events You Can Log

```text
Vehicle crossed Line A
Pedestrian entered restricted road zone
Crowd density exceeded threshold
Traffic queue length exceeded limit
Vehicle remained stationary for prolonged duration
```

### Important Limitation

Do not claim that VisDrone alone gives you labels for crimes, violence, suspicious behaviour or accidents. It gives you object detection and tracking annotations. Your logged events should therefore be based on **trajectory and zone rules**, unless you create and validate an additional event-labelled dataset.

---

# 10. Sports Analytics vs Surveillance vs PPE

| Project                                  |       Dataset Quality | Difficulty | Portfolio Uniqueness | Client Relevance | Best For                          |
| ---------------------------------------- | --------------------: | ---------: | -------------------: | ---------------: | --------------------------------- |
| PPE Compliance Monitoring                |                  High |     Medium |               Medium |        Excellent | Fastest complete product          |
| Football Analytics with SoccerNet        |                  High |       High |            Excellent |        Very Good | Strongest CV/video portfolio      |
| Traffic/Crowd Surveillance with VisDrone |                  High |       High |               Strong |        Excellent | Commercial surveillance jobs      |
| AI City Smart Traffic Analytics          | High but larger scope |  Very High |            Excellent |        Excellent | Advanced extension after baseline |

AI City Challenge is an advanced surveillance direction: its currently listed accessible datasets include road-object detection in fisheye cameras, multi-camera 3D perception, traffic safety description and analysis, warehouse spatial intelligence, city-scale tracking and traffic anomaly detection. It is powerful, but I would treat it as a later extension rather than your first end-to-end YOLO/ONNX project because its scope can become large quickly. ([AICity Challenge][4])

---

# 11. Which One Should You Actually Choose?

## My recommendation for you: **Football Analytics**

You already appear more interested in dynamic visual understanding and video-based AI than in a standard industrial detector. Football analytics gives you:

* Object detection.
* Tiny-object localization.
* Multi-object tracking.
* Temporal reasoning.
* Real-time deployment.
* Performance optimization.
* Analytics dashboard.
* Interesting demo videos.
* A portfolio project that is not another generic helmet detector.

## Build This Exact Project

# **MatchVision AI: Real-Time Football Analytics with Player/Ball Tracking, Possession Estimation and ONNX Deployment**

### Minimum Scope

| Feature                                    | Required |
| ------------------------------------------ | -------- |
| SoccerNet dataset setup                    | Yes      |
| Annotation conversion to YOLO format       | Yes      |
| YOLOv8n and YOLOv8s fine-tuning            | Yes      |
| Classes: player, goalkeeper, referee, ball | Yes      |
| ONNX export and ONNX Runtime inference     | Yes      |
| Real-time video demo                       | Yes      |
| ByteTrack or BoT-SORT integration          | Yes      |
| Team colour classification                 | Yes      |
| Ball tracking                              | Yes      |
| Zone mapping                               | Yes      |
| Possession estimation                      | Yes      |
| Event logging                              | Yes      |
| Accuracy evaluation                        | Yes      |
| Tracking evaluation                        | Yes      |
| End-to-end latency profiling               | Yes      |
| Confidence calibration                     | Yes      |
| FP32 versus INT8/FP16 comparison           | Yes      |
| Failure analysis                           | Yes      |
| Dockerized application                     | Yes      |

---

# 12. Development Roadmap

## Stage 1 — Detection Baseline

* Download SoccerNet Tracking clips and annotations.
* Convert bounding-box labels into YOLO format.
* Collapse labels into `player`, `goalkeeper`, `referee`, `ball`.
* Train YOLOv8n at 640 resolution.
* Train YOLOv8s at 640 resolution.
* Evaluate per-class mAP and ball recall.

## Stage 2 — ONNX Deployment

* Export the best detector to ONNX.
* Implement inference through ONNX Runtime.
* Verify that ONNX results closely match PyTorch output.
* Measure preprocessing, inference, NMS and end-to-end FPS.

## Stage 3 — Tracking and Teams

* Integrate ByteTrack or BoT-SORT.
* Evaluate HOTA, IDF1 and ID switches.
* Classify tracked players into teams using jersey colours.
* Render trails and IDs.

## Stage 4 — Analytics Layer

* Add manually configured pitch zones.
* Add approximate possession.
* Add final-third and penalty-area entry events.
* Save event snapshots and JSON/SQLite logs.

## Stage 5 — Optimization

* Test `416`, `512`, `640`, and possibly `960` image sizes.
* Test YOLOv8n versus YOLOv8s.
* Test PyTorch versus ONNX.
* Test FP32 versus optimized ONNX.
* Measure ball recall versus FPS.
* Document failure cases such as occlusion, camera pans and missed ball detections.

---

# 13. A More Practical Alternative If Football Ball Detection Becomes Too Difficult

Use **SportsMOT** and build:

# **CourtTrack AI: Real-Time Player Tracking and Movement Analytics Across Football, Basketball and Volleyball**

It would include:

* Player detection.
* Multi-player tracking.
* Trajectory visualization.
* Player speed estimation in image coordinates.
* Occupancy heatmaps.
* Entry/exit counts.
* Team clustering where feasible.
* ONNX deployment and FPS benchmarking.

This removes the hardest component, the ball, while still giving you a strong tracking-and-deployment project. SportsMOT includes 240 clips from basketball, football and volleyball and provides MOT-format annotations with train/validation/test structure and conversion/evaluation tooling. ([GitHub][2])

However, **MatchVision AI using SoccerNet is the stronger finished portfolio story** because ball location and football-specific events make the final application more convincing.

---

## Final Decision

| Goal                                                   | Choose                                |
| ------------------------------------------------------ | ------------------------------------- |
| Fastest project to finish for freelancing application  | PPE Monitoring                        |
| Most interesting and portfolio-distinctive project     | **Football Analytics with SoccerNet** |
| Most directly commercial surveillance-oriented project | VisDrone Traffic/Crowd Monitoring     |
| Most advanced later extension                          | AI City Smart Traffic Analytics       |

For your case, I would not choose PPE unless you need a project very quickly. I would build **football analytics with SoccerNet**, but control the scope carefully: start with detection, tracking and ONNX benchmarking; then add team assignment, zones, possession estimation and event logging after the real-time pipeline is stable.

[1]: https://www.soccer-net.org/tasks/tracking "SoccerNet - Tracking"
[2]: https://github.com/MCG-NJU/SportsMOT "GitHub - MCG-NJU/SportsMOT: [ICCV 2023] SportsMOT: A Large Multi-Object Tracking Dataset in Multiple Sports Scenes · GitHub"
[3]: https://github.com/VisDrone/VisDrone-Dataset "GitHub - VisDrone/VisDrone-Dataset: The dataset for drone based detection and tracking is released, including both image/video, and annotations. · GitHub"
[4]: https://www.aicitychallenge.org/ai-city-challenge-dataset-access/ "AI City Challenge Dataset Access – AI CITY CHALLENGE"
