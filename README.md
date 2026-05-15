# AI Face Recognition (OpenCV)

A clean from-scratch starter project for:
- Registering known faces from webcam
- Training an OpenCV LBPH recognizer
- Real-time face recognition from webcam

## Tech Stack
- Python 3.14 (virtual environment)
- OpenCV (opencv-contrib-python)
- NumPy

## Project Layout

AI-Face-Recognition/
- src/app.py
- data/faces/
- models/
- requirements.txt

## Setup

1) Create and activate virtual environment (if needed):

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies:

```powershell
You can also place images into the `public` folder at the project root and reference them by filename:

```powershell
pip install -r requirements.txt
python src/app.py --mode register --name "YourName" --image-name "face.jpg" --samples 20 --occupation "Student" --age 21 --identity-number "STU123"
```

## Usage

Run commands from the project root.

1) Register a person (with metadata) and auto-train model:

```powershell
python src/app.py --mode register --name Kuldeep --samples 25
```

You will be prompted to enter:
- **Occupation** (e.g., Engineer, Manager, Student)
- **Age** (e.g., 25, 30)
- **Identity Number** (e.g., EMP123, STU456)

Controls in register window:
- C: capture current detected face
- Q: quit

2) Re-train from existing saved images:

```powershell
python src/app.py --mode train
```

3) Start recognition (with personalized greetings):

```powershell
python src/app.py --mode recognize --threshold 70
```

When a face is recognized, console shows:
```
✓ Hello, Kuldeep! How is your Engineer going?
  Age: 30 | ID: EMP123 | Confidence: 45.2
```

Controls in recognition window:
- Q: quit

4) View all registered profiles:

```powershell
python src/app.py --mode view-profiles
```

Output:
```
======================================================================
REGISTERED PROFILES
======================================================================

Name: Kuldeep
  Occupation: Engineer
  Age: 30
  Identity Number: EMP123
  Registered: 2026-05-14T15:30:45.123456

======================================================================
```

## Notes
- If camera index 0 does not work, try `--camera 1`.
- Lower threshold means stricter match (`50` is strict, `90` is lenient).
- Better lighting and varied face angles improve recognition quality.
- **Metadata** (occupation, age, identity number) is stored in `models/metadata.json` after registration.
- Each person's face images are stored in `data/faces/<name>/`.
- Trained model saved in `models/lbph_model.yml` and labels in `models/labels.json`.
