import argparse
import json
from datetime import datetime
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pyttsx3


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "faces"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "lbph_model.yml"
LABELS_PATH = MODELS_DIR / "labels.json"
METADATA_PATH = MODELS_DIR / "metadata.json"
PUBLIC_DIR = ROOT / "public"

CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(str(CASCADE_PATH))


class AppError(Exception):
    pass


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    # initialize TTS engine (non-blocking speech will be started on demand)
    init_tts()


def load_metadata() -> dict:
    """Load all person metadata from JSON file."""
    if METADATA_PATH.exists():
        with METADATA_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_metadata(metadata: dict) -> None:
    """Save all person metadata to JSON file."""
    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def get_person_metadata(name: str) -> dict:
    """Get metadata for a specific person."""
    metadata = load_metadata()
    return metadata.get(name, {})


def save_person_metadata(name: str, occupation: str, age: str, identity_number: str) -> None:
    """Save metadata for a person."""
    metadata = load_metadata()
    metadata[name] = {
        "name": name,
        "occupation": occupation,
        "age": age,
        "identity_number": identity_number,
        "registered_at": datetime.now().isoformat(),
    }
    save_metadata(metadata)


def view_all_profiles() -> None:
    """Display all registered profiles with metadata."""
    metadata = load_metadata()
    if not metadata:
        print("No profiles registered yet.")
        return

    print("\n" + "=" * 70)
    print("REGISTERED PROFILES")
    print("=" * 70)
    for name, details in metadata.items():
        print(f"\nName: {details.get('name', 'N/A')}")
        print(f"  Occupation: {details.get('occupation', 'N/A')}")
        print(f"  Age: {details.get('age', 'N/A')}")
        print(f"  Identity Number: {details.get('identity_number', 'N/A')}")
        print(f"  Registered: {details.get('registered_at', 'N/A')}")
    print("\n" + "=" * 70 + "\n")


TTS_ENGINE = None


def init_tts() -> None:
    """Initialize text-to-speech engine if available."""
    global TTS_ENGINE
    try:
        TTS_ENGINE = pyttsx3.init()
    except Exception:
        TTS_ENGINE = None


def _speak_sync(text: str) -> None:
    if TTS_ENGINE is None:
        return
    try:
        TTS_ENGINE.say(text)
        TTS_ENGINE.runAndWait()
    except Exception:
        pass


def speak(text: str) -> None:
    """Speak text asynchronously so UI loop isn't blocked."""
    threading.Thread(target=_speak_sync, args=(text,), daemon=True).start()


# Track when each person was last spoken to (seconds since epoch)
GREETED: set = set()



def detect_largest_face(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, gray
    largest = max(faces, key=lambda box: box[2] * box[3])
    return largest, gray


def normalized_face(gray: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    crop = gray[y : y + h, x : x + w]
    return cv2.resize(crop, (200, 200))


def augment_face_image(face_img: np.ndarray, samples: int) -> list:
    """Create a small set of variants from one face crop for image-only training."""
    variants = [
        face_img,
        cv2.flip(face_img, 1),
        cv2.equalizeHist(face_img),
        cv2.GaussianBlur(face_img, (3, 3), 0),
        np.clip(face_img * 1.1, 0, 255).astype(np.uint8),
        np.clip(face_img * 0.9, 0, 255).astype(np.uint8),
    ]
    generated = []
    for index in range(max(1, samples)):
        base = variants[index % len(variants)].copy()
        if index >= len(variants):
            noise = np.random.default_rng(index).normal(0, 4, base.shape).astype(np.int16)
            base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        generated.append(base)
    return generated


def gather_training_data():
    images = []
    labels = []
    label_to_id = {}

    people = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])
    for person_index, person_dir in enumerate(people):
        label_to_id[person_dir.name] = person_index
        for image_path in person_dir.glob("*.png"):
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            images.append(img)
            labels.append(person_index)

    if not images:
        raise AppError("No training images found. Register at least one face first.")

    return images, np.array(labels, dtype=np.int32), label_to_id


def train_model() -> None:
    images, labels, label_to_id = gather_training_data()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, labels)
    recognizer.save(str(MODEL_PATH))

    with LABELS_PATH.open("w", encoding="utf-8") as f:
        json.dump({"id_to_label": {str(v): k for k, v in label_to_id.items()}}, f, indent=2)

    print(f"Model trained with {len(images)} samples across {len(label_to_id)} people.")


def collect_metadata_from_input(
    name: str,
    occupation: str = "",
    age: str = "",
    identity_number: str = "",
) -> tuple:
    """Use provided metadata values or prompt the user interactively."""
    print(f"\n--- Registering {name} ---")
    if not occupation.strip():
        occupation = input("Enter occupation (e.g., Engineer, Manager, Student): ").strip()
    if not age.strip():
        age = input("Enter age (e.g., 25, 30): ").strip()
    if not identity_number.strip():
        identity_number = input("Enter identity/ID number (e.g., EMP123, STU456): ").strip()
    return occupation, age, identity_number


def save_face_samples(person_dir: Path, face_img: np.ndarray, samples: int) -> int:
    """Save one face crop plus a few simple augmented variants."""
    saved = 0
    for face_variant in augment_face_image(face_img, samples):
        file_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{saved}.png"
        cv2.imwrite(str(person_dir / file_name), face_variant)
        saved += 1
    return saved


def register_person(
    name: str,
    samples: int = 25,
    camera_index: int = 0,
    image_path: str = "",
    occupation: str = "",
    age: str = "",
    identity_number: str = "",
    image_name: str = "",
) -> None:
    person_dir = DATA_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)

    occupation, age, identity_number = collect_metadata_from_input(
        name,
        occupation=occupation,
        age=age,
        identity_number=identity_number,
    )

    # resolve image from public folder if image_name provided
    if not image_path.strip() and image_name.strip():
        candidate = PUBLIC_DIR / image_name
        if candidate.exists():
            image_path = str(candidate)
        else:
            # try common extensions if none provided
            stem = candidate.stem
            for ext in (".png", ".jpg", ".jpeg", ".bmp"):
                p = PUBLIC_DIR / (stem + ext)
                if p.exists():
                    image_path = str(p)
                    break

    if image_path.strip():
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise AppError(f"Could not read image: {image_path}")

        face_box, gray = detect_largest_face(image)
        if face_box is None:
            raise AppError("No face detected in the provided image.")

        face_img = normalized_face(gray, face_box)
        saved = save_face_samples(person_dir, face_img, samples)
        if saved == 0:
            raise AppError("No samples saved from the provided image.")

        save_person_metadata(name, occupation, age, identity_number)
        train_model()
        return

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise AppError("Could not open webcam.")

    print("Register mode")
    print("Press C to capture a sample when your face box is visible.")
    print("Press Q to quit early.")

    captured = 0
    while captured < samples:
        ok, frame = cap.read()
        if not ok:
            continue

        face_box, gray = detect_largest_face(frame)
        view = frame.copy()

        if face_box is not None:
            x, y, w, h = face_box
            cv2.rectangle(view, (x, y), (x + w, y + h), (40, 220, 40), 2)

        cv2.putText(
            view,
            f"{name} samples: {captured}/{samples}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.imshow("Face Registration", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c") and face_box is not None:
            face_img = normalized_face(gray, face_box)
            captured += save_face_samples(person_dir, face_img, 1)
            print(f"Captured {captured}/{samples}")

    cap.release()
    cv2.destroyAllWindows()

    if captured == 0:
        raise AppError("No samples captured. Nothing to train.")

    # Save metadata
    save_person_metadata(name, occupation, age, identity_number)
    train_model()


def load_model_and_labels():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise AppError("No trained model found. Run register mode first.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))

    with LABELS_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    id_to_label = {int(k): v for k, v in raw["id_to_label"].items()}

    return recognizer, id_to_label


def recognize_live(camera_index: int = 0, confidence_threshold: float = 70.0) -> None:
    recognizer, id_to_label = load_model_and_labels()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise AppError("Could not open webcam.")

    print("Recognition mode")
    print("Press Q to exit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

        for x, y, w, h in faces:
            face_img = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
            label_id, confidence = recognizer.predict(face_img)

            if confidence <= confidence_threshold and label_id in id_to_label:
                name = id_to_label[label_id]
                color = (40, 220, 40)
                text = f"{name} ({confidence:.1f})"
                
                # Get metadata
                metadata = get_person_metadata(name)
                occupation = metadata.get("occupation", "N/A")
                age = metadata.get("age", "N/A")
                id_num = metadata.get("identity_number", "N/A")
                
                # Speak a role-based greeting only once per session
                if name not in GREETED:
                    occ = (occupation or "").lower()
                    # Student greeting
                    if "student" in occ:
                        greeting = (
                            f"Hello {name}, how are your studies going? "
                            f"Feel free to ask me about anything related to your academics."
                        )
                    # Professor greeting
                    elif "prof" in occ or "professor" in occ:
                        greeting = (
                            f"Hello Professor {name}, "
                            f"how can I assist you with student academic records or other academic-related information?"
                        )
                    # Teacher greeting
                    elif "teacher" in occ:
                        greeting = (
                            f"Hello Sir/Ma'am {name}, "
                            f"how can I assist you with student academic records or other academic-related information?"
                        )
                    # Default greeting
                    else:
                        greeting = f"Hello {name}, Have a Good day"

                    speak(greeting)
                    GREETED.add(name)
            else:
                color = (0, 0, 255)
                text = f"Unknown ({confidence:.1f})"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        cv2.imshow("Face Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Simple face recognition app using OpenCV LBPH with metadata.")
    parser.add_argument("--mode", choices=["register", "recognize", "train", "view-profiles"], required=True)
    parser.add_argument("--name", type=str, default="", help="Person name for register mode.")
    parser.add_argument("--samples", type=int, default=25, help="Samples to capture in register mode.")
    parser.add_argument("--image", type=str, default="", help="Optional image path for image-only registration.")
    parser.add_argument("--image-name", type=str, default="", help="Image filename inside the public folder (no path needed).")
    parser.add_argument("--occupation", type=str, default="", help="Occupation for registration metadata.")
    parser.add_argument("--age", type=str, default="", help="Age for registration metadata.")
    parser.add_argument(
        "--identity-number",
        dest="identity_number",
        type=str,
        default="",
        help="Identity number for registration metadata.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=70.0,
        help="Lower means stricter recognition. Typical range: 50-90.",
    )
    return parser.parse_args()


def main() -> None:
    ensure_dirs()
    args = parse_args()

    if args.mode == "register":
        if not args.name.strip():
            raise AppError("--name is required in register mode.")
        register_person(
            args.name.strip(),
            samples=args.samples,
            camera_index=args.camera,
            image_path=args.image,
            occupation=args.occupation,
            age=args.age,
            identity_number=args.identity_number,
            image_name=args.image_name,
        )
    elif args.mode == "train":
        train_model()
    elif args.mode == "view-profiles":
        view_all_profiles()
    else:
        recognize_live(camera_index=args.camera, confidence_threshold=args.threshold)


if __name__ == "__main__":
    try:
        main()
    except AppError as exc:
        print(f"Error: {exc}")
