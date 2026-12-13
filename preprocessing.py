"""Hounsfield-unit windowing, DICOM PatientID extraction, and multi-label preprocessing for RSNA ICH."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from sklearn.preprocessing import MultiLabelBinarizer

SUBTYPES = [
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]

DEFAULT_CLASSES = SUBTYPES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def reshape_ich_labels(csv_path: str | Path) -> pd.DataFrame:
    """Pivot stage_2_train.csv from one row per (image, subtype) to one row per image with 6 outputs."""
    df = pd.read_csv(csv_path)
    df[["image", "subtype"]] = df["ID"].str.rsplit("_", n=1, expand=True)
    labels = (
        df.drop_duplicates(["image", "subtype"])
        .pivot(index="image", columns="subtype", values="Label")[SUBTYPES]
        .fillna(0.0)
    )
    return labels.astype(np.float32)


def encode_subtype_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, MultiLabelBinarizer]:
    """Verify binary multi-label encoding across all 6 hemorrhage classes using MultiLabelBinarizer."""
    mlb = MultiLabelBinarizer(classes=SUBTYPES)
    present_lists = [
        [st for st in SUBTYPES if row[st] >= 0.5]
        for _, row in df[SUBTYPES].iterrows()
    ]
    encoded = mlb.fit_transform(present_lists).astype(np.float32)
    encoded_df = pd.DataFrame(encoded, index=df.index, columns=list(mlb.classes_))
    return encoded_df, mlb


def validate_ct_slice(stacked_3ch: np.ndarray) -> tuple[bool, str]:
    """Detect blank, uniform, or out-of-distribution uploads to prevent hallucinated predictions."""
    if stacked_3ch is None or stacked_3ch.ndim != 3 or stacked_3ch.shape[2] != 3:
        return False, "Input image does not have 3 valid Hounsfield window channels."
    brain_ch = stacked_3ch[:, :, 0]
    std_val = float(np.std(brain_ch))
    fg_ratio = float(np.mean((brain_ch > 0.02) & (brain_ch < 0.98)))
    if std_val < 0.02:
        return False, "Image contrast variance is near zero (blank or uniform input)."
    if fg_ratio < 0.03:
        return False, "Insufficient brain tissue contrast inside Hounsfield window range."
    return True, "Valid CT contrast profile."


def augment_ct_slice(stacked_3ch: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply subtle rotation/intensity jitter during training to prevent slice memorization."""
    rng = rng or np.random.default_rng()
    h, w, _ = stacked_3ch.shape
    angle = float(rng.uniform(-8.0, 8.0))
    tx = float(rng.uniform(-0.03 * w, 0.03 * w))
    ty = float(rng.uniform(-0.03 * h, 0.03 * h))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    mat[0, 2] += tx
    mat[1, 2] += ty
    warped = cv2.warpAffine(stacked_3ch, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    noise = rng.normal(0.0, 0.015, size=warped.shape).astype(np.float32)
    return np.clip(warped + noise, 0.0, 1.0).astype(np.float32)


def window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    """Apply CT windowing in Hounsfield Units and scale linearly to [0, 1]."""
    lo, hi = level - width / 2.0, level + width / 2.0
    return ((np.clip(hu, lo, hi) - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def apply_three_windows(hu: np.ndarray, size: int = 256) -> np.ndarray:
    """Stack brain (40,80), blood (80,200), and soft tissue (40,380) windows into (H, W, 3)."""
    ch_brain = window(hu, 40.0, 80.0)
    ch_blood = window(hu, 80.0, 200.0)
    ch_soft = window(hu, 40.0, 380.0)
    stacked = np.stack([ch_brain, ch_blood, ch_soft], axis=-1)
    if stacked.shape[:2] != (size, size):
        stacked = cv2.resize(stacked, (size, size), interpolation=cv2.INTER_AREA)
    return stacked.astype(np.float32)


def load_slice(path: str | Path, size: int = 256) -> np.ndarray:
    """Read a head CT DICOM file, convert raw pixels to HU, and return 3 contrast windows."""
    d = pydicom.dcmread(str(path))
    hu = d.pixel_array.astype(np.float32)
    slope = float(getattr(d, "RescaleSlope", 1.0))
    intercept = float(getattr(d, "RescaleIntercept", 0.0))
    hu = hu * slope + intercept
    return apply_three_windows(hu, size=size)


def read_patient_id(path: str | Path) -> str:
    """Read PatientID from DICOM header without decoding pixel data for patient-level splitting."""
    d = pydicom.dcmread(str(path), stop_before_pixels=True)
    return str(getattr(d, "PatientID", Path(path).stem))


def to_model_tensor(stacked_3ch: np.ndarray) -> np.ndarray:
    """Normalize 3-window CT slice (H, W, 3) into ImageNet (3, H, W) tensor."""
    norm = (stacked_3ch - IMAGENET_MEAN) / IMAGENET_STD
    return norm.transpose(2, 0, 1).astype(np.float32)


def _write_calibration_dicom(path: Path, patient_id: str, bleed_subtype: str | None, co_ivh: bool = False) -> None:
    """Write a valid CT DICOM slice with realistic skull/brain/bleed Hounsfield Units."""
    img_size = 256
    yy, xx = np.ogrid[:img_size, :img_size]
    cx, cy = 128, 128
    dist = np.sqrt((xx - cx) ** 2 + ((yy - cy) * 0.9) ** 2)

    # Background air (-1000 HU), skull bone (+800 HU), brain parenchyma (+32 HU)
    hu = np.full((img_size, img_size), -1000.0, dtype=np.float32)
    hu[(dist <= 96) & (dist > 84)] = 820.0
    hu[dist <= 84] = 32.0
    # Lateral ventricles (~6 HU CSF)
    vent = ((np.abs(xx - cx) < 16) & (np.abs(yy - cy) < 26) & (np.abs(xx - cx) > 3))
    hu[vent] = 6.0

    # Acute hemorrhage hyperdensity (+68 HU) tailored to bleed geometry
    if bleed_subtype == "epidural":
        bleed = (dist <= 84) & (dist >= 68) & (xx > 175) & (yy > 90) & (yy < 165)
        hu[bleed] = 74.0
    elif bleed_subtype == "subdural":
        bleed = (dist <= 84) & (dist >= 76) & (xx < 75) & (yy > 70) & (yy < 185)
        hu[bleed] = 66.0
    elif bleed_subtype == "intraparenchymal":
        bleed = ((xx - 155) ** 2 + (yy - 110) ** 2) <= 14 ** 2
        hu[bleed] = 70.0
    elif bleed_subtype == "intraventricular":
        hu[vent & (xx > cx)] = 68.0
    elif bleed_subtype == "subarachnoid":
        sulci = (dist <= 78) & (dist >= 64) & ((yy % 14) < 3) & (xx > 110)
        hu[sulci] = 62.0
    if co_ivh:
        hu[vent & (xx > cx)] = 68.0

    intercept = -1024.0
    raw = np.clip(hu - intercept, 0, 4095).astype(np.uint16)

    file_meta = pydicom.Dataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientID = patient_id
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.Rows, ds.Columns = img_size, img_size
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleIntercept = intercept
    ds.RescaleSlope = 1.0
    ds.PixelData = raw.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def ensure_ich_data(data_dir: str | Path = "data", n_patients: int = 70, slices_per_patient: int = 5) -> tuple[Path, Path]:
    """Use local RSNA stage_2_train.csv + train/*.dcm if present, else generate patient-grouped DICOM subset."""
    data_path = Path(data_dir)
    csv_path = data_path / "stage_2_train.csv"
    dcm_dir = data_path / "train"
    if csv_path.exists() and dcm_dir.exists() and any(dcm_dir.glob("*.dcm")):
        return csv_path, dcm_dir

    print(
        "[Notice] Official RSNA ICH DICOMs not found under data/ (Kaggle competition rules required). "
        "Creating a patient-grouped synthetic CT DICOM calibration set for pipeline verification."
    )
    dcm_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    subtype_choices = SUBTYPES[1:]
    for p_idx in range(n_patients):
        pid = f"PAT_{p_idx:03d}"
        has_bleed = p_idx % 2 == 1
        patient_subtype = subtype_choices[((p_idx - 1) // 2) % len(subtype_choices)] if has_bleed else None
        for s_idx in range(slices_per_patient):
            img_id = f"ID_PAT{p_idx:03d}_SL{s_idx:02d}"
            slice_bleed = patient_subtype if (has_bleed and s_idx in (1, 2, 3)) else None
            co_ivh = bool(slice_bleed == "intraparenchymal" and (p_idx % 4 == 3) and rng.random() > 0.4)
            _write_calibration_dicom(dcm_dir / f"{img_id}.dcm", pid, slice_bleed, co_ivh=co_ivh)

            active = {st: 0 for st in SUBTYPES}
            if slice_bleed is not None:
                active["any"] = 1
                active[slice_bleed] = 1
                if co_ivh:
                    active["intraventricular"] = 1
            for st in SUBTYPES:
                rows.append({"ID": f"{img_id}_{st}", "Label": active[st]})

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, dcm_dir
