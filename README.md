# Brain Bleed Detection on CT

## About Dataset

The **RSNA Intracranial Hemorrhage Detection** dataset provides more than **25,000 head CT exams** from four research institutions, annotated by over 60 volunteer expert radiologists. Each slice is stored as a medical DICOM file labeled across six binary targets: whether **any** hemorrhage is present plus five distinct bleed subtypes.

Because raw CT pixel intensities vary by scanner calibration and subtle hemorrhages appear faint under a single viewing range, converting pixels into **Hounsfield units (HU)** and stacking three contrast windows (brain, blood, and soft tissue) gives a pretrained 2D CNN clear radiological contrast. Splitting strictly by **PatientID** ensures slices from the same exam never leak between training and validation.

## Dataset Features

- **ID:** Composite slice and subtype identifier formatted as `<ImageID>_<subtype>`.
- **Label:** Binary target (`0` or `1`) indicating whether that subtype appears on the slice.
- **any:** Overall presence of any intracranial bleed on the slice.
- **epidural, intraparenchymal, intraventricular, subarachnoid, subdural:** Five multi-label intracranial hemorrhage subtypes.

## Potential Applications

- Emergency Head CT Triage Support
- Multi-Label Medical Image Classification with PyTorch
- Hounsfield Unit Calibration & Three-Window Radiology Stacking
- Patient-Grouped Validation (`GroupShuffleSplit`) to Prevent Data Leakage
- Interactive Clinical Slice Screening UI with Streamlit

## Learning Objectives

- Reshape long `(image, subtype)` label tables without duplicates into a 6-column multi-label matrix.
- Convert raw DICOM pixels into standardized Hounsfield units using `RescaleSlope` and `RescaleIntercept`.
- Stack brain `(40, 80)`, blood `(80, 200)`, and soft tissue `(40, 380)` windows into a 3-channel input.
- Partition slices by DICOM `PatientID` so neighboring CT slices never cross train/validation splits.
- Train a pretrained `ResNet-50` model with six sigmoid outputs and `BCEWithLogitsLoss`.
- Evaluate Log Loss and ROC-AUC individually for `any` and every hemorrhage subtype.

## Dataset Characteristics

- Exam Scope: **25,000+** head CT exams (DICOM slices)
- Task Type: Multi-Label Classification (6 sigmoid outputs)
- Model: Pretrained `ResNet-50` (3-window input -> 6 logits)
- Evaluation Metrics: Per-subtype Log Loss and ROC-AUC
- Domain: Neuroradiology & Emergency Medical Imaging

This project demonstrates end-to-end patient-safe CT DICOM windowing, multi-label neural network training, and clinician-friendly inference without exposing licensed medical scans on GitHub.

## Live App

- https://brainbleeddetectionct-iqtk8cd5cozwdpazuyhb3p.streamlit.app
