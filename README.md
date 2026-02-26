# Melodic Signal Processing & Stacked Ensemble Classification

An end-to-end machine learning pipeline to classify humming and whistling audio samples using signal processing and stacked ensemble methods.

---

## Project Overview

This project addresses the challenge of automated song recognition from raw 10-second humming and whistling audio samples. Unlike traditional song recognition systems, this task relies purely on melodic and timbral features without the presence of lyrics or instrumental backing.

The objective was to build a robust classifier capable of identifying one of **8 target songs** from a dataset of **800 audio clips**, later augmented to **2,044 samples** to improve generalization.

---

## Tech Stack

**Language**
- Python  

**Signal Processing**
- Librosa  
- Noisereduce  

**Machine Learning**
- Scikit-learn (Logistic Regression, Random Forest, Support Vector Machines)

**Data Handling**
- NumPy  
- Pandas  

**Visualization**
- Matplotlib  
- Seaborn  

---

## Methodology & Pipeline

### 1. Data Preprocessing & Augmentation

Raw audio underwent a structured cleaning pipeline to ensure feature consistency across varying recording environments:

- **Segmentation:** Split variable-length recordings into uniform 10-second segments, increasing dataset size from 800 to 2,044 samples.
- **Noise Reduction:** Applied `noisereduce` to eliminate approximately 80% of background white noise while preserving the dominant signal.
- **Normalization:** Standardized volume using an RMSE-based approach (target RMSE = 0.1) and enforced [-1, 1] amplitude scaling to prevent volume-based bias.
- **Padding:** Used NumPy reflection padding for short segments (<5 seconds) to maintain waveform continuity during feature extraction.

---

### 2. Feature Engineering

Raw waveforms were transformed into a **111-dimensional feature vector** capturing holistic audio characteristics:

**Timbral Features (80 features)**
- 20 MFCCs  
- 20 Delta coefficients (melodic movement)  
- Mean and standard deviation for each coefficient  

**Harmonic Features (24 features)**
- 12 Chroma bins (one per pitch class)  
- Statistical summaries per bin  

**Rhythmic Features (4 features)**
- Global tempo  
- Mean tempo  
- Tempo variance  
- Tempo standard deviation  

**Pitch Features (3 features)**
- Average pitch  
- Pitch variability (standard deviation)  
- Voiced fraction (percentage of frames with definite pitch)  

---

### 3. Model Architecture

A **Stacked Ensemble Approach** was implemented to maximize classification accuracy across different audio types (Humming vs. Whistling).

**Base Models**
- Three distinct SVC configurations:
  - Combined dataset model  
  - Humming-only model  
  - Whistling-only model  

**Hyperparameter Tuning**
- Grid Search Cross-Validation to optimize:
  - C  
  - Gamma  
  - Kernel type  

**Meta-Model**
- Logistic Regression meta-classifier  
- Learned optimal weights over base model probability outputs  
- Enabled adaptive trust weighting depending on input type  

---

## Performance & Key Findings

**Ensemble Advantage**
- Stacking outperformed single-model baselines.
- Combined strengths of specialized models while reducing individual weaknesses.

**Evaluation Strategy**
- Stratified 80/20 train-test split to ensure balanced class representation.

**Observed Challenge**
- "New York" was frequently misclassified as "Friend," suggesting similar melodic structures and the need for more discriminative feature engineering.

---

## Future Improvements

**Deep Learning**
- Implement CNNs for automatic timbre and harmonic feature extraction.
- Explore Transformer architectures for temporal melodic modeling.

**Speaker Normalization**
- Introduce pitch-shifting normalization to reduce user-specific bias.

**Enhanced Feature Set**
- Incorporate spectral centroid, roll-off, and flatness for improved texture differentiation.