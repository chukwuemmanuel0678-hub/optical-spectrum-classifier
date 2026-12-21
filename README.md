# Optical Spectrum Classifier for Material Identification

A machine-learning study of whether measured infrared spectra can distinguish three types of biological chemical samples: chicken, pork and turkey. The project uses real ATR-FTIR data and compares full-spectrum classification with principal component analysis (PCA), rather than assuming dimensionality reduction will automatically improve accuracy.

The motivation is material identification from optical measurements. A spectrometer records intensity at many wavelengths or wavenumbers, producing a fingerprint that can contain more information than an ordinary image or a single measurement.

## Dataset

The project uses `MIRFreshMeats.csv`, an academic dataset of mid-infrared spectra collected using attenuated total reflectance Fourier-transform infrared spectroscopy (ATR-FTIR).

| Attribute | Value |
|---|---:|
| Physical specimens | 60 |
| Individual scans | 120 |
| Scans per specimen | 2 |
| Spectral features per scan | 448 |
| Material classes | 3 |
| Approximate wavelength range | 5.35–9.95 µm |

There are 20 physical specimens for each of the three classes. The original column headers also include supplier, sample number and acquisition run. These fields are used to track observations and design the evaluation, not as inputs to the classifier.

![Individual measured development spectra and class-average spectra with standard deviation bands.](assets/measured_spectral_fingerprints.png)

*Figure 1. Real measured ATR-FTIR spectra. The left panel shows individual development scans; the right compares the mean spectral fingerprint and variability within each material class.*

The source data use wavenumber in cm⁻¹. The numerical intensity scale is retained as supplied rather than being relabelled as a calibrated absolute absorbance measurement.

## Methodology

### 1. Data preparation and leakage prevention

Each physical sample has two acquisition runs. A random split of measurement rows could place one scan in training and its paired scan in testing, resulting in an unrealistically easy classification problem.

The notebook instead splits **physical specimens** into 45 development specimens (90 scans) and 15 held-out specimens (30 scans). Four-fold stratified cross-validation is also performed at specimen level, so repeated scans always remain together.

### 2. Spectral analysis and PCA

The development spectra are examined for within-class variability, repeat-scan similarity, and the effect of standard normal variate (SNV) normalization. PCA reduces the 448-dimensional spectral measurements into a smaller set of component scores. The first three components explain approximately 95.13% of variance in the SNV-transformed development spectra.

PCA, scaling and model fitting are performed within the relevant development folds. The held-out data are not used to fit PCA or select model settings.

### 3. Model comparison

Four pipelines are assessed with cross-validation macro F1:

- Majority-class baseline.
- Full-spectrum Support Vector Machine (SVM).
- SNV, PCA and SVM.
- SNV, PCA and Random Forest.

The number of principal components and classifier parameters are varied during development. The best development model is then assessed on the held-out scans and on the average spectra of each physical holdout specimen.

## Results

The results below are taken from the executed notebook.

| Model | Development CV macro F1 | Scan accuracy | Specimen accuracy |
|---|---:|---:|---:|
| Majority baseline | 0.149 | 33.3% | 33.3% |
| Full-spectrum SVM | **1.000** | **93.3%** | **100%** |
| PCA + SVM | 0.990 | **93.3%** | 93.3% |
| PCA + Random Forest | 0.979 | 83.3% | 86.7% |

![Confusion matrices for single-scan predictions and mean-spectrum predictions from the held-out physical samples.](assets/held_out_confusion_matrices.png)

*Figure 2. Held-out confusion matrices for the full-spectrum SVM, selected on development cross-validation. There are 30 separate scans in the left panel and 15 physical specimens in the right panel.*

The full-spectrum SVM performed best on development cross-validation and classified all 15 averaged holdout specimens correctly, although it misclassified two of the 30 individual scans. The two replicate predictions agreed for 13 of the 15 specimens. PCA retained most of the development-set variance and produced competitive performance, but did not improve the selected full-spectrum model in this experiment.

### Robustness and supplier effects

The apparent 100% accuracy warrants care. The test covers only 15 specimens; every incorrect prediction would reduce the specimen-level accuracy by approximately 6.7 percentage points.

The notebook investigates changes to measurement conditions by adding synthetic noise, scaling and offset, baseline slope and a three-channel shift to the held-out spectra. All five perturbed conditions reduced the selected model's accuracy to **33.3%**, compared with 100% on clean averaged spectra. This exposes substantial sensitivity to changes in the input distribution and suggests that more robust spectral preprocessing deserves further investigation.

Supplier information also reveals a confound: all turkey specimens originate from a single supplier. A separate exploratory experiment trained on chicken and pork from suppliers A–C and tested on supplier D, correctly classifying all 10 held-out specimens. This binary result cannot establish generalization to new turkey suppliers or other materials.

## Run the notebook

The project runs on a CPU using commonly available Python packages. The executed notebook contains all 11 figures and its numerical outputs.

**Google Colab:** Upload [Optical_Spectrum_Classifier.ipynb](Optical_Spectrum_Classifier.ipynb), then select **Runtime → Run all**. The notebook downloads the attributed source CSV if it is not available locally.

**Local Jupyter:**

```bash
python -m pip install jupyter numpy pandas matplotlib seaborn scipy scikit-learn joblib
jupyter notebook Optical_Spectrum_Classifier.ipynb
```

Run the cells in order. The resulting model expects 448 finite intensity values corresponding to the original spectral coordinate grid. The notebook demonstrates prediction of an unseen specimen and saves the selected pipeline with its wavenumber array.

## Project files

| File | Description |
|---|---|
| `Optical_Spectrum_Classifier.ipynb` | Data audit, EDA, PCA, model selection and evaluation |
| `data/MIRFreshMeats.csv` | Original, attributed spectroscopy dataset |
| `assets/measured_spectral_fingerprints.png` | Development-set spectra |
| `assets/held_out_confusion_matrices.png` | Final evaluation figure |
| `cross_validation_results.csv` | Development model comparison |
| `held_out_results.csv` | Scan- and specimen-level test metrics |
| `specimen_predictions.csv` | Predictions for held-out physical specimens |
| `measurement_stress_test.csv` | Perturbation sensitivity results |
| `optical_spectrum_model.joblib` | Selected fitted pipeline and spectral grid |

## Limitations and further work

The classifier distinguishes the three known classes only. It is not a general-purpose material identifier, cannot reliably identify mixtures or unknown substances and has not been validated on a separate instrument, laboratory or acquisition campaign.

Further work should prioritise broader supplier coverage, careful instrument calibration, independent experimental validation, and baseline correction or augmentation designed to improve performance under measurement drift. Such tests would be more meaningful than simply adding additional complex models to this small dataset.

## Dataset attribution and references

- Shu, H., Tang, H., Zhang, H. and Zheng, W. (2019). *Data for: Spectra Data Classification with Kernel Extreme Learning*. Mendeley Data, V1. [DOI](https://doi.org/10.17632/frrv2yd9rg.1). The measured data are available for academic, non-commercial use under **CC BY-NC 3.0**. [Public dataset repository](https://github.com/zwbben/SpectroscopyData).
- Al-Jowder, O., Kemsley, E. K. and Wilson, R. H. (1997). *Mid-infrared spectroscopy and authenticity problems in selected meats: a feasibility study*. Food Chemistry, 59, 195–201.
- Scikit-learn. [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).

The notebook is an original analysis of the cited measurements. Its model comparisons, metrics and plots are generated by the included code.
