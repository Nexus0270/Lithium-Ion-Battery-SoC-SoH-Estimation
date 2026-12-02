# Lithium-Ion Battery SoC and SoH Estimation

A comparative study of **deep learning and physics-informed machine learning** for estimating the State of Charge (SoC) and State of Health (SoH) of lithium-ion batteries. The study compares data-driven Multilayer Perceptrons (MLP/ANN) and Gated Recurrent Units (GRU) with Physics-Informed Neural Networks (PINN). The project evaluates prediction accuracy, validation performance and computational cost for battery management system (BMS) applications using Python and PyTorch.

Developed for **EFB4063 – Artificial Intelligence and Applications, September 2026**, at Universiti Teknologi PETRONAS (UTP).

<p align="center">
  <img src="results/figures/fig_rmse_bar.png" alt="Final test RMSE comparison for SoC and SoH estimation" width="850">
</p>

| Best SoC test RMSE | Best SoH test RMSE | Dataset size |
| :---: | :---: | :---: |
| **2.77% (MLP)** | **0.75% (GRU)** | **30,000 samples** |

[**View the notebook**](AI_Project.ipynb) · [**Full project report**](docs/AI_Project_G6.pdf)

## Project Specifications

| Parameter | Specification |
| --- | --- |
| Battery model | LG M50, Chen2020 parameter set |
| Dataset type | Simulated electrochemical battery data |
| Assigned operating condition | 25 °C, labelled 0.5C |
| Operating cycle | Discharge → Rest → CC-CV charge → Rest |
| Total samples | 30,000 |
| Sampling interval | 1.2 s |
| Input features | 7 for SoC, 9 for SoH |
| Learning approaches | Deep learning and physics-informed machine learning |
| Models | PINN, MLP/ANN and GRU (six estimators in total) |
| Validation | Three-round walk-forward validation |
| Final training / test split | 80% / 20%, chronological |
| Training configuration | Adam, 60 epochs, learning rate 0.001, batch size 256 |
| Software | Python, PyTorch, NumPy, pandas, scikit-learn, Matplotlib |
| Execution environment | Google Colab (GPU) |

## Dataset

The dataset represents approximately ten hours of simulated lithium-ion battery operation under a single discharge–rest–charge–rest cycle. SoC describes the remaining charge relative to usable capacity, while SoH describes the remaining capacity relative to the battery's original capacity.

The models use current, terminal voltage, surface temperature and four engineered features: changes in voltage and current, and 10-sample rolling means of voltage and voltage change. Elapsed time and discharge capacity are additionally used for SoH estimation.

<p align="center">
  <img src="results/figures/fig_dataset_overview.png" alt="Battery current, voltage, SoC and SoH across five chronological data blocks" width="700">
</p>

[View the dataset](data/Chen2020_0.5C_298.15_Full_CCCV.csv)

**Dataset note:** The supplied file is labelled 0.5C, but its initial discharge current is 1.25 A. Relative to the 5 Ah nominal capacity used in the PINN constraint, this corresponds to 0.25C. The original dataset label is retained; the reason for this discrepancy has not been established.

## How It Works

### Model Architectures

MLP and GRU use data-driven deep learning to learn relationships from battery measurements, while the PINN applies physics-informed machine learning by incorporating battery physics into the neural network training objective.

| Model | Description |
| --- | --- |
| MLP / ANN | A feed-forward neural network that estimates battery states from the input features at a single time step. |
| GRU | A recurrent neural network that processes a window of previous measurements to capture time-dependent battery behaviour. |
| PINN | A feed-forward neural network trained with an additional physics-based loss to encourage physically consistent predictions. |

The PINN combines prediction error and a physical constraint during training:

$$
L_{\text{total}} = L_{\text{data}} + \lambda L_{\text{physics}}
$$

For SoC, the physics term uses Coulomb counting, relating the rate of change of charge to battery current and nominal capacity. For SoH, it penalises increases in predicted battery health during training. The weight $\lambda$ controls the contribution of the physics term. These are soft training constraints, not guarantees of physically consistent test predictions.

### Data Preprocessing and Training

The data are sorted chronologically, checked for missing values and duplicates, and used to construct features from current and past measurements only. Discharge capacity is excluded from the SoC inputs because it can almost directly reconstruct the target; elapsed time is also excluded from SoC estimation. Min–Max scaling is fitted only on each training partition.

```mermaid
flowchart TD
    A[Battery dataset] --> B[Data cleaning and leakage checks]
    B --> C[Feature engineering and chronological splitting]
    C --> D[Separate SoC and SoH pipelines]
    D --> E[PINN, MLP and GRU]
    E --> F[Walk-forward validation and hyperparameter selection]
    F --> G[Final training on blocks A-D]
    G --> H[Evaluation on unseen block E]
    H --> I[Accuracy, residuals and computing time]
```

### Walk-Forward Validation

The dataset is divided into five consecutive blocks of 6,000 samples. Three expanding-window validation rounds are used to select the best hyperparameters for each model and target, while the final block remains separate for testing.

| Stage | Training blocks | Validation / test block |
| --- | --- | --- |
| Round 1 | A | B |
| Round 2 | A–B | C |
| Round 3 | A–C | D |
| Final evaluation | A–D | E (test) |

Three candidate settings per architecture and target are evaluated in each round (54 tuning runs total). The settings with the lowest mean validation RMSE are retrained on blocks A–D and evaluated on block E.

## Testing and Results

### Final Test Accuracy

The models are evaluated using mean absolute error (MAE) and root mean square error (RMSE). All models are scored on the same test samples for each target after accounting for GRU window lengths. The persistence baseline predicts the last training target value throughout the test period.

| Model | SoC MAE | SoC RMSE | SoH MAE | SoH RMSE |
| --- | ---: | ---: | ---: | ---: |
| PINN | 2.53% | 3.07% | 5.83% | 6.89% |
| MLP / ANN | **2.16%** | **2.77%** | 2.85% | 3.20% |
| GRU | 4.11% | 4.78% | **0.63%** | **0.75%** |
| Persistence baseline | 14.99% | 15.93% | 1.58% | 1.81% |

Errors are expressed as percentages of the normalised 0–1 target scale (percentage points), not relative percentage errors. Lower values indicate better performance.

- **SoC:** MLP achieved the lowest final test error, while PINN achieved the lowest mean walk-forward validation RMSE (3.97%, compared with 13.35% for MLP).
- **SoH:** GRU achieved the lowest test and mean validation errors and was the only model to outperform the persistence baseline on the final SoH test segment.
- All six estimators completed training in approximately 9.6–13.3 seconds each in the recorded Colab GPU run, excluding hyperparameter tuning.

[Final test metrics](results/tables/final_test_table.csv) · [Validation results](results/tables/robustness_table.csv)

### Prediction Tracking

The following plots compare the predicted battery states against the simulated reference values on the unseen test segment.

| SoC estimation | SoH estimation |
| :---: | :---: |
| <img src="results/figures/fig_tracking_SoC.png" alt="SoC reference and predicted values" width="450"> | <img src="results/figures/fig_tracking_SoH.png" alt="SoH reference and predicted values" width="450"> |

MLP and PINN track SoC more closely overall than GRU on the test segment. For SoH, GRU better follows the declining health trend, while MLP and PINN overestimate health near the end of charging.

### Residual Analysis

Residuals are calculated as predicted minus reference values, revealing underestimation, overestimation and changes in prediction error over time.

| SoC residuals | SoH residuals |
| :---: | :---: |
| <img src="results/figures/fig_residual_SoC.png" alt="SoC prediction residuals" width="450"> | <img src="results/figures/fig_residual_SoH.png" alt="SoH prediction residuals" width="450"> |

The GRU achieved the lowest absolute mean SoH bias (approximately +0.30 percentage points).

[Residual statistics](results/tables/residual_table.csv)

### Limitations

The results are based on one simulated operating cycle, one assigned condition and one random seed. The strong relationship between elapsed time and SoH may allow the models to learn a time trend rather than transferable ageing behaviour. The PINN's soft SoH constraint does not guarantee non-increasing predictions on unseen data. Further evaluation across multiple cycles, temperatures, C-rates and random seeds is required before considering real-world BMS deployment.

## Running the Project

### 1. Open the Notebook

Download [AI_Project.ipynb](AI_Project.ipynb) and the [battery dataset](data/Chen2020_0.5C_298.15_Full_CCCV.csv). Upload the notebook to [Google Colab](https://colab.research.google.com/).

### 2. Configure the Runtime

Select **Runtime → Change runtime type → GPU**. The notebook uses CUDA when available and otherwise falls back to CPU. The required Python libraries are listed in [requirements.txt](requirements.txt); install any missing packages if needed.

### 3. Run the Notebook

1. Select **Runtime → Run all**.
2. When prompted by the first code cell, upload `Chen2020_0.5C_298.15_Full_CCCV.csv`.
3. The notebook preprocesses the dataset, performs validation and hyperparameter selection, trains the six final models, and generates comparison figures and tables.
4. The final cell exports and downloads `group6_results.zip`. Extract the PNG figures and CSV tables into `results/figures/` and `results/tables/` respectively if updating the repository.

The notebook is designed for Google Colab. Local execution requires replacing the Colab-specific file upload/download operations with local file paths. Results and execution times may vary with the runtime environment.

## Project Files

| File / directory | Description |
| --- | --- |
| [AI_Project.ipynb](AI_Project.ipynb) | Complete preprocessing, model training and evaluation notebook |
| [requirements.txt](requirements.txt) | Python dependencies |
| [data/](data/) | Original simulated battery dataset |
| [docs/AI_Project_G6.pdf](docs/AI_Project_G6.pdf) | Full technical report, methodology and results |
| [results/figures/](results/figures/) | Dataset, prediction tracking, residual and RMSE plots |
| [results/tables/](results/tables/) | Hyperparameter validation, test accuracy and residual statistics |

## Contributors

| Team member | Main contribution |
| --- | --- |
| Syarifuddin bin Alan Taslim | SoC methodology and visualisation |
| Muhammad Hakeem bin Muhamad Ramizal | SoH methodology and visualisation |
| Muhammad Azri bin Ibrahim | Literature review and data preprocessing |
| Muhammad Hilmi bin Jamalodin | Results and discussion |

Group 6 – Artificial Intelligence and Applications, September 2026. All members contributed to reviewing the complete project.

## References

- C.-H. Chen et al., *Development of Experimental Techniques for Parameterization of Multi-scale Lithium-ion Battery Models*, Journal of The Electrochemical Society, 2020 – battery parameter set.
- M. Raissi, P. Perdikaris and G. E. Karniadakis, *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations*, Journal of Computational Physics, 2019 – physics-informed learning.
- K. Cho et al., *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*, EMNLP, 2014 – GRU architecture.
- Additional references and dataset attribution are listed in the [full project report](docs/AI_Project_G6.pdf). The supplied CSV is simulated course data; its redistribution terms have not been verified.
