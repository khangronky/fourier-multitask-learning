# Deep Learning Project 2 — Assignment Specification

## 1) Overview

You are provided with a custom dataset of **30,000 labelled pattern images**. Each image has a class label from nine categories and three numerical transformation parameters: **Parameter 1, Parameter 2, and Parameter 3**.

Your task is to design, train, evaluate, and justify a deep learning solution using **Keras with the TensorFlow backend** to predict both the pattern class and the three parameters. Your solution must be submitted as a **single Keras model that predicts all four targets**. You may use shared layers, task-specific branches, or a combination of both.

The dataset may contain irrelevant or incorrectly labelled images. Furthermore, the parameters may differ in how reliably they can be predicted from the available image information. You should compare your predictions against simple baselines and investigate whether the prediction error for **Parameter 2 depends on the value of Parameter 3**.

No prior knowledge of the physical process used to generate the images is required. The emphasis is on systematic experimentation, justified modelling decisions, and critical interpretation of results, including limitations.

This is an **individual assessment**. You must submit a trained model, a reduced notebook, and a report. Your work will be assessed according to the rubric provided on Canvas.

**Due date:** 11:59 PM, Sunday, 17 January 2027 (Vietnam time).

## 2) Files You Will Receive

- **`project2_instructions.md`** and **`project2_instructions.txt`**: these assignment instructions in Markdown and plain-text formats. Both contain the same content.
- **`project2_student_dataset.npz`**: the labelled dataset, containing the following fields:

| Field | Shape | Description |
|---|---|---|
| `images` | `(30000, 48, 48)` | Single-channel images, dtype `float32`, with values in `[0, 1]`. |
| `labels` | `(30000,)` | Class labels from `{a, b, c, d, e, f, g, h, k}`. |
| `parameter_1` | `(30000,)` | Continuous values in `[−π/6, π/6]`. |
| `parameter_2` | `(30000,)` | Integer values from 1 to 28, inclusive. |
| `parameter_3` | `(30000,)` | Continuous values in `[1, 1.15]`. |

Entries at the same index across all fields correspond to the **same sample**. Predict the parameters on their supplied numerical scales; their physical interpretation is not required.

There is **no predefined training/validation split**. You must create and document your own split(s), using validation data to guide model selection. Use the same sample split for all four prediction targets.

Your submitted model will be evaluated on a separate, private **`project2_instructor_dataset.npz`** file with the same fields, image dimensions, data types, and target ranges. The number of samples may differ.

## 3) Submission Guidelines

Submit the following three files, replacing `<student_id>` with your student ID, for example, `s1234567`.

### A. Trained Model — `<student_id>_project2_model.keras`

Submit your final trained model as a **single `.keras` file that predicts all four targets**. It must load successfully using Cell 2 of your reduced notebook.

Include any learned preprocessing parameters within the saved model so that prediction does not require additional files or access to the training data.

### B. Reduced Notebook — `<student_id>_project2_reduced_notebook.ipynb`

The reduced notebook must contain **exactly three code cells**. The academic honesty statement and short section headings may appear in Markdown cells. All methodological explanations and experimental discussion belong in the report.

- **Cell 1 — Define and Train:** Include all imports, definitions, and code required to load `project2_student_dataset.npz`, preprocess the data, define and train your final model, and assign it to the variable `model`. Define the prediction function specified below.
- **Cell 2 — Load the Saved Model:** Include all imports and definitions required to load your submitted `.keras` file into the variable `model`. Define the same prediction function. This cell must run without executing Cell 1 or accessing the student dataset.
- **Cell 3 — Predict and Evaluate:** Load `project2_instructor_dataset.npz`, call `predict_fn` on its `images`, and report the evaluation metrics specified below. Do not train, tune, or fit preprocessing on the instructor dataset.

All required files will be placed in the **same directory as the notebook**. Your notebook must run from this directory without changes to file paths.

The notebook must support both execution paths, each starting from a **fresh kernel**:

- **Primary evaluation:** Cell 2 → Cell 3.
- **Reproducibility check:** Cell 1 → Cell 3.

Cells 1 and 2 must run independently of each other. Each must provide everything Cell 3 requires. **Cell 3 must work unchanged in both paths.**

#### Prediction Function

Each of Cells 1 and 2 must define:

```python
def predict_fn(X48x48: np.ndarray) -> dict[str, np.ndarray]:
    ...
```

The function must accept images of shape `(N, 48, 48)`, dtype `float32`, with values in `[0, 1]`, and return a dictionary containing:

| Key | Required Output |
|---|---|
| `labels` | NumPy string array of shape `(N,)`, with predicted labels from `{a, b, c, d, e, f, g, h, k}`. |
| `parameter_1` | NumPy floating-point array of shape `(N,)`, on the supplied Parameter 1 scale. |
| `parameter_2` | NumPy floating-point array of shape `(N,)`, containing continuous estimates of Parameter 2. |
| `parameter_3` | NumPy floating-point array of shape `(N,)`, on the supplied Parameter 3 scale. |

All numerical predictions must be finite. Handle preprocessing, output decoding, class mapping, and reversal of any target scaling within this function. Return parameter estimates **without rounding or clipping**; apply the evaluation rules below in Cell 3.

#### Evaluation Metrics

Cell 3 must report:

- **Pattern class:** classification accuracy.
- **Parameter 1:** mean absolute error (MAE), using the supplied numerical scale.
- **Parameter 2:** MAE using continuous predictions, and **±2 accuracy** using predictions rounded to the nearest integer and clipped to `[1, 28]`.
- **Parameter 3:** MAE, using the supplied numerical scale.

For Parameter 2, a tolerance prediction is correct when its absolute error is at most 2. Use `np.rint` for rounding.

The model trained in Cell 1 must use the final configuration documented in your report. Its performance should be comparable to that of the submitted model; identical results are not required where training is nondeterministic.

### C. Report — `<student_id>_project2_report.pdf`

Submit a **PDF export of your full experimental notebook**, not exceeding **20 A4 pages in total**. Follow the content requirements in Section 4.

The full experimental notebook is the source of the report; it is not an additional submission file.

## 4) Report Requirements

Your report must cover:

- **Data and Validation:** Inspect the images, class and parameter distributions, and data-quality issues. Justify your split(s), preprocessing, target scaling, and measures to prevent data leakage.
- **Model and Training:** Explain your architecture for all four targets, parameter count, losses, loss weights, optimiser, and regularisation.
- **Experiments and Evaluation:** Include simple classification and constant-prediction baselines fitted on training data. Present relevant learning curves, controlled comparisons, and all metrics specified in Section 3.
- **Parameter Interaction:** Investigate how Parameter 2 prediction error varies with Parameter 3. Support your analysis with plots or grouped results, baseline comparisons, and group sample counts.
- **Discussion and Reproducibility:** Interpret successes and limitations, discuss computational efficiency, and record random seeds, software versions, and relevant hardware details. Cite sources and disclose AI use as required by the course.

Write explanations in Markdown cells. You may clear cell outputs, retaining only important code, results, figures, and tables that support your discussion.

The exported PDF must be concise, legible, and no longer than **20 A4 pages in total**, including references and appendices. No knowledge of the underlying physical process is required.

## 5) Allowed Libraries and Environment Rules

- **Framework:** Use Keras with the TensorFlow backend. Other deep learning frameworks or backends, including PyTorch and JAX, are not permitted.
- **Supporting Libraries:** NumPy, Matplotlib, pandas, scikit-learn, seaborn, and similar standard scientific Python packages are permitted.
- **Environment:** Document required Python and package versions. Both execution paths must run without manual installation or configuration by the instructor. Any necessary lightweight package installation must be included in the relevant code cell.
- **Pretrained Models:** These are permitted with citation and justification. Their parameters, including frozen parameters, count towards the model’s total parameter count and will be considered under the efficiency criterion. The submitted `.keras` file must contain all weights required for evaluation.
- **Training and Validation Data:** Use only the provided Project 2 student dataset.

## 6) Academic Honesty Statement

Include the following statement at the beginning of your report and in a Markdown cell at the top of your reduced notebook:

> I declare that this submission is my own work. I have acknowledged all sources of code, pretrained models, and other materials, and disclosed any use of AI tools in accordance with the course requirements.

## 7) Assessment Criteria

Your submission will be assessed using the **rubric provided on Canvas**.

## 8) Final Submission Checklist

Before submitting:

- Verify **Cell 2 → Cell 3** and **Cell 1 → Cell 3**, starting from a fresh kernel for each.
- To test Cell 3 locally, copy `project2_student_dataset.npz` and rename the copy to `project2_instructor_dataset.npz`. This checks execution only; its results must not be presented as independent validation performance.
- Confirm that the model predicts all four targets and that Cell 3 reports the required metrics without manual code changes.
- Check that the report is legible and does not exceed **20 A4 pages**.

Upload exactly these three files to Canvas:

- `<student_id>_project2_model.keras`
- `<student_id>_project2_reduced_notebook.ipynb`
- `<student_id>_project2_report.pdf`

Do not include dataset files or submit a ZIP archive unless specifically requested. Late submissions are subject to the standard university policy.
