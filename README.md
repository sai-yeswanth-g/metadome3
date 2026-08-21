# CAD Drawing Sufficiency Pipeline

A multi-stage hybrid pipeline combining Vision-Language Models (VLMs), OCR, and classical computer vision heuristics to evaluate whether an engineering drawing contains sufficient geometric and dimensional metadata for 3D CAD reconstruction.

```mermaid
graph TD
    A["Input Drawing Image"] --> B["Stage 0: Object ID"]
    B --> C["Stage 1: Visual Quality"]
    C -- Pass --> D["Stage 2: View Type"]
    D -- Pass --> E["Stage 3: OCR & Metrics"]
    E --> F["Stage 4: Dimension Linking"]
    F --> G["Stage 5: Final Audit"]
```

## Technical Flow

1. **Stage 0: Object Identification** — Uses a structured VLM call to identify the object or mechanical part present in the drawing.
2. **Stage 1: Visual Noise Check** — Rejects blurry, degraded, or noisy drawings prior to running costly downstream operations.
3. **Stage 2: View Classification & Exploded View Audit** — Categorizes drawing projections (`Front View`, `Isometric View`, `Exploded Assembly View`, etc.). Enforces strict validation if an exploded view is detected (verifying explicit measurement callouts).
4. **Stage 3: Hybrid OCR & Feature Extraction** — Runs traditional/specialized OCR (`ocr_edocr`) in tandem with VLM feature querying (`MetricList`) to ensure text candidate robustness.
5. **Stage 4: Dimension Linking** — Passes bounding boxes as hint anchors to `detect_measurements` to map arrowheads, extension lines, and numerical values.
6. **Stage 5: Final LLM Synthesis** — Consolidates OCR metadata, spatial detection outputs, and VLM queries into a structured JSON payload to render a final `YES`/`NO` 3D reconstruction verdict alongside a confidence score and audit reasoning.

---

## Setup & Execution

### Prerequisites
* Local VLM endpoint (e.g., LM Studio, vLLM, Ollama) or remote OpenAI API key.

### Environment Variables
Create a `.env` file in the project root:

```env
MODEL_BASE_URL=http://localhost:1234/v1
MODEL_API_KEY=lm-studio
MODEL_NAME=local-model
TEMPERATURE=0.0
```
### setup steps
once an environment is setup using uv and dependencies are synced, do a


`uv pip install -U openai`

eDOCr has a hard dependency of an older tensorflow version, so invoking commands using uv causes dependency problems.

invoke python from the activated venv.

## Solution Approach

when it comes to meeting preconditions for CAD construction, the criteria is 0 DOF. an overconstrained model has contradictions and an underconstrained model requires guesswork/assumptions. an analytical approach would require identifying dimensions, primitives in sketch,  findng correspondence of those primitive elements between multiple views if they are present and constructing a graph and trying to solve for constraints.

LLMs haave become capable of understanding spatial relationships to some extent. they can provide structured output for some high level questions or tasks like extracting information that is semantically meaningful but can't quite localize elements such as text on the image accurately. 

Ideally a pipeline would use a hybrid approach of using classical methods to extract as much information as one can and provide it as context to the LLM to improve results and decision making. so this repo is one such attempt to come up with a skeleton that reflects a hybrid process like that. because each individual subproblem can be an independent module that would take a lot of time to perfect, I added interactive elements in the pipeline. A Human In the Loop Approach to refine and aid the pipeline.

## exploration
about 60% of time went into exploring different ways of preprocessing inputs and extracting useful information from CAD drawings. this involved exploring different OCR packages/tools. doing Layout analysis on Image to better isolate relevant sections/parts hoping downstream tasks would get simpler by exploring SAM models and Yolo models for part and layout detection. rest of the time went into chatting with LLMs of different sizes to get an intuitive sense of what questions get reliable answers, what kind of information can be readily extracted by prompts alone.

about 20 or so went into dealing with dependency issues and environment setup.

remaining time was spent on development of modules ( some left unused in the end ), some research papers and finally the pipeline.

the pipeline currently is a sequence of stages, at each stage we collect information either via LLMs or through classical methods. the flow is deterministic and the preprocessing has interactive steps to refine the data extraction process.

the individual components are in no way perfect, but the basic structure is in place that can be further developed. 

## unaddressed things
at the current stage the methods used don't reliably identify anything related to topology, measurements or constraints/DOF. even OCR is non deterministic and requires parameter estimation for algorithms. and hence although theoretically a sufficiency score/metric can be defined as a weighted aggregrate in said categories, because it was not possible to implement something in such a short time and even defining such a metric would be pointless and only work with mock data, I focused more on treating sufficiency as a metric informed on the sketch details - a subjective metric that is a result of information extracted using classical methods and LLM subjectivity and encountered some conflicting and interesting results. 


# 🛠️ Behind The Scenes (BTS) and some Honorable mentions.

| **Parts Detection** | **Interactive Preprocessing** | **Feature Extraction** | **Dimension Linking** |
| :---: | :---: | :---: | :---: |
| ![Parts Detector](./bts/parts_detector.png) | ![Interactive Preprocessor](./bts/interactive_preprocessor.png) | ![Feature Extraction](./bts/feature_extraction.png) | ![Dimension Linking](./bts/dimension_linking.png) |


| Classical Analysis | Parameter Estimation | Human in the Loop | Hand Drawn Sketch |
| :---: | :---: | :---: | :---: |
| ![Classical Analysis](./bts/classical_analysis.png) | ![Parameter Estimation](./bts/parameter_estimation.png) | ![Human in the Loop](./bts/human_in_the_loop.png) | ![Hand Drawing](./bts/hand_drawing.png) |