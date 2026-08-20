import os
import cv2
import json
import base64
import argparse
from typing import Tuple, List, Dict, Any, Optional, Type, TypeVar, Literal
from pydantic import BaseModel, Field, ConfigDict
from openai import OpenAI

from preprocessor import preprocess_image
from ocr_edocr import extract_ocr_data
from detect_measurements import interactive_detect, DetectionResult

T = TypeVar("T", bound=BaseModel)

class VisualQuality(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_noisy: bool = Field(..., description="True if severe noise or degradation prevents reading")

class ViewClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    view_type: Literal["Isometric", "Multi", "Exploded", "Other"] = Field(..., description="Drawing view classification")

class ExplodedCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    has_measurements: bool = Field(..., description="True if explicit dimensions exist on exploded parts")

class FinalSufficiencyScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_sufficient: Literal["YES", "NO"] = Field(..., description="Final decision")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Score from 0.0 to 1.0")
    reasoning: str = Field(..., description="Comprehensive explanation")

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

class StructuredLLMClient:
    def __init__(self, base_url: str = "http://localhost:1234/v1", model_name: str = "local-model"):
        self.client = OpenAI(base_url=base_url, api_key="lm-studio")
        self.model_name = model_name

    def call_structured(
        self, 
        prompt: str, 
        schema: Type[T], 
        image_path: Optional[str] = None
    ) -> T:
        content: Any = prompt
        if image_path and os.path.exists(image_path):
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(image_path)}"}}
            ]

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You are a specialized CAD drawing quality auditor."},
                {"role": "user", "content": content}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                    "strict": True
                }
            },
            temperature=0.0
        )
        raw_json = response.choices[0].message.content
        return schema.model_validate_json(raw_json)

class CadSufficiencyPipeline:
    def __init__(self, llm_client: StructuredLLMClient):
        self.llm = llm_client

    def run(self, img_path: str) -> FinalSufficiencyScore:
        print(f"\n--- Running Sufficiency Assessment: {img_path} ---")

        # Stage 1: Noise Check
        q_res = self.llm.call_structured("Is this drawing image too noisy or degraded to extract data?", VisualQuality, img_path)
        if q_res.is_noisy:
            print("[Stage 1 Failed]: Image is excessively noisy or illegible.")
            return FinalSufficiencyScore(
                is_sufficient="NO",
                confidence_score=0,
                reasoning="Pipeline aborted at Stage 1: Severe visual noise or artifacts prevent reliable processing."
            )
        print("[Stage 1 Passed]: Noise level is acceptable.")

        # Stage 2: View Classification
        v_res = self.llm.call_structured("Classify the view type: Isometric, Multi, or Exploded.", ViewClassification, img_path)
        print(f"[Stage 2 Completed]: Detected view type -> '{v_res.view_type}'")

        if v_res.view_type == "Exploded":
            e_res = self.llm.call_structured("Are explicit measurements/dimensions present in this exploded view?", ExplodedCheck, img_path)
            if not e_res.has_measurements:
                print("[Stage 2 Failed]: Exploded view lacks explicit dimension annotations.")
                return FinalSufficiencyScore(
                    is_sufficient="NO",
                    confidence_score=0,
                    reasoning="Pipeline aborted at Stage 2: Exploded view contains no measurable dimension callouts."
                )
            print("[Stage 2 Passed]: Exploded view contains explicit measurements.")
        else:
            print("[Stage 2 Passed]: Standard reconstructable view type verified.")

        # Stage 3: OCR Processing
        print("[Stage 3]: Running OCR feature extraction...")
        img_raw = cv2.imread(img_path)
        if img_raw is None or img_raw.size == 0:
            print("[Stage 3 Failed]: Unable to read input image file.")
            return FinalSufficiencyScore(
                is_sufficient="NO",
                confidence_score=0,
                reasoning="Pipeline aborted at Stage 3: Image file could not be loaded."
            )

        img_ocr = preprocess_image(img_raw, win_name="OCR Preprocessing")
        try:
            edocr_results = extract_ocr_data(image_input=img_ocr, cluster_t=7)
        except Exception as e:
            print(f"[Stage 3 Failed]: OCR execution error -> {e}")
            return FinalSufficiencyScore(
                is_sufficient="NO",
                confidence_score=0,
                reasoning=f"Pipeline aborted at Stage 3: OCR execution threw an exception ({e}). for Image {img_ocr.shape}"
            )

        
        if len(edocr_results) < 3:
            print(f"[Stage 3 Failed]: Insufficient OCR texts detected (Found: {len(edocr_results)}).")
            return FinalSufficiencyScore(
                is_sufficient="NO",
                confidence_score=0,
                reasoning="Pipeline aborted at Stage 3: Failed to detect sufficient OCR text elements required for dimensions."
            )
        print(f"[Stage 3 Passed]: OCR extracted {len(edocr_results)} text candidates.")

        # Stage 4: Dimension Linking & Detection
        print("[Stage 4]: Running measurement detection and linking...")
        ocr_hint_boxes = [cv2.boundingRect(r["box"]) for r in edocr_results if "box" in r]
        det_result, annotated_img = interactive_detect(image_path=img_path, ocr_hint_boxes=ocr_hint_boxes)

        if len(det_result.dimension_pairs) == 0:
            print("[Stage 4 Failed]: No dimension measurement links detected.")
            return FinalSufficiencyScore(
                is_sufficient="NO",
                confidence_score=0,
                reasoning="Pipeline aborted at Stage 4: Measurement detection failed to link OCR text with dimension arrows/lines."
            )
        print(f"[Stage 4 Passed]: Successfully linked {len(det_result.dimension_pairs)} dimension pairs.")

        # Save annotated detection image temporarily for final audit
        annotated_path = "_temp_annotated_detection.jpg"
        cv2.imwrite(annotated_path, annotated_img)

        # Stage 5: Final LLM Synthesis
        ocr_texts = [f"value : {o['pred']['value']}, type : {o['pred']['type']}, box : {o['box']}" for o in edocr_results]
        print("[Stage 5]: Performing final LLM sufficiency audit...")
        payload = {
            "ocr_text_sample": ocr_texts[:30],
            "dimension_pairs_count": len(det_result.dimension_pairs),
            "arrow_boxes_count": len(det_result.solid_boxes) + len(det_result.line_boxes),
            "detection_summary": det_result.summary()
        }

        final_prompt = (
            f"Review the extracted CAD metadata and annotated detection image for 3D reconstruction sufficiency.\n"
            f"Extracted Metadata Payload:\n{json.dumps(payload, indent=2)}\n\n"
            f"Is the geometry and dimension set complete enough to model this part accurately in 3D CAD?"
        )

        try:
            final_res = self.llm.call_structured(final_prompt, FinalSufficiencyScore, image_path=annotated_path)
        finally:
            if os.path.exists(annotated_path):
                os.remove(annotated_path)

        return final_res

def main():
    parser = argparse.ArgumentParser(description="Deterministic CAD Sufficiency Pipeline")
    parser.add_argument("image", help="Path to engineering drawing image")
    parser.add_argument("--url", default="http://localhost:1234/v1", help="API URL base")
    parser.add_argument("--model", default="local-model", help="Model identification string")

    args = parser.parse_args()

    client = StructuredLLMClient(base_url=args.url, model_name=args.model)
    pipeline = CadSufficiencyPipeline(llm_client=client)

    result = pipeline.run(img_path=args.image)

    print("\n==========================================")
    print(" FINAL CAD SUFFICIENCY AUDIT RESULT")
    print("==========================================")
    print(f"Sufficient : {result.is_sufficient}")
    print(f"Confidence : {result.confidence_score:.2f}")
    print(f"Reasoning  : {result.reasoning}")

if __name__ == "__main__":
    main()