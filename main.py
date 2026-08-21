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

from dotenv import load_dotenv

load_dotenv()

MODEL_BASE_URL = os.getenv("MODEL_BASE_URL", "http://localhost:1234/v1")
MODEL_API_KEY = os.getenv("MODEL_API_KEY", "lm-studio")
MODEL_NAME = os.getenv("MODEL_NAME", "local-model")
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.0))

T = TypeVar("T", bound=BaseModel)

class VisualQuality(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_noisy: bool = Field(..., description="True if severe noise or degradation prevents reading")

class ViewClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    view_type: Literal["Front View",
    "Top View",
    "Right Side View",
    "Left Side View",
    "Bottom View",
    "Rear View",
    "Multi-View",
    "Isometric View",
    "Perspective View",
    "Exploded Assembly View",
    "Revolved Profile"] = Field(..., description="Drawing view classification")

class ExplodedCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    has_measurements: bool = Field(..., description="True if explicit dimensions exist on exploded parts")

class MetricList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    queried_items: List[str] = Field(..., description="A List of metrics queried")

class ObjectDetection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    object_detected: str = Field(..., description="Detected Object/Part in the Image")

class FinalSufficiencyScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_sufficient: Literal["YES", "NO"] = Field(..., description="Final decision")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Score from 0.0 to 1.0")
    reasoning: str = Field(..., description="Comprehensive explanation")

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

class StructuredLLMClient:
    def __init__(self, base_url, model_name, api_key):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name

    def call_structured(
        self, 
        prompt: str, 
        schema: Type[T], 
        image_path: Optional[str] = None,
        system_prompt : Optional[str] = "You are a specialized CAD drawing quality auditor."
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
                {"role": "system", "content": system_prompt},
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
        
        use_llm_only = eval(os.getenv("USE_LLM_ONLY", "False"))
        print("using LLM only : ", use_llm_only)
        
        print(f"\n--- Running Sufficiency Assessment: {img_path} ---")
        
        detection = self.llm.call_structured(
            f"Identify Object in the provided Image at file_path : {img_path} in a single word",
            ObjectDetection,
            img_path,
            "You are an object detector part of an object detection pipeline idenitfying the object/part when it's visible")
        
        print(f"[Stage 0 Passed]: detected object : {detection.object_detected}")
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
        v_res = self.llm.call_structured(
            "Classify the view type of object/s given in this drawing. from one of"
            " Front View, Top View, Right Side View, Left Side View, Bottom View "
            " Rear View, Multi-View, Isometric View, Perspective View, Exploded Assembly View, Revolved Profile",
            ViewClassification,
            img_path,
            "You are a Layout Understand Component of a pipeline meant to classify the CAD drawing presented into identify the view type of drawing."
            "if it's not possible return an empty list")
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
            print(f"[Stage 2 Passed]: Standard reconstructable view type verified. {v_res.view_type}")

        print("[Stage 3]: Extracting dimensions/features using LLMs")
        metric_list = self.llm.call_structured(
            "all visible dimensions in this image ? ",
            MetricList,
            img_path,
            "You are part of OCR pipeline designed to extract all the measurements/dimensions from CAD drawings.")
        print(f"got {len(metric_list.queried_items)} dimensions/features. ", metric_list.queried_items,sep='\n')
        
        
        final_system_prompt = "You are an expert CAD auditor meant to determine Sufficiency of a CAD"
        "drawing in having enough data to generate a CAD model."
        "provide additional requirements needed to construct the CAD model."
        
        if not use_llm_only :
            print("[Stage 3]: Running OCR feature extraction...")
            img_raw = cv2.imread(img_path)
            img_ocr = preprocess_image(img_raw, win_name="OCR Preprocessing")
            
            ocr_failed = False
            edocr_results = []
            try:
                edocr_results = extract_ocr_data(image_input=img_ocr, cluster_t=7)
            except Exception as e:
                print(f"OCR execution error -> {e}")
                ocr_failed = True
                
                
            

            
            
            if len(edocr_results) < 3 and ocr_failed and len(metric_list.queried_items) < 5:
        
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
            det_result, _ = interactive_detect(image_path=img_path, ocr_hint_boxes=ocr_hint_boxes)


            # Save annotated detection image temporarily for final audit
            annotated_path = "_temp_annotated_detection.jpg"
            cv2.imwrite(annotated_path, det_result.annotated)

            # Stage 5: Final LLM Synthesis
            ocr_texts = [f"value : {o['pred']['value']}, type : {o['pred']['type']}, box : {o['box']}" for o in edocr_results]
            print("[Stage 5]: Performing final LLM sufficiency audit...")
            payload = {
                "object_detected" : detection.object_detected,
                "view_type" : v_res.view_type,
                "ocr_text_sample": ocr_texts,
                "llm_queried_metrics" : metric_list.queried_items,
                "dimension_pairs_count": len(det_result.dimension_pairs),
                "arrow_boxes_count": len(det_result.solid_boxes) + len(det_result.line_boxes),
                "detection_summary": det_result.summary(),
            }

            final_prompt = (
                f"Review the extracted CAD metadata and annotated detection image for 3D reconstruction sufficiency.\n"
                f"Extracted Metadata Payload:\n{json.dumps(payload, indent=2)}\n\n"
                f"Is the geometry and dimension set complete enough to model this part accurately in 3D CAD?"
            )
            
            try:
                final_res = self.llm.call_structured(
                    final_prompt,
                    FinalSufficiencyScore,
                    image_path=annotated_path,
                    system_prompt=final_system_prompt)
            finally:
                if os.path.exists(annotated_path):
                    os.remove(annotated_path)
            
            return final_res
            
        print("[Optional]: solely Using LLM to output sufficiency")
        payload = {
            "object_detected" : detection.object_detected,
            "view_type" : v_res.view_type,
            "llm_queried_metrics" : metric_list.queried_items,
        }

        final_prompt = (
            f"Review the extracted CAD metadata and annotated detection image for 3D reconstruction sufficiency.\n"
            f"Extracted Metadata Payload:\n{json.dumps(payload, indent=2)}\n\n"
            f"is the object from drawing constructable in 3D using the data preset ?"
        )

        llm_only_result = self.llm.call_structured(
            final_prompt,
            FinalSufficiencyScore,
            image_path=img_path,
            system_prompt=final_system_prompt)
        
        print("\n==========================================")
        print(" LLM Only SUFFICIENCY AUDIT RESULT")
        print("==========================================")
        print(f"Sufficient : {llm_only_result.is_sufficient}")
        print(f"Confidence : {llm_only_result.confidence_score:.2f}")
        print(f"Reasoning  : {llm_only_result.reasoning}")

        
        
        return llm_only_result

def main():
    parser = argparse.ArgumentParser(description="Deterministic CAD Sufficiency Pipeline")
    parser.add_argument("image", help="Path to engineering drawing image")
    

    args = parser.parse_args()

    client = StructuredLLMClient(MODEL_BASE_URL, MODEL_NAME, MODEL_API_KEY)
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