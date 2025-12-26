
import re

def _safe_compute(name, expr_func, fallback=0.0):
    try:
        return float(expr_func())
    except Exception as e:
        print(f"[Metric Error] {name}: {e}")
        return float(fallback)

def aitrics_extract_predicted_answer(response: str) -> str:
        """Extract the predicted answer from the model's response."""
        response = re.sub(r"\[|\]|\*", "", response)
        patterns = [
            r"Final Answer:\s*(.+)",
            r"Answer:\s*(.+)",
            r"Result:\s*(.+)",
            r"Prediction:\s*(.+)"
        ]
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.MULTILINE)
            if match:
                return match.group(1).strip()
        # Fallback: last line
        final_answer_part = response.strip()
        if "Final Answer:" in final_answer_part:
            final_answer_part = final_answer_part.split("Final Answer:")[-1].strip()
            if len(final_answer_part) != 0 and ("0" not in final_answer_part or "1" not in final_answer_part):
                if "0" in final_answer_part:
                    return "0"
                if "1" in final_answer_part:
                    return "1"
            else:
                print("Debug: Empty or Invalid Final Answer.")
                print(response[-256:])
        return response.split("\n")[-1]

def compute_score(model_output: str, ground_truth: str) -> bool:
    # Try Hyeongwon's method first
    predicted_answer = aitrics_extract_predicted_answer(model_output)
    if predicted_answer in ["0", "1"]:
        return float(predicted_answer == ground_truth)
    
    return float(("0" not in predicted_answer or "1" not in predicted_answer) and ground_truth in predicted_answer)
