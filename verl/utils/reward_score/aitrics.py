
import re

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
        return response.split("\n")[-1]

def compute_score(model_output: str, ground_truth: str) -> bool:
    # Try Hyeongwon's method first
    predicted_answer = aitrics_extract_predicted_answer(model_output)
    if predicted_answer in ["0", "1"]:
        return float(predicted_answer == ground_truth)
    
    # Fallback to original method
    # Extract final answer:
    retval = 0.0
    final_answer_part = model_output.strip()
    assert ground_truth in ["0", "1"]
    if "</think>" in model_output:
        final_answer_part = model_output.split("</think>")[-1]
    if "Final Answer:" in final_answer_part:
        final_answer_part = final_answer_part.split("Final Answer:")[-1]
    if final_answer_part[-1] in ["0", "1"]:
        final_answer = final_answer_part[-1]
        retval = float(final_answer == ground_truth)
    else:
        retval = float(("0" not in final_answer_part or "1" not in final_answer_part) and ground_truth in final_answer_part)
    return retval
