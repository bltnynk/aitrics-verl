def compute_score(model_output: str, ground_truth: str) -> bool:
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
