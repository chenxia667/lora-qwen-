def apply_chat_template(system, user):
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return prompt

def generate_dialogue_summary_prompt(dialogue):
    system_prompt = (
        "You will be given a multi-turn conversation. "
        "Generate a concise and accurate summary of the dialogue."
    )
    user_prompt = dialogue

    # 使用 apply_chat_template 格式
    return apply_chat_template(system_prompt, user_prompt)
