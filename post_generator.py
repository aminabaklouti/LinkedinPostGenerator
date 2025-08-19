from llm_helper import llm
from few_shot import FewShotPosts

# Initialize FewShotPosts
few_shot = FewShotPosts()

def get_length_str(length):
    """Convert length category to descriptive string for the prompt."""
    if length == "Short":
        return "1 to 5 lines"
    if length == "Medium":
        return "6 to 10 lines"
    if length == "Long":
        return "11 to 15 lines"

def get_prompt(length, language, tag):
    """Build prompt for LLM using user selections and few-shot examples."""
    length_str = get_length_str(length)
    
    # Base prompt
    prompt = f'''
Generate a LinkedIn post using the below information. No preamble.
1) Topic: {tag}
2) Length: {length}
3) Language: {language}
If Language is Hinglish then it means it is a mix of Hindi and English.
The script for the generated post should always be English.
'''
    # Get few-shot examples
    examples = few_shot.get_filtered_posts(length, language, tag)
    if len(examples) > 0:
        prompt += "\n4) Use the writing style as per the following examples."
        for i, post in enumerate(examples):
            post_text = post['text']
            prompt += f'\n\nExample {i+1}:\n{post_text}'
            if i == 1:  # Use max two samples
                break

    return prompt

def generate_post(length, language, tag):
    """Generate a post using LLM based on length, language, and tag."""
    prompt = get_prompt(length, language, tag)
    response = llm.invoke(prompt)
    return response.content

if __name__ == "__main__":
    post = generate_post("Short", "English", "Job Search")
    print(post)
