import sys
import io
import json
import re
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from llm_helper import llm

# Forcer stdout en UTF-8 pour afficher les emojis
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

def clean_text(text: str) -> str:
    """Supprime uniquement les surrogates invalides pour éviter les erreurs d'encodage."""
    return re.sub(r'[\ud800-\udfff]', '', text)

def extract_metadata(post: str) -> dict:
    """Extrait le nombre de lignes, la langue et les tags d'un post LinkedIn via LLM."""
    post = clean_text(post)
    template = '''
You are given a LinkedIn post. You need to extract number of lines, language of the post and tags.
1. Return a valid JSON. No preamble.
2. JSON object should have exactly three keys: line_count, language and tags.
3. tags is an array of text tags. Extract maximum two tags.
4. Language should be English or Hinglish (Hinglish means hindi + english)

Here is the actual post on which you need to perform this task: {post}
'''
    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={'post': post})
    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse post metadata.")
    return res

def get_unified_tags(posts_with_metadata: list) -> dict:
    """
    Unifie et mappe les tags similaires en tags courts via LLM.
    Retourne un dictionnaire de mapping original_tag -> unified_tag.
    """
    unique_tags = set()
    for post in posts_with_metadata:
        unique_tags.update(post['tags'])
    unique_tags_list = ', '.join(unique_tags)

    template = '''
I will give you a list of tags. You need to unify tags with the following requirements:
1. Tags are unified and merged to create a shorter list.
Example 1: "Jobseekers", "Job Hunting" can be all merged into a single tag "Job Search".
Example 2: "Motivation", "Inspiration", "Drive" can be mapped to "Motivation"
Example 3: "Personal Growth", "Personal Development", "Self Improvement" can be mapped to "Self Improvement"
Example 4: "Scam Alert", "Job Scam" etc. can be mapped to "Scams"
2. Each tag should follow the title case convention. Example: "Motivation", "Job Search"
3. Output should be a JSON object, no preamble
4. Output should have mapping of original tag and the unified tag. Example: {{"Jobseekers": "Job Search", "Job Hunting": "Job Search", "Motivation": "Motivation"}}

Here is the list of tags: {tags}
'''
    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={'tags': str(unique_tags_list)})

    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse tags.")
    return res

def process_posts(raw_file_path: str, processed_file_path: str = "Data/processed_posts.json"):
    """Nettoie les posts, extrait metadata et unifie les tags, puis sauvegarde le fichier JSON enrichi."""
    enriched_posts = []
    with open(raw_file_path, encoding="utf-8", errors="ignore") as file:
        posts = json.load(file)

    # Nettoyer et enrichir chaque post
    for post in posts:
        metadata = extract_metadata(post['text'])
        post_with_metadata = post | metadata
        enriched_posts.append(post_with_metadata)

    # Unifier les tags
    unified_tags = get_unified_tags(enriched_posts)
    for post in enriched_posts:
        current_tags = post['tags']
        new_tags = {unified_tags[tag] for tag in current_tags}  # mapping original -> unified
        post['tags'] = list(new_tags)

    # Sauvegarder le fichier JSON enrichi
    with open(processed_file_path, encoding='utf-8', mode="w") as outfile:
        json.dump(enriched_posts, outfile, indent=4)

if __name__ == "__main__":
    process_posts("Data/raw_posts.json", "Data/processed_posts.json")
