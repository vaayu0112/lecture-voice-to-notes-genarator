def extract_key_points(text):
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    return sentences[:5]


def extract_definitions(text):
    sentences = [s.strip() for s in text.split(".") if " is " in s]
    return sentences[:5]


def generate_flashcards(key_points):
    cards = []
    for point in key_points[:3]:
        cards.append({
            "question": f"What is meant by: {point}?",
            "answer": point
        })
    return cards