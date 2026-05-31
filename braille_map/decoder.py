from braille_map.lookup_table import BRAILLE_MAP, NUMBER_MAP

def decode_braille(cells):
    result = ""
    capitalize_next = False
    number_mode = False

    for cell in cells:
        pattern = ''.join(map(str, cell))
        character = BRAILLE_MAP.get(pattern, "?")

        if character == "CAP":
            capitalize_next = True
            number_mode = False
            continue

        if character == "NUM":
            number_mode = True
            continue

        if number_mode:
            character = NUMBER_MAP.get(pattern, character)
            if character == " ":
                number_mode = False

        if capitalize_next and character.isalpha():
            character = character.upper()
            capitalize_next = False

        result += character

    print(f"[decoder] Result: {result}")
    return result