from braille_map.decoder import decode_braille

def test_decode_single_letter():
    assert decode_braille([[1,0,0,0,0,0]]) == "a"

def test_decode_capital():
    # CAP indicator then "a" = "A"
    assert decode_braille([[0,0,0,0,0,1],[1,0,0,0,0,0]]) == "A"

def test_decode_space():
    assert decode_braille([[0,0,0,0,0,0]]) == " "

def test_decode_unknown():
    assert decode_braille([[0,1,0,0,1,0]]) == "?"

def test_decode_word():
    # b-a = "ba"
    result = decode_braille([[1,1,0,0,0,0],[1,0,0,0,0,0]])
    assert result == "ba"