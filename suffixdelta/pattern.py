"""Public patterns are nonempty sequences of corpus tokens."""
def pattern(tokens):
    tokens = tuple(tokens)
    if not tokens or any(not isinstance(token, str) or not token for token in tokens):
        raise ValueError('expected a nonempty string-token sequence')
    return tokens
