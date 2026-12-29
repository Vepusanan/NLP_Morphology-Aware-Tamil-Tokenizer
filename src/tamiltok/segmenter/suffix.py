"""Suffix-list baseline: strip known suffixes from the end of the word, longest first.

No training. It gives the floor every other segmenter must beat.

Suffixes are written in their surface form, the way they appear after a
consonant-final stem. இல் (locative) follows கள் as the vowel sign ி, so the
list has ில், not இல் (data/gold/README.md explains why). When a vowel-sign
suffix is stripped, the consonant it sat on loses its pulli in writing:
வீடுகளில் minus ில் leaves வீடுகள, not வீடுகள். So after such a strip, the
next suffix may also match without its final ் (கள் matches கள).
"""

from tamiltok.segmenter.base import PULLI, Segmenter, char_class, letter_count

# (surface form, what it is). Order doesn't matter: matching is longest first.
SUFFIXES: list[tuple[str, str]] = [
    # Plural
    ("கள்", "plural"),
    ("க்கள்", "plural, after a doubled k"),
    # Case endings, consonant-initial
    ("க்கு", "dative"),
    ("கு", "dative, after a vowel"),
    ("த்தில்", "locative with augment -att-"),
    ("த்தின்", "genitive with augment -att-"),
    ("த்தை", "accusative with augment -att-"),
    ("த்தால்", "instrumental with augment -att-"),
    ("த்துக்கு", "dative with augment -att-"),
    ("த்துடன்", "sociative with augment -att-"),
    ("த்தோடு", "sociative with augment -att-"),
    # Case endings, vowel-initial (written as vowel signs)
    ("ில்", "locative -il"),
    ("ின்", "genitive or oblique -in"),
    ("ை", "accusative -ai"),
    ("ால்", "instrumental -aal"),
    ("ுக்கு", "dative -ukku"),
    ("ோடு", "sociative -oodu"),
    ("ுடன்", "sociative -udan"),
    ("ுடைய", "genitive -udaiya"),
    ("ிடம்", "locative, animate -idam"),
    ("ிலிருந்து", "ablative -ilirundhu"),
    ("ிடமிருந்து", "ablative, animate -idamirundhu"),
    ("ினால்", "instrumental -inaal"),
    ("ினுடைய", "genitive -inudaiya"),
    ("ிற்கு", "dative -irku"),
    # Adverb and adjective formers
    ("ாக", "adverbial -aaga"),
    ("ான", "adjectival -aana"),
    ("ாகும்", "copula 'is' -aagum"),
    ("ாகிய", "adjectival -aagiya"),
    # Clitics
    ("ும்", "'and, also' -um; also the future/habitual 'it' ending of verbs"),
    ("ே", "emphatic -ee"),
    ("ா", "question -aa"),
    ("ோ", "doubt, 'or' -oo"),
    ("தான்", "emphatic thaan"),
    # Verb: tense, then person
    ("கிறது", "present, it"),
    ("கிறார்", "present, he/she (polite)"),
    ("கிறான்", "present, he"),
    ("கிறாள்", "present, she"),
    ("கின்றன", "present, they (things)"),
    ("கின்றனர்", "present, they (people)"),
    ("ந்தது", "past, it"),
    ("ந்தார்", "past, he/she (polite)"),
    ("ந்தான்", "past, he"),
    ("த்தார்", "past, he/she (polite)"),
    ("த்தது", "past, it"),
    ("ட்டது", "past, it"),
    ("ப்பட்டது", "passive past, it"),
    ("ப்பட்ட", "passive past, adjectival"),
    ("ப்படும்", "passive future"),
    ("வார்", "future, he/she (polite)"),
    # Non-finite verb forms
    ("ந்து", "past participle"),
    ("த்து", "past participle"),
    ("ட்டு", "past participle"),
    ("ாமல்", "negative participle 'without'"),
    ("ுவது", "verbal noun"),
    ("ப்பது", "verbal noun"),
    ("ாது", "negative"),
]


class SuffixSegmenter(Segmenter):
    name = "suffix"

    def __init__(self, suffixes: list[str] | None = None, min_stem: int = 2, max_suffixes: int = 4):
        forms = suffixes if suffixes is not None else [s for s, _ in SUFFIXES]
        self.suffixes = sorted(set(forms), key=len, reverse=True)
        self.min_stem = min_stem  # letters the stem must keep
        self.max_suffixes = max_suffixes

    def _segment(self, word: str) -> list[str]:
        stem, stripped = word, []
        after_vsign = False  # did the last strip start with a vowel sign?
        while len(stripped) < self.max_suffixes:
            match = self._match(stem, after_vsign)
            if match is None:
                break
            stripped.insert(0, match)
            stem = stem[: -len(match)]
            after_vsign = char_class(match[0]) == "vsign"
        return [stem, *stripped]

    def _match(self, stem: str, after_vsign: bool) -> str | None:
        for suffix in self.suffixes:
            # After a vowel-sign suffix the consonant before it has no pulli: கள் is written கள.
            forms = [suffix]
            if after_vsign and suffix.endswith(PULLI):
                forms.append(suffix[:-1])
            for form in forms:
                if not stem.endswith(form):
                    continue
                rest = stem[: -len(form)]
                if letter_count(rest) < self.min_stem:
                    continue
                # A vowel sign needs a bare consonant right before it.
                if char_class(form[0]) == "vsign" and char_class(rest[-1]) != "consonant":
                    continue
                if form[0] == PULLI:
                    continue
                return form
        return None
