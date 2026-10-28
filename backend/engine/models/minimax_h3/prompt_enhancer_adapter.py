"""Prompt-enhancer adapter for MiniMax H3 FL2VA (the Eros NVFP4 and Veda profiles).

A 4-9B general text model writes the H3 prompt; this adapter is what makes the result *H3-native* before it reaches the model:

    1. validate   the grammar documented in prompt_enhancer.py: three fields in order, `[Shot 1]` without a time,
                  `[Shot N] At MM:SS.mmm,` for cuts (increasing, inside the window), speech as `(Sn) <d>[Language] exact words</d>`,
                  the user's quoted speech kept word for word, no markdown / commentary / blank lines
    2. repair     only what can be fixed without inventing content (strip the time of Shot 1, turn "Cut to 00:04.850:" into
                  `[Shot 2] At 00:04.850,`, add the speaker tag, put the fields in order, close a missing music field with N/A, ...)
    3. retry      ONE more generation, with the violated rules appended to the instructions, for what is still invalid
    4. splice     as a last resort, requested speech that is still missing is added word for word as a `<d>` block

It is reached only through `shared.prompt_enhancer.family_adapter` for the two profiles whose model_def carries
`prompt_enhancer_adapter == "minimax_h3_fl2va"`; every other model type never sees it.  WGP_H3_ENHANCER=0 turns it (and the compact
instructions) off.
"""
import os
import re
from typing import List, Optional

from shared.prompt_enhancer.family_adapter import EnhancerReport, EnhancerRequest

ADAPTER_ID = "minimax_h3_fl2va"
FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
_FIELD_ALIASES = {
    "integratedmultimodaldescription": 0, "multimodaldescription": 0, "integrateddescription": 0, "description": 0,
    "overallsoundscape": 1, "soundscape": 1,
    "nondiegeticmusic": 2, "nondiegeticscore": 2, "music": 2,
}
_HEADER_RE = re.compile(r"^[\s#>*_`\-]*(?P<name>[A-Za-z][A-Za-z _\-]{2,40}?)[\s*_`]*:[\s*_`]*(?P<rest>.*)$")
_MARKER_RE = re.compile(r"\[Shot\s+(?P<n>\d+)\]\s*(?:,?\s*At\s+(?P<m>\d{1,2}):(?P<s>\d{2})(?:\.(?P<ms>\d{1,3}))?\s*[,:]?)?", re.I)
_CUT_TO_RE = re.compile(r"(?:(?<=[.!?;])\s+|^)(?:then\s+)?(?:a\s+)?cuts?\s+to\s+(?:at\s+)?(?P<m>\d{1,2}):(?P<s>\d{2})(?:\.(?P<ms>\d{1,3}))?\s*[:,;\-]?\s*", re.I)
_BARE_AT_RE = re.compile(r"\s*(?:\bthen\s+)?\bat\s+\d{1,2}:\d{2}\.\d{3}\s*,?\s*", re.I)
_CUT_BEFORE_MARKER_RE = re.compile(r"(?:\bthen\s+)?\bcuts?\s+to\s*[:,]?\s*(?=\[Shot\s+\d+\])", re.I)
_INLINE_HEADER_RE = re.compile(r"(?<=\S)[ \t]+(?=(?:overall_soundscape|non_diegetic_music|integrated_multimodal_description)\s*:)")
_SPEAKER_WINDOW = 48                      # characters before a <d> in which its (Sn) tag must stand
_DIALOGUE_RE = re.compile(r"<d>(?P<body>.*?)</d>", re.S)
_SPEAKER_RE = re.compile(r"\(S(?P<n>\d+)\)")
_LANG_RE = re.compile(r"^\s*\[(?P<lang>[A-Za-z][A-Za-z \-]{1,24})\]\s*")
_QUOTE_RES = (re.compile(r'"([^"\n]{2,240})"'), re.compile("\u201c([^\u201d\n]{2,240})\u201d"), re.compile("\u00ab\\s*([^\u00bb\n]{2,240}?)\\s*\u00bb"))
_USER_DIALOGUE_RE = re.compile(r"<d>\s*(?:\[[^\]]{1,24}\]\s*)?(.+?)</d>", re.S)
_SPEECH_CUE_RE = re.compile(
    r"(?:\(S\d+\)\s*|:\s*|\b(?:say|says|said|saying|whisper\w*|shout\w*|yell\w*|ask\w*|repl\w*|sing\w*|sang|mutter\w*|tell\w*|told|announc\w*|"
    r"exclaim\w*|cry|cries|cried|call\w*|speak\w*|answer\w*|murmur\w*|declare\w*|mumble\w*|cheer\w*|"
    r"dit|dis|demande\w*|r[e\u00e9]pond\w*|chuchot\w*|cri[ae]\w*|murmur\w*|lance\w*|annonce\w*|"
    r"dice|dijo|susurr\w*|grit\w*|pregunt\w*|respond\w*|sagt|sagte|fl[u\u00fc]stert\w*|ruft\w*|fragt\w*|antwortet\w*|"
    r"diz|disse|sussurr\w*|gridat\w*|grida)\W{0,3}(?:\w+\W+){0,6})$", re.I)
_WANTS_CUT_RE = re.compile(r"\bcuts?\s+(?:to|away|between)\b|\bhard\s+cut\b|\bsecond\s+shot\b|\bmatch\s+cut\b|\bscene\s+change\b|\bnew\s+shot\b|"
                           r"\bthen\s+the\s+camera\s+(?:cuts|jumps|switches)\b|\[Shot\s+2\]", re.I)
_NO_SPEECH_RE = re.compile(r"\bno\s+(?:speech|dialogue|dialog|talking|voices?|words|narration|one\s+speaks)\b|\bwithout\s+(?:speech|dialogue|dialog|talking|voices?|narration|words)\b|"
                           r"\bsilent\b|\bwordless\b|\bno\s+people\b|\bnon-?verbal\b", re.I)
_MARKDOWN_RE = re.compile(r"^\s*(?:#{1,6}\s|\*\*|>\s|[-*]\s|\d+\.\s)")
_TERMINATORS = (".", "!", "?", '"', "'", ")", ">", "\u201d", "\u2019", "\u2026")
_STOPWORDS = {
    "English": {"the", "and", "you", "is", "to", "of", "it", "in", "that", "i", "we", "are", "was", "this", "for", "not", "nice", "one", "storm", "tonight", "hello"},
    "French": {"le", "la", "les", "un", "une", "des", "est", "et", "je", "tu", "il", "nous", "vous", "ne", "pas", "que", "qui", "mer", "jamais", "oublie", "ce", "du", "au", "mon", "ma"},
    "Spanish": {"el", "la", "los", "las", "un", "una", "es", "y", "yo", "tu", "que", "no", "nunca", "mar", "con", "por", "para", "del", "esta", "estoy"},
    "German": {"der", "die", "das", "und", "ist", "ich", "du", "wir", "nicht", "ein", "eine", "zu", "mit", "auf", "meer", "nie"},
    "Italian": {"il", "lo", "la", "gli", "le", "un", "una", "e", "io", "tu", "che", "non", "mai", "mare", "con", "per", "del", "sono"},
    "Portuguese": {"o", "a", "os", "as", "um", "uma", "e", "eu", "tu", "que", "n\u00e3o", "nunca", "mar", "com", "para", "do", "da", "est\u00e1"},
}


def enabled() -> bool:
    return os.environ.get("WGP_H3_ENHANCER", "1") != "0"


def retry_enabled() -> bool:
    return os.environ.get("WGP_H3_ENHANCER_RETRY", "1") != "0"


# ---------------------------------------------------------------------------------------------------------------------- facts
def _norm(text: str) -> str:
    return " ".join(str(text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').split())


def guess_language(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return "English"
    scores = {name: sum(word in vocabulary for word in words) for name, vocabulary in _STOPWORDS.items()}
    if any(ch in text for ch in "\u00e9\u00e8\u00ea\u00e0\u00e7\u00f9\u00e2\u00ee\u00f4\u00fb") and scores["French"] >= scores["English"]:
        scores["French"] += 1
    best = max(scores, key=lambda name: (scores[name], name == "English"))
    return best if scores[best] > 0 else "English"


class Facts:
    """What the user's request fixes (so that the prompt can be checked against it)."""

    def __init__(self, request: EnhancerRequest):
        body = str(request.text or "").partition("@@")[0].partition("@")[0]
        self.text = body
        self.duration = request.duration_seconds
        self.wants_cut = bool(_WANTS_CUT_RE.search(body))
        self.speech: List[str] = []
        for match in _USER_DIALOGUE_RE.finditer(body):
            self._add(match.group(1))
        for regex in _QUOTE_RES:
            for match in regex.finditer(body):
                if _SPEECH_CUE_RE.search(body[max(0, match.start() - 90):match.start()]):
                    self._add(match.group(1))
        self.no_speech = bool(_NO_SPEECH_RE.search(body)) and not self.speech

    def _add(self, speech: str):
        speech = _norm(speech)
        if speech and speech not in self.speech:
            self.speech.append(speech)


# ---------------------------------------------------------------------------------------------------------------------- parsing
def _merge_repeats(index: int, texts: List[str]) -> str:
    """A field written more than once: the description continues (its [Shot N] markers keep the order), soundscape and music phrases are joined."""
    texts = [t for t in texts if t]
    if index != 0:                                             # an "N/A" placeholder next to real text is dropped
        real = [t for t in texts if t.strip(" .").lower() != "n/a"]
        texts = real or texts[:1]
    merged = ""
    for text in texts:
        if not merged:
            merged = text
        elif text.lower().rstrip(" .") in merged.lower():      # the model repeated itself
            continue
        elif index == 0:
            merged = f"{merged} {text}"
        else:
            tail = text.rstrip()[-1:] if text.rstrip()[-1:] in ".!?" else ""
            lead = text[0].lower() + text[1:] if len(text) > 1 and text[1].islower() else text
            merged = f"{merged.rstrip(' .;')}; then {lead.rstrip(' .;')}{tail}"
    return merged.strip()


def parse(text: str):
    """-> (preface, {field index: text}, order of the field headers as written, repeats included). A repeated field (a model that writes
    the three lines once per shot) is merged into the first one by `_merge_repeats`."""
    preface, current, order, blocks = [], None, [], {}
    text = _INLINE_HEADER_RE.sub("\n", str(text or ""))          # "... end of the paragraph. overall_soundscape: ..." on one line
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        match = _HEADER_RE.match(line)
        index = _FIELD_ALIASES.get(re.sub(r"[^a-z]", "", match.group("name").lower())) if match else None
        if index is not None:
            current = index
            order.append(index)                                  # as written: a repeated field shows up twice (the validator flags it)
            blocks.setdefault(index, []).append([match.group("rest").strip()])
        elif current is None:
            if line:
                preface.append(line)
        elif line:
            blocks[current][-1].append(line)
    fields = {index: _merge_repeats(index, [" ".join(part for part in block if part).strip() for block in repeats]) for index, repeats in blocks.items()}
    return preface, fields, order


def _seconds(m, s, ms) -> float:
    return int(m) * 60 + int(s) + (int((ms or "0").ljust(3, "0")) / 1000.0)


def _timestamp(seconds: float) -> str:
    total = int(round(max(seconds, 0.0) * 1000))
    return f"{total // 60000:02d}:{(total // 1000) % 60:02d}.{total % 1000:03d}"


def _canonical_marker(match) -> str:
    base = f"[Shot {int(match.group('n'))}]"
    if match.group("m") is None:
        return base
    return f"{base} At {_timestamp(_seconds(match.group('m'), match.group('s'), match.group('ms')))},"


def _shots(description: str):
    """-> [(number, seconds | None, has_time, text)] ; text before the first marker belongs to shot 1."""
    matches = list(_MARKER_RE.finditer(description))
    shots = []
    head = description[:matches[0].start()].strip() if matches else description.strip()
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(description)
        seconds = _seconds(match.group("m"), match.group("s"), match.group("ms")) if match.group("m") is not None else None
        shots.append([int(match.group("n")), seconds, description[match.end():end].strip()])
    return head, shots


# ---------------------------------------------------------------------------------------------------------------------- the adapter
class FL2VAEnhancerAdapter:
    def __init__(self):
        self.reports: List[EnhancerReport] = []

    # ---- validate
    def validate(self, text: str, facts: Facts, truncated_hint: bool = False) -> List[str]:
        v: List[str] = []
        body = str(text or "")
        if not body.strip():
            return ["empty output"]
        if "```" in body:
            v.append("code fence")
        core = body[body.lower().find(FIELDS[0]):] if FIELDS[0] in body.lower() else body    # the alignment lines of a start/end image may be followed by one blank line
        if re.search(r"\n\s*\n", core.strip()):
            v.append("blank line inside the prompt")
        if any(_MARKDOWN_RE.match(line) for line in body.splitlines() if line.strip()):
            v.append("markdown")
        preface, fields, order = parse(body)
        if preface and not preface[0].lower().startswith("for the target video"):
            v.append("text before the first field")
        if order != [0, 1, 2]:
            v.append("fields must be exactly integrated_multimodal_description, overall_soundscape, non_diegetic_music in that order")
        description = fields.get(0, "")
        head, shots = _shots(description)
        if description:
            if not shots:
                v.append("no [Shot N] marker")
            else:
                if head and shots[0][0] == 1:
                    v.append("text before [Shot 1]")
                if [s[0] for s in shots] != list(range(1, len(shots) + 1)):
                    v.append("shot numbers are not 1..N")
                if re.match(r"\s*\[Shot\s+1\]\s*,?\s*At\s+\d", description, re.I):
                    v.append("[Shot 1] has a time")
                if any(m.group(0).strip() != _canonical_marker(m) for m in _MARKER_RE.finditer(description)):
                    v.append("write the markers exactly as `[Shot N]` and `[Shot N] At MM:SS.mmm,`")
                if _CUT_BEFORE_MARKER_RE.search(description):
                    v.append("no \"Cut to\" words before a [Shot N] marker")
                last = 0.0
                for number, seconds, _ in shots[1:]:
                    if seconds is None:
                        v.append(f"[Shot {number}] has no `At MM:SS.mmm,` time")
                        continue
                    if seconds <= last:
                        v.append(f"[Shot {number}] time is not after the previous cut")
                    if facts.duration is not None and seconds >= facts.duration:
                        v.append(f"[Shot {number}] time is outside the {facts.duration:g} s window")
                    last = max(last, seconds)
                if facts.wants_cut and len(shots) < 2:
                    v.append("a cut was requested but there is a single shot")
            masked = _MARKER_RE.sub(" ", description)
            if _BARE_AT_RE.search(masked) or _CUT_TO_RE.search(masked):
                v.append("a time outside a `[Shot N] At MM:SS.mmm,` marker")
            dialogues = list(_DIALOGUE_RE.finditer(description))
            if description.count("<d>") != description.count("</d>") or description.count("<d>") != len(dialogues):
                v.append("unbalanced <d> ... </d>")
            if any(not _LANG_RE.match(m.group("body")) for m in dialogues):
                v.append("<d> block without a leading [Language]")
            if any(not _SPEAKER_RE.search(description[max(0, m.start() - _SPEAKER_WINDOW):m.start()]) for m in dialogues):
                v.append("<d> block without a (Sn) speaker tag just before it")
            spoken = _norm(" ".join(_LANG_RE.sub("", m.group("body")) for m in dialogues))
            for needle in facts.speech:
                if needle not in spoken:
                    v.append(f"requested speech not kept word for word inside <d>: {needle}")
            if facts.no_speech and dialogues:
                v.append("no speech was requested but a <d> block was written")
            tags = re.findall(r"<(/?)(scenetrans|cutoff)>", description)
            if sum(1 for _, name in tags if name == "scenetrans") % 2:
                v.append("<scenetrans> must mark both connecting points")
        if len(fields.get(1, "").strip()) < 15:
            v.append("overall_soundscape is missing")
        if not fields.get(2, "").strip():
            v.append("non_diegetic_music is missing (write N/A when there is no score)")
        if order and not truncated_hint:
            tail = fields.get(order[-1], "").strip()
            if tail and not (tail.endswith(_TERMINATORS) or tail.rstrip(".").endswith("N/A")):
                v.append("the prompt ends in the middle of a sentence")
        return v

    # ---- repair (never invents story content)
    def repair(self, text: str, facts: Facts) -> str:
        preface, fields, _ = parse(text)
        if not fields:
            return str(text or "").strip()
        description = self._repair_description(fields.get(0, ""), facts)
        lines = []
        alignment = [line for line in preface if line.lower().startswith("for the target video")]
        lines.extend(alignment)
        if alignment:
            lines.append("")                                    # the alignment lines are the only place a blank line belongs
        sound = _inline(fields.get(1, ""))
        music = _inline(fields.get(2, "")) or "N/A"
        lines.append(f"{FIELDS[0]}: {description}")
        if sound:
            lines.append(f"{FIELDS[1]}: {sound}")
        lines.append(f"{FIELDS[2]}: {music}")
        return "\n".join(lines).strip()

    def _repair_description(self, description: str, facts: Facts) -> str:
        description = _CUT_BEFORE_MARKER_RE.sub("", _inline(description))
        description = _CUT_TO_RE.sub(lambda m: f" [Shot 0] At {_timestamp(_seconds(m.group('m'), m.group('s'), m.group('ms')))}, ", description).strip()
        head, shots = _shots(description)
        if not shots:
            shots = [[1, None, head]]
        elif head:
            if shots[0][0] == 1:
                shots[0][2] = f"{head} {shots[0][2]}".strip()
            else:                                                   # the text before the first marker is Shot 1
                shots.insert(0, [1, None, head])
        count = len(shots)
        times = [None] + [s[1] for s in shots[1:]]
        limit = facts.duration
        valid = all(t is not None for t in times[1:])
        previous = 0.0
        for t in times[1:]:
            if t is None or t <= previous or (limit is not None and t >= limit):
                valid = False
                break
            previous = t
        if not valid and count > 1:
            span = limit if limit is not None else 3.0 * count
            times = [None] + [round(span * k / count * 2) / 2 for k in range(1, count)]
        parts = []
        for number, (shot, seconds) in enumerate(zip(shots, times), start=1):
            body = _fix_dialogues(_drop_bare_times(shot[2]).strip())
            if number == 1 and body[:1].islower():                  # shot 1 opens a sentence (the removed clock reading used to precede it); later shots follow `At MM:SS.mmm,`
                body = body[0].upper() + body[1:]
            parts.append(f"[Shot {number}]" + (f" At {_timestamp(seconds)}," if number > 1 else "") + (f" {body}" if body else ""))
        return " ".join(" ".join(parts).split())

    def _splice_speech(self, text: str, facts: Facts) -> str:
        """Last resort: requested speech that is still missing is added word for word to the last shot."""
        preface, fields, _ = parse(text)
        if 0 not in fields:
            return text
        description = fields[0]
        spoken = _norm(" ".join(_LANG_RE.sub("", m.group("body")) for m in _DIALOGUE_RE.finditer(description)))
        known = [_LANG_RE.match(m.group("body")).group("lang") for m in _DIALOGUE_RE.finditer(description) if _LANG_RE.match(m.group("body"))]
        speakers = re.findall(r"\(S(\d+)\)", description)
        added = False
        for needle in facts.speech:
            if needle in spoken:
                continue
            language = known[0] if known else guess_language(needle)
            speaker = speakers[-1] if speakers else "1"
            description = description.rstrip()
            if description and description[-1] not in ".!?":
                description += "."
            description += f" A voice says (S{speaker}) <d>[{language}] {needle}</d>."
            added = True
        if not added:
            return text
        fields[0] = description
        return "\n".join([*[p for p in preface if p.lower().startswith("for the target video")], *(f"{FIELDS[i]}: {fields[i]}" for i in (0, 1, 2) if i in fields)])

    # ---- retry hint
    def hint(self, violations: List[str], facts: Facts) -> str:
        lines = ["Your previous answer was rejected. Write the prompt again, keeping the same story, and fix every point:"]
        lines.extend(f"- {v}" for v in violations[:8])
        lines.append("Format reminder: three lines only (integrated_multimodal_description:, overall_soundscape:, non_diegetic_music:); "
                     "[Shot 1] has no time; later shots start `[Shot N] At MM:SS.mmm,`; speech is `(S1) <d>[Language] exact words</d>`.")
        if facts.speech:
            lines.append("Required speech, word for word: " + " | ".join(f"(S1) <d>[{guess_language(s)}] {s}</d>" for s in facts.speech))
        if facts.wants_cut:
            lines.append("The user asked for a cut: write at least `[Shot 2] At MM:SS.mmm,` with a time inside the duration.")
        return "\n".join(lines)

    # ---- the contract
    def finalize(self, requests, outputs, regenerate=None):
        self.reports = []
        finals = []
        for index, (request, raw) in enumerate(zip(requests, outputs)):
            facts = Facts(request)
            report = EnhancerReport(raw_violations=self.validate(raw, facts))
            text, violations = raw, report.raw_violations
            if violations:
                text = self.repair(raw, facts)
                violations = self.validate(text, facts)
            report.repaired_violations = list(violations)
            if violations and regenerate is not None and request.can_retry and retry_enabled():
                try:
                    second = regenerate(index, self.hint(violations, facts))
                except InterruptedError:
                    raise
                except Exception as exc:                        # the first answer is still usable
                    print(f"[H3 enhancer] retry failed ({exc}); keeping the first answer")
                    second = None
                if second:
                    report.retried = True
                    second_text = second
                    second_violations = self.validate(second_text, facts)
                    if second_violations:
                        second_text = self.repair(second, facts)
                        second_violations = self.validate(second_text, facts)
                    if len(second_violations) < len(violations):
                        text, violations, report.retry_chosen = second_text, second_violations, True
            if violations and any(v.startswith("requested speech") for v in violations):
                spliced = self._splice_speech(text, facts)
                if spliced != text:
                    text, violations = spliced, self.validate(spliced, facts)
            report.final_violations = list(violations)
            finals.append(text)
            self.reports.append(report)
            print(f"[H3 enhancer] raw {len(report.raw_violations)} issue(s) -> repaired {len(report.repaired_violations)}"
                  f"{' -> retried' + (' (kept)' if report.retry_chosen else ' (discarded)') if report.retried else ''} -> final {len(report.final_violations)}"
                  + (f": {'; '.join(report.final_violations[:3])}" if report.final_violations else ""))
        return finals


def _inline(text: str) -> str:
    text = re.sub(r"\*\*|__|`", "", str(text or ""))
    return " ".join(text.split()).strip()


def _drop_bare_times(body: str) -> str:
    """`At 00:02.500,` outside a `[Shot N]` marker is not H3 grammar: the beat stays, its clock reading goes."""
    def replace(match):
        before = body[:match.start()].rstrip()
        return (" " if before else "") + ("Then " if not before or before[-1] in ".!?" else "then ")
    return _BARE_AT_RE.sub(replace, body)


_SENTENCE_END_RE = re.compile(r"[.!?]+(?=\s|$)")


def _close_dialogues(body: str) -> str:
    """A speech block the model left open (`<d>[English] words` with no `</d>`) is closed after its first sentence."""
    result, position = [], 0
    while True:
        start = body.find("<d>", position)
        if start < 0:
            result.append(body[position:])
            break
        end, following = body.find("</d>", start), body.find("<d>", start + 3)
        if end >= 0 and (following < 0 or end < following):
            result.append(body[position:end + 4])
            position = end + 4
            continue
        limit = following if following >= 0 else len(body)
        sentence = _SENTENCE_END_RE.search(body, start + 3, limit)
        cut = sentence.end() if sentence else limit
        tag = _SPEAKER_RE.search(body, start + 3, cut)           # the next speaker's tag is not part of this block
        if tag:
            cut = tag.start()
        result.append(body[position:cut].rstrip() + "</d>" + (" " if cut < len(body) and not body[cut].isspace() else ""))
        position = cut
    return "".join(result)


def _fix_dialogues(body: str) -> str:
    """Speaker tag before every <d>, [Language] inside it when it can be told from the words."""
    body = _close_dialogues(body)
    pieces, position, last_speaker = [], 0, None
    for match in _DIALOGUE_RE.finditer(body):
        before = body[position:match.start()]
        speakers = list(_SPEAKER_RE.finditer(body[:match.start()]))
        if speakers:
            last_speaker = speakers[-1].group("n")
        if not _SPEAKER_RE.search(body[max(0, match.start() - _SPEAKER_WINDOW):match.start()]):
            before = before.rstrip() + f" (S{last_speaker or '1'}) "
        inner = match.group("body")
        if not _LANG_RE.match(inner):
            inner = f"[{guess_language(inner)}] {inner.strip()}"
        pieces.append(before + f"<d>{inner}</d>")
        position = match.end()
    pieces.append(body[position:])
    return "".join(pieces)


def get_adapter(model_def: dict, prompt_enhancer_mode: str) -> Optional[FL2VAEnhancerAdapter]:
    """None unless this model_def opted in (the two target profiles) and the mode is the video prompt writer (T / TI)."""
    if not enabled() or (model_def or {}).get("prompt_enhancer_adapter") != ADAPTER_ID:
        return None
    mode = str(prompt_enhancer_mode or "")
    if not mode or any(ch.isdigit() for ch in mode) or "T" not in mode:
        return None
    return FL2VAEnhancerAdapter()
