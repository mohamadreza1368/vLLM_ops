from typing import List, Optional


class StreamTagFilter:
    """
    Suppresses unwanted agent tags (like <system-reminder> and <total_tokens>)
    from the streaming output chunks so that coding agents (Cline, Cursor, etc.)
    do not receive hallucinated harness reminders that break their tool parsers.
    """

    def __init__(self, suppressed_tags: Optional[List[str]] = None):
        self.suppressed_tags = [t.lower() for t in (suppressed_tags or ["system-reminder", "total_tokens"])]
        self.buffer = ""
        self.current_tag: Optional[str] = None

    def process(self, chunk_text: str) -> str:
        if not chunk_text:
            return ""
        self.buffer += chunk_text
        output = ""
        while self.buffer:
            if not self.current_tag:
                tag_start_idx = self.buffer.find("<")
                if tag_start_idx == -1:
                    output += self.buffer
                    self.buffer = ""
                    break

                output += self.buffer[:tag_start_idx]
                self.buffer = self.buffer[tag_start_idx:]
                buf_lower = self.buffer.lower()

                matched_tag = None
                is_prefix = False

                for tag in self.suppressed_tags:
                    open_tag = f"<{tag}"
                    close_tag = f"</{tag}"
                    if buf_lower.startswith(open_tag):
                        matched_tag = tag
                        break
                    elif buf_lower.startswith(close_tag):
                        matched_tag = f"/{tag}"
                        break
                    elif open_tag.startswith(buf_lower) or close_tag.startswith(buf_lower):
                        is_prefix = True

                if matched_tag:
                    closing_bracket = self.buffer.find(">")
                    if closing_bracket != -1:
                        if matched_tag.startswith("/"):
                            # Stray closing tag, discard it
                            self.buffer = self.buffer[closing_bracket + 1:]
                        else:
                            self.current_tag = matched_tag
                            self.buffer = self.buffer[closing_bracket + 1:]
                    else:
                        # Wait for complete opening tag
                        break
                elif is_prefix:
                    # Buffer is a partial prefix of a suppressed tag (e.g. '<sys')
                    break
                else:
                    # Normal bracket not matching suppressed tag (e.g. '<div>' or '<=')
                    output += self.buffer[0]
                    self.buffer = self.buffer[1:]
            else:
                close_tag = f"</{self.current_tag}>"
                buf_lower = self.buffer.lower()
                close_idx = buf_lower.find(close_tag)
                if close_idx != -1:
                    self.buffer = self.buffer[close_idx + len(close_tag):]
                    self.current_tag = None
                else:
                    if len(self.buffer) > 2000:
                        self.current_tag = None
                        output += self.buffer
                        self.buffer = ""
                    break
        return output

    def flush(self) -> str:
        if not self.current_tag:
            rem = self.buffer
            self.buffer = ""
            return rem
        self.buffer = ""
        self.current_tag = None
        return ""
