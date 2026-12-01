"""Small, stable classification examples embedded in the local classifier prompt."""

EXAMPLES = (
    ("add password reset to the existing FastAPI account routes", "code", "modify_existing_code"),
    ("the login endpoint returns 500; find and fix the cause", "code", "debug"),
    ("make the same code easier to maintain without changing its behavior", "code", "refactor"),
    ("create a watercolor poster of a red fox in winter", "image", "generate_image"),
    ("write a two-minute speech welcoming new students", "content", "write_content"),
    ("what is the difference between async and threads?", "content", "explain"),
)
